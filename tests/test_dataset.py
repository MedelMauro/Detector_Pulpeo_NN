"""Conjunto de datos: etiquetas, extracción y partición."""

import csv
import json

import cv2
import numpy as np
import pytest

from pulpeo.cli.main import main
from pulpeo.core.config import CalibrationConfig, CameraConfig, save_camera_config
from pulpeo.dataset.extract import extract
from pulpeo.dataset.labels import labels_at, parse_time, read_labels, validate
from pulpeo.dataset.split import assign_splits, split_dataset


def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_labels(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "camara", "inicio", "fin", "clase", "etiquetador", "revisor",
                    "notas"])
        w.writerows(rows)


@pytest.fixture
def clip(tmp_path):
    """Clip de 10 s a 10 FPS: gris claro los primeros 5 s, oscuro después."""
    path = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(100):
        w.write(np.full((120, 160, 3), 200 if i < 50 else 40, np.uint8))
    w.release()
    return path


def test_parse_time_formats():
    assert parse_time("75.5") == 75.5
    assert parse_time("1:15,5") == 75.5
    assert parse_time("1:01:15") == 3675
    with pytest.raises(ValueError):
        parse_time("1m15")


def test_validation_rules(tmp_path, clip):
    # superposición de estados, fin antes del inicio, clase y etiquetador.
    labels = tmp_path / "l.csv"
    write_labels(labels, [
        [clip.name, "c1", "0", "6", "rebose_normal", "MM", "", ""],
        [clip.name, "c1", "5", "10", "pulpeo", "MM", "", ""],  # se superpone
        [clip.name, "c1", "2", "8", "camara_sucia", "MM", "", ""],  # calidad: permitido
        [clip.name, "c1", "8", "7", "pulpeo", "MM", "", ""],  # fin < inicio
        [clip.name, "c1", "0", "1", "pulpo", "MM", "", ""],  # clase desconocida
        [clip.name, "c1", "9", "12", "celda_vacia", "", "", ""],  # sin etiquetador, excede
    ])
    ls = validate(read_labels(labels), {clip.resolve(): 10.0})
    msgs = " | ".join(str(i) for i in ls.errors)
    assert "línea 3" in msgs and "se superpone" in msgs
    assert "línea 5" in msgs and "no es posterior" in msgs
    assert "línea 6" in msgs and "desconocida" in msgs
    assert "falta el etiquetador" in msgs and "excede la duración" in msgs
    assert "línea 4" not in msgs


def test_labels_at_guard_and_uncertain(tmp_path, clip):
    # margen de transición y tramos inciertos.
    labels = tmp_path / "l.csv"
    write_labels(labels, [[clip.name, "c1", "0", "5", "rebose_normal", "MM", "", ""],
                          [clip.name, "c1", "5", "6", "incierto", "MM", "", ""],
                          [clip.name, "c1", "6", "10", "pulpeo", "MM", "", ""],
                          [clip.name, "c1", "7", "9", "costrones", "MM", "", ""]])
    ivs = read_labels(labels).intervals
    assert labels_at(ivs, 2.0, guard_s=1.0) == ("rebose_normal", [], False)
    assert labels_at(ivs, 4.5, guard_s=1.0) == (None, [], True)  # borde del estado
    assert labels_at(ivs, 5.5) == (None, [], True)
    assert labels_at(ivs, 8.0, guard_s=1.0) == ("pulpeo", ["costrones"], False)


def test_extract_crops_and_labels(tmp_path, clip):
    # 2 FPS sobre 10 s → ~20 recortes de 224×224 con la etiqueta de su instante.
    cams = tmp_path / "cams"
    cams.mkdir()
    save_camera_config(CameraConfig(
        camera_id="c1", source={"type": "file", "uri": str(clip)},
        calibration=CalibrationConfig(image_size=(160, 120),
                                      roi_polygon=[(20, 10), (140, 10), (140, 110), (20, 110)])),
        cams / "c1.yaml")
    labels = tmp_path / "l.csv"
    write_labels(labels, [[clip.name, "c1", "0", "5", "rebose_normal", "MM", "", ""],
                          [clip.name, "c1", "5", "10", "pulpeo", "MM", "AB", ""]])
    out = tmp_path / "ds"
    summary = extract(validate(read_labels(labels)), out, cams, sample_fps=2.0, guard_s=0.0)
    rows = read_manifest(out / "manifest.csv")
    assert 18 <= len(rows) <= 20 and summary["recortes"] == len(rows)
    first, last = rows[0], rows[-1]
    assert first["estado"] == "rebose_normal" and last["estado"] == "pulpeo"
    img = cv2.imread(str(out / first["archivo"]))
    assert img.shape == (224, 224, 3) and img.mean() > 150
    assert cv2.imread(str(out / last["archivo"])).mean() < 60
    assert json.loads((out / "extract.json").read_text("utf-8"))["muestreo_fps"] == 2.0


def test_split_is_chronological_by_block_and_camera():
    # bloques completos, en orden temporal; la cámara no vista va entera a prueba.
    rows = []
    for day in range(1, 11):
        rows += [{"camara": "a", "fecha": f"2026-11-{day:02d}", "clip": "x"}] * 10
    rows += [{"camara": "b", "fecha": "2026-11-01", "clip": "y"}] * 5
    asg = assign_splits(rows, test_cameras=("b",))
    a = [asg[("a", f"2026-11-{d:02d}")] for d in range(1, 11)]
    assert a == ["entrenamiento"] * 7 + ["validacion"] * 1 + ["prueba"] * 2 or \
        a == ["entrenamiento"] * 7 + ["validacion"] * 2 + ["prueba"] * 1
    assert a.index("validacion") > a.index("entrenamiento")
    assert asg[("b", "2026-11-01")] == "prueba"


def test_cli_end_to_end(tmp_path, clip, capsys):
    # plantilla → validación → extracción → partición (estructura de Ultralytics).
    labels = tmp_path / "labels" / "intervalos.csv"
    assert main(["dataset", "template", str(labels)]) == 0
    write_labels(labels, [[str(clip), "c1", "0:00", "0:05", "rebose_normal", "MM", "", ""],
                          [str(clip), "c1", "0:05", "0:10", "pulpeo", "MM", "", ""]])
    assert main(["dataset", "validate", str(labels)]) == 0
    out = tmp_path / "ds"
    assert main(["dataset", "extract", str(labels), "--out", str(out),
                 "--cameras-dir", str(tmp_path / "nada"), "--guard", "0"]) == 0
    summary = split_dataset(out, block="clip")
    assert sum(sum(v.values()) for v in summary["por_particion"].values()) >= 18
    assert any((out / "cls").rglob("*.jpg"))
    rows = read_manifest(out / "manifest.csv")
    assert {r["particion"] for r in rows} == {"entrenamiento"}  # un solo bloque


def test_extract_roi_from_another_camera(tmp_path, clip):
    # --roi-camara cam1=C1 recorta los clips de cam1 con la ROI de C1 (mismo montaje);
    # la cámara del clip sigue siendo cam1.
    cams = tmp_path / "cams"
    cams.mkdir()
    save_camera_config(CameraConfig(
        camera_id="c1", source={"type": "file", "uri": str(clip)},
        calibration=CalibrationConfig(image_size=(160, 120),
                                      roi_polygon=[(20, 10), (140, 10), (140, 110), (20, 110)])),
        cams / "c1.yaml")
    labels = tmp_path / "l.csv"
    write_labels(labels, [[clip.name, "cam1", "0", "10", "rebose_normal", "MM", "", ""]])
    plain = extract(validate(read_labels(labels)), tmp_path / "a", cams, guard_s=0.0)
    alias = extract(validate(read_labels(labels)), tmp_path / "b", cams, guard_s=0.0,
                    roi_cameras={"cam1": "c1"})
    assert plain["clips_detalle"][clip.name]["roi"] != alias["clips_detalle"][clip.name]["roi"]
    assert alias["clips_detalle"][clip.name]["camara"] == "cam1"
    assert alias["roi_de_camara"] == {"cam1": "c1"}
