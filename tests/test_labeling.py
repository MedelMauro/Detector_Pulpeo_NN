"""Vista de etiquetado: índice, archivo de etiquetas y API."""

import csv
import json
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from pulpeo.api.app import create_app
from pulpeo.core.settings import AppSettings, LabelingConfig
from pulpeo.dataset.clips import build_index, content_key, nearest_index
from pulpeo.dataset.extract import clip_camera, extract
from pulpeo.dataset.labels import read_labels, validate
from pulpeo.dataset.library import ClipLibrary
from pulpeo.dataset.naming import condition_tag


def make_clip(path, seconds=6, fps=10, size=(160, 120), start=None, camera=None):
    """Clip cuyo brillo crece con el número de cuadro (para reconocer cada cuadro)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(seconds * fps):
        w.write(np.full((size[1], size[0], 3), min(4 * i, 255), np.uint8))
    w.release()
    if start:
        meta = path.with_suffix("").with_name(path.stem + ".meta.json")
        meta.write_text(json.dumps({"inicio_utc": start, "camera_id": camera}), "utf-8")
    return path


def lib_for(tmp_path):
    cfg = LabelingConfig(clips_dir="data", cache_dir="data/.cache/etiquetado", proxy_width=320,
                         thumb_step_s=1.0)
    return ClipLibrary(cfg, root=tmp_path)


def rows(*spec):
    return [{"inicio": a, "fin": b, "clase": c, "etiquetador": "MM"} for a, b, c in spec]


def test_index_times_match_extraction(tmp_path):
    # el índice tiene un cuadro por cuadro del clip, con el mismo tiempo que usa la
    # extracción; el cuadro i del caché es el cuadro i del video.
    clip = make_clip(tmp_path / "c.mp4")
    idx = build_index(clip, tmp_path / "cache", content_key(clip), proxy_width=80)
    assert len(idx.times) == 60 and idx.times[0] == 0.0
    assert idx.duration_s == pytest.approx(6.0, abs=0.01)
    assert len(idx.thumb_times) == 6 and idx.proxy_size == (80, 60)
    img = cv2.imdecode(np.frombuffer(idx.frame_jpeg(30), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert abs(float(img.mean()) - 120) < 4
    assert nearest_index(idx.times, 3.05) == 30 and nearest_index(idx.times, -1) == 0
    labels = tmp_path / "l.csv"
    labels.write_text("clip,camara,inicio,fin,clase,etiquetador\n"
                      "c.mp4,c1,0,6,rebose_normal,MM\n", encoding="utf-8")
    extract(validate(read_labels(labels)), tmp_path / "ds", tmp_path / "x", sample_fps=10,
            guard_s=0)
    with open(tmp_path / "ds" / "manifest.csv", encoding="utf-8") as fh:
        t_extract = [float(r["t_s"]) for r in csv.DictReader(fh)]
    assert t_extract == pytest.approx(idx.times[:len(t_extract)], abs=1e-3)


def test_condition_tag():
    # resumen de condiciones que el panel muestra junto a cada clip.
    assert condition_tag([]) == "sin-etiquetas"
    assert condition_tag(["rebose_normal", "incierto"]) == "normal"
    assert condition_tag(["rebose_normal", "pulpeo", "camara_sucia", "pulpeo"]) == \
        "pulpeo2-sucia1"


def test_save_writes_csv_next_to_video(tmp_path):
    # las etiquetas se guardan con el nombre del video y extensión .etiquetas.csv, en su
    # misma carpeta; el video no se mueve ni se renombra; la versión anterior va a _historial/.
    clip = make_clip(tmp_path / "data/raw/c1/2026-11-20/c1_20261120T080000Z.mp4")
    lib = lib_for(tmp_path)
    r1 = lib.save(clip, rows((0, 3, "rebose_normal"), (3, 6, "pulpeo")))
    csv_path = clip.with_name("c1_20261120T080000Z.etiquetas.csv")
    assert r1["csv"] == csv_path.name and r1["clip"] == "raw/c1/2026-11-20/c1_20261120T080000Z.mp4"
    assert clip.is_file() and csv_path.is_file() and not r1["issues"]
    assert lib.labels(clip)["intervals"][1]["clase"] == "pulpeo"
    lib.save(clip, rows((0, 6, "rebose_normal")))
    hist = list((tmp_path / "data/_historial/raw/c1/2026-11-20").glob("*.etiquetas.csv"))
    assert len(hist) == 1 and [iv.label for iv in read_labels(hist[0]).intervals] == \
        ["rebose_normal", "pulpeo"]
    item = lib.list_clips()[0]  # el historial no aparece como clip
    assert item["labeled"] and item["tag"] == "normal" and item["labels_file"] == csv_path.name


def test_camera_not_required(tmp_path):
    # sin cámara se guarda y se valida sin errores; la cámara del .meta.json se anota
    # si existe; al extraer, la cámara sale del CSV, del .meta.json o de --camera.
    lib = lib_for(tmp_path)
    a = make_clip(tmp_path / "data/a.mp4")
    b = make_clip(tmp_path / "data/b.mp4", start="2026-11-20T08:00:00+00:00", camera="L9_C1")
    assert not lib.save(a, rows((0, 6, "pulpeo")))["issues"]
    lib.save(b, rows((0, 6, "pulpeo")))
    # Al guardar, los pendientes de la raíz pasan a data/etiquetados/.
    a, b = (tmp_path / "data/etiquetados" / x.name for x in (a, b))
    ls = read_labels(tmp_path / "data")
    cams = {iv.clip.name: iv.camera_id for iv in ls.intervals}
    assert cams == {"a.mp4": "", "b.mp4": "L9_C1"}
    by = ls.by_clip()
    assert clip_camera(a.resolve(), by[a.resolve()]) == ""
    assert clip_camera(a.resolve(), by[a.resolve()], default="L9_C3") == "L9_C3"
    assert clip_camera(b.resolve(), by[b.resolve()], default="L9_C3") == "L9_C1"


def test_folder_of_labels_is_read(tmp_path):
    # `pulpeo dataset` lee todos los *.etiquetas.csv de una carpeta (sin _historial).
    lib = lib_for(tmp_path)
    for i in (1, 2):
        clip = make_clip(tmp_path / f"data/raw/c{i}.mp4")
        lib.save(clip, rows((0, 6, "pulpeo")))
        lib.save(clip, rows((0, 6, "pulpeo")))  # deja una copia en _historial
    ls = validate(read_labels(tmp_path / "data"))
    assert len(ls.files) == 2 and len(ls.intervals) == 2 and not ls.errors


def test_labeling_api(tmp_path, monkeypatch):
    # listado, indexación, cuadros, miniaturas, guardado y rutas fuera de la carpeta.
    monkeypatch.chdir(tmp_path)
    make_clip(tmp_path / "data/raw/c.mp4")
    app = create_app(tmp_path / "cams", web_dist=None, settings=AppSettings())
    with TestClient(app) as c:
        clips = c.get("/api/labeling/clips").json()
        assert [x["id"] for x in clips] == ["raw/c.mp4"]
        assert clips[0]["status"]["state"] == "sin_indice" and not clips[0]["labeled"]
        assert c.get("/api/labeling/index", params={"clip": "raw/c.mp4"}).status_code == 409
        c.post("/api/labeling/index", params={"clip": "raw/c.mp4"})
        t_end = time.monotonic() + 20
        while c.get("/api/labeling/status", params={"clip": "raw/c.mp4"}).json()["state"] \
                != "listo":
            assert time.monotonic() < t_end
            time.sleep(0.05)
        idx = c.get("/api/labeling/index", params={"clip": "raw/c.mp4"}).json()
        assert idx["frames"] == 60 and len(idx["thumb_times"]) == 6
        r = c.get("/api/labeling/frame", params={"clip": "raw/c.mp4", "i": 5, "k": idx["key"]})
        assert r.headers["content-type"] == "image/jpeg" and "max-age" in \
            r.headers["cache-control"]
        assert c.get("/api/labeling/thumb", params={"clip": "raw/c.mp4", "j": 2}).status_code \
            == 200
        assert c.get("/api/labeling/frame", params={"clip": "raw/c.mp4", "i": 999}) \
            .status_code == 404
        assert c.get("/api/labeling/labels", params={"clip": "../cams/x.mp4"}).status_code \
            == 404
        bad = c.put("/api/labeling/labels", params={"clip": "raw/c.mp4"},
                    json={"intervals": [{"inicio": 0, "fin": 1, "clase": "pulpo"}]})
        assert bad.status_code == 422
        r = c.put("/api/labeling/labels", params={"clip": "raw/c.mp4"},
                  json={"intervals": [
                      {"inicio": 0, "fin": 4, "clase": "rebose_normal", "etiquetador": "MM"},
                      {"inicio": 3, "fin": 9, "clase": "pulpeo", "etiquetador": ""}]}).json()
        assert r["clip"] == "raw/c.mp4" and r["csv"] == "c.etiquetas.csv"
        assert any("se superpone" in i for i in r["issues"])
        assert any("falta el etiquetador" in i for i in r["issues"])
        assert any("excede la duración" in i for i in r["issues"])
        assert (tmp_path / "data/raw/c.mp4").is_file()
        assert (tmp_path / "data/raw/c.etiquetas.csv").is_file()
        clips = c.get("/api/labeling/clips").json()
        assert clips[0]["labeled"] and clips[0]["tag"] == "pulpeo1"
