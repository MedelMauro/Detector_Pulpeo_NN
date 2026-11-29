"""Carpetas de data/ y reparto estratificado."""

import csv
import json
from datetime import datetime, timedelta

import pytest

from pulpeo.cli.main import main
from pulpeo.dataset.distribute import Video, collect, organize, plan
from pulpeo.dataset.labels import write_clip_labels
from pulpeo.dataset.layout import load_registry, locate
from pulpeo.dataset.split import registry_splits
from test_labeling import lib_for, make_clip, rows

T0 = datetime.fromisoformat("2026-11-25T20:00:00+00:00")


def _labeled(path, spec, camera="C1"):
    write_clip_labels(path.with_suffix("").with_name(path.stem + ".etiquetas.csv"), path,
                      camera, rows(*spec))
    return path


def test_save_moves_pending_to_labeled_and_back(tmp_path):
    # al guardar etiquetas, un video de la raíz pasa a etiquetados/ con sus archivos
    # asociados; si se borran todas, vuelve a la raíz. Los eventos y los videos en uso no se
    # mueven.
    lib = lib_for(tmp_path)
    clip = make_clip(tmp_path / "data/C1_20261125_200000_clip001.mp4",
                     start="2026-11-25T20:00:00+00:00", camera="C1")
    assert lib.list_clips()[0]["group"] == "pendiente"
    r = lib.save(clip, rows((0, 3, "rebose_normal"), (3, 6, "pulpeo")))
    moved = tmp_path / "data/etiquetados/C1_20261125_200000_clip001.mp4"
    assert r["moved"] and r["clip"] == "etiquetados/C1_20261125_200000_clip001.mp4"
    assert moved.is_file() and not clip.exists()
    assert moved.with_name("C1_20261125_200000_clip001.meta.json").is_file()
    assert moved.with_name("C1_20261125_200000_clip001.etiquetas.csv").is_file()
    item = lib.list_clips()[0]
    assert item["group"] == "etiquetado" and item["location"] == "etiquetados"
    assert lib.labels(moved)["intervals"][1]["clase"] == "pulpeo"
    r = lib.save(moved, [])
    assert r["moved"] and r["clip"] == "C1_20261125_200000_clip001.mp4" and clip.is_file()

    ev = make_clip(tmp_path / "data/eventos/C1/2026-11-25/C1_20261125_210000_alarma.mp4")
    r = lib.save(ev, rows((0, 6, "pulpeo")))
    assert not r["moved"] and ev.is_file()
    assert {c["name"]: c["group"] for c in lib.list_clips()}[ev.name] == "evento"

    busy = lib_for(tmp_path)
    busy._in_use = lambda: {clip.resolve()}
    r = busy.save(clip, rows((0, 6, "rebose_normal")))
    assert not r["moved"] and "cámara de archivo" in r["note"] and clip.is_file()


def _v(name, cam, k, pulps, fixed=None, kind="clip", source=""):
    start = T0 + timedelta(seconds=600 * k)
    return Video(name, None, kind, cam, start, 600.0 if kind == "clip" else 10.0, pulps,
                 pulps * 1.0, fixed=fixed, split=fixed, source_kind=source)


def test_plan_is_stratified_and_incremental():
    # cada partición recibe pulpeos y duración cerca de su proporción; los ya asignados
    # no cambian; misma semilla, mismo reparto.
    vids = [_v(f"C{c}_{k:03d}", f"C{c}", k, pulps=(k * 7 + c) % 4) for c in (1, 2)
            for k in range(20)]
    p = plan(vids, (0.6, 0.2, 0.2), seed=3, iteraciones=2000)
    s = p.summary()
    total = sum(v.pulps for v in vids)
    for split, r in (("entrenamiento", 0.6), ("validacion", 0.2), ("prueba", 0.2)):
        assert abs(s[split]["pulpeos"] - r * total) <= 3
        assert abs(s[split]["videos"] - r * 40) <= 3
    again = plan([_v(v.name, v.camera, int(v.name[-3:]), v.pulps) for v in vids], seed=3,
                 iteraciones=2000)
    assert [v.split for v in again.videos] == [v.split for v in p.videos]

    fixed = [_v(v.name, v.camera, int(v.name[-3:]), v.pulps, fixed=v.split) for v in vids]
    new = [_v(f"C3_{k:03d}", "C3", k, pulps=1) for k in range(10)]
    p2 = plan(fixed + new, seed=1, iteraciones=2000)
    assert [v.split for v in p2.videos[:40]] == [v.split for v in p.videos]
    assert {v.split for v in p2.videos[40:]} <= {"entrenamiento", "validacion", "prueba"}


def test_gap_reserves_one_clip_between_partitions():
    # con hueco, entre dos videos contiguos de particiones distintas queda uno en
    # reserva; nunca se reserva un video ya asignado.
    vids = [_v(f"C1_{k:03d}", "C1", k, pulps=k % 2) for k in range(30)]
    p = plan(vids, seed=0, hueco=True, tramo=3, metodo="voraz")
    seq = [v.split for v in sorted(p.videos, key=lambda v: v.start)]
    for a, b in zip(seq, seq[1:], strict=False):
        assert a == b or "reserva" in (a, b)
    assert 0 < seq.count("reserva") < 15
    fixed = [_v("A", "C1", 0, 1, fixed="prueba"), _v("B", "C1", 1, 1, fixed="entrenamiento")]
    p = plan(fixed, hueco=True)
    assert [v.split for v in p.videos] == ["prueba", "entrenamiento"]


def test_events_go_to_training_unless_file_or_overlapping():
    # los eventos del panel van a entrenamiento; se excluyen los de cámaras de archivo
    # y los que se solapan en el tiempo con validación o prueba.
    clips = [_v("V", "C1", 0, 2, fixed="validacion"), _v("T", "C1", 5, 2, fixed="entrenamiento")]
    live_far = _v("e1", "C9", 5, 1, kind="evento", source="rtsp")
    live_overlap = _v("e2", "C9", 0, 1, kind="evento", source="rtsp")
    from_file = _v("e3", "C1", 5, 1, kind="evento", source="file")
    plan([*clips, live_far, live_overlap, from_file])
    assert [e.split for e in (live_far, live_overlap, from_file)] == \
        ["entrenamiento", "excluido", "excluido"]


def test_distribute_and_split_by_folder(tmp_path, capsys, monkeypatch):
    # `dataset distribute` simula por defecto; con --aplicar mueve los videos a
    # data/particiones/<partición>/ con sus etiquetas y escribe el registro, que
    # `dataset split --block carpeta` usa (con margen junto a vecinos de otra partición).
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    for k in range(6):
        start = (T0 + timedelta(seconds=6 * k)).isoformat()
        c = make_clip(data / "etiquetados" / f"C1_{k:03d}.mp4", start=start, camera="C1")
        _labeled(c, [(0, 3, "rebose_normal"), (3, 6, "pulpeo")] if k % 2 else
                 [(0, 6, "rebose_normal")])
    make_clip(data / "C1_pendiente.mp4")
    assert main(["dataset", "distribute", "--cameras-dir", "cams", "--iteraciones", "500"]) == 0
    assert "Simulación" in capsys.readouterr().out
    assert not (data / "particiones").exists()
    assert main(["dataset", "distribute", "--cameras-dir", "cams", "--iteraciones", "500",
                 "--aplicar"]) == 0
    reg = load_registry(data)
    assert len(reg["videos"]) == 6 and len(reg["corridas"]) == 1
    for name, v in reg["videos"].items():
        assert (data / v["ruta"]).is_file()
        assert v["ruta"].startswith(f"particiones/{v['particion']}/")
        assert (data / v["ruta"]).with_name(name.replace(".mp4", ".etiquetas.csv")).is_file()
    assert (data / "C1_pendiente.mp4").is_file()  # sin etiquetas: no se reparte
    assert locate("C1_000.mp4", data) == data / reg["videos"]["C1_000.mp4"]["ruta"]

    # Segunda corrida: nada cambia de carpeta.
    vids, _ = collect(data)
    assert not plan(vids, iteraciones=500).moves(data)

    rws = [{"clip": n, "t_s": str(t)} for n in reg["videos"] for t in (0.5, 3.0, 5.5)]
    plain = registry_splits(rws, data)
    assert plain == [reg["videos"][r["clip"]]["particion"] for r in rws]
    with_margin = registry_splits(rws, data, margin_s=1.0)
    assert "reserva" in with_margin or len({v["particion"] for v in reg["videos"].values()}) == 1
    with pytest.raises(ValueError, match="sin partición"):
        registry_splits([{"clip": "otro.mp4", "t_s": "0"}], data)


def test_organize_moves_labeled_root_clips(tmp_path):
    # `dataset organize` lleva los etiquetados de la raíz a etiquetados/ y
    # omite los que usa una cámara de archivo.
    data = tmp_path / "data"
    a = _labeled(make_clip(data / "a.mp4"), [(0, 6, "rebose_normal")])
    b = _labeled(make_clip(data / "b.mp4"), [(0, 6, "rebose_normal")])
    make_clip(data / "c.mp4")
    cams = tmp_path / "cams"
    cams.mkdir()
    (cams / "X.yaml").write_text(
        f"camera_id: X\nsource:\n  type: file\n  uri: '{b.resolve()}'\n", encoding="utf-8")
    items = {v.name: d for v, d in organize(data, cams)}
    assert items == {"a.mp4": "etiquetados", "b.mp4": "en uso"}
    assert main(["dataset", "organize", "--data-root", str(data), "--cameras-dir", str(cams),
                 "--aplicar"]) == 0
    assert (data / "etiquetados/a.mp4").is_file() and (data / "etiquetados/a.etiquetas.csv") \
        .is_file() and b.is_file() and not a.exists()
    with open(data / "etiquetados/a.etiquetas.csv", encoding="utf-8-sig") as fh:
        assert next(csv.DictReader(fh))["clip"] == "a.mp4"
    json.dumps(items)


def test_search_balances_strata_and_durations():
    # cupos exactos por cámara y noche; pulpeos cortos, medios y largos repartidos en
    # proporción; con rehacer, los videos en uso no cambian de partición.
    import random as _r

    rng = _r.Random(5)
    vids = []
    for cam, n, day in (("A", 30, 0), ("B", 20, 2)):
        for k in range(n):
            v = _v(f"{cam}_{k:03d}", cam, k + day * 72, pulps=0)  # 72 × 10 min = 12 h
            v.durs = [rng.choice((0.5, 0.8, 2.0, 3.0, 8.0, 30.0))
                      for _ in range(rng.randint(0, 6))]
            v.pulps, v.pulp_s = len(v.durs), sum(v.durs)
            vids.append(v)
    p = plan(vids, seed=0, iteraciones=3000)
    cells = p.by_stratum()
    quotas = {st: [c.get(s, [0, 0])[0] for s in ("entrenamiento", "validacion", "prueba")]
              for st, c in cells.items()}
    assert sorted(quotas.values()) == [[12, 4, 4], [18, 6, 6]]
    s = p.summary()
    for key in ("pulpeos", "cortos", "medios", "largos"):
        total = sum(s[x][key] for x in ("entrenamiento", "validacion", "prueba"))
        for x, r in (("entrenamiento", 0.6), ("validacion", 0.2), ("prueba", 0.2)):
            assert abs(s[x][key] - r * total) <= max(3, 0.2 * r * total), (key, x)

    vids[0].locked, vids[0].fixed, vids[0].split = True, "prueba", "prueba"
    p = plan(vids, seed=1, iteraciones=500, rehacer=True)
    assert vids[0].split == "prueba"
