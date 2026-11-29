"""Partición entrenamiento / validación / prueba por cámara y fecha.

Dos cuadros vecinos de un mismo video son casi idénticos. Si uno quedara en entrenamiento y
el otro en prueba, la métrica mediría memoria y no generalización (fuga de datos). Por eso
nunca se reparten cuadros sueltos, sino bloques completos:

- un bloque es (cámara, día) por defecto, o (cámara, día, hora) con ``block="hora"`` cuando
  hay pocos días;
- dentro de cada cámara los bloques se ordenan en el tiempo y se asignan cronológicamente:
  los primeros ~70 % de los recortes a entrenamiento, los ~15 % siguientes a validación y el
  resto a prueba (informe de fase 2: 70/15/15 por fecha y cámara). Se evalúa así sobre un
  período posterior al de entrenamiento, como ocurrirá en operación;
- opcionalmente, una o más cámaras no vistas van completas a prueba, para medir la caída
  de desempeño en una cámara que el modelo nunca vio (mitigación "depende de los datos").

Con ``block="carpeta"`` la partición no se calcula aquí: se lee del registro
``data/particiones.json`` que escribe ``pulpeo dataset distribute``, es decir, de la
carpeta en que quedó cada video. ``margin_s`` descarta además los cuadros de los primeros o
últimos segundos de un video cuyo vecino contiguo quedó en otra partición (*embargo*).

Además de la columna ``particion`` en el manifiesto, se arma la estructura de carpetas que
espera Ultralytics para clasificación (``cls/<particion>/<clase>/<imagen>``) con enlaces duros
(sin duplicar espacio en disco; copia si el sistema de archivos no los admite).
"""

from __future__ import annotations

import csv
import os
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from pulpeo.dataset.layout import EXCLUDED, RESERVE, load_registry

SPLITS = ("entrenamiento", "validacion", "prueba")
CONTIGUOUS_GAP_S = 120.0
ULTRALYTICS_SPLIT = {"entrenamiento": "train", "validacion": "val", "prueba": "test"}


def block_key(row: dict, block: str) -> tuple[str, str]:
    date = row.get("fecha") or "sin_fecha"
    if block == "hora":
        hour = (row.get("hora") or row.get("hora_utc") or "")[:2] or "xx"
        return row["camara"], f"{date}T{hour}"
    if block in ("clip", "carpeta"):
        return row["camara"], f"{date}/{row['clip']}"
    return row["camara"], date


def assign_splits(rows: list[dict], ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
                  block: str = "dia", test_cameras: tuple[str, ...] = ()) -> dict[tuple, str]:
    """Partición de cada bloque: ``{(cámara, bloque): partición}``."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Las proporciones deben sumar 1")
    sizes: Counter[tuple[str, str]] = Counter(block_key(r, block) for r in rows)
    by_cam: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key in sizes:
        by_cam[key[0]].append(key)
    out: dict[tuple, str] = {}
    for cam, keys in by_cam.items():
        keys.sort(key=lambda k: k[1])  # cronológico
        if cam in test_cameras:
            out.update({k: "prueba" for k in keys})
            continue
        total = sum(sizes[k] for k in keys)
        acc = 0
        for k in keys:
            # Se asigna por el punto medio del bloque: un bloque grande queda donde cae su mayoría.
            mid = (acc + sizes[k] / 2) / total
            out[k] = ("entrenamiento" if mid < ratios[0]
                      else "validacion" if mid < ratios[0] + ratios[1] else "prueba")
            acc += sizes[k]
    return out


def registry_splits(rows: list[dict], data_root: str | Path, margin_s: float = 0.0) -> list[str]:
    """Partición de cada fila según ``data/particiones.json`` (``block="carpeta"``)."""
    videos = load_registry(Path(data_root).resolve())["videos"]
    missing = sorted({r["clip"] for r in rows if not videos.get(r["clip"], {}).get("particion")})
    if missing:
        raise ValueError(f"{len(missing)} videos sin partición en el registro (p. ej. "
                         f"{', '.join(missing[:3])}): ejecute pulpeo dataset distribute")
    neighbors = _neighbors(videos) if margin_s > 0 else {}
    out = []
    for r in rows:
        s = videos[r["clip"]]["particion"]
        if s in SPLITS and r["clip"] in neighbors:
            prev, nxt, dur = neighbors[r["clip"]]
            t = float(r["t_s"])
            if (prev not in (None, s, RESERVE, EXCLUDED) and t < margin_s) or \
                    (nxt not in (None, s, RESERVE, EXCLUDED) and t > dur - margin_s):
                s = RESERVE
        out.append(s)
    return out


def _neighbors(videos: dict) -> dict[str, tuple[str | None, str | None, float]]:
    """``{clip: (partición del anterior contiguo, del siguiente, duración)}``."""
    by_cam: dict[str, list[tuple[datetime, str, dict]]] = defaultdict(list)
    for name, v in videos.items():
        if v.get("tipo") == "clip" and v.get("inicio_utc"):
            by_cam[v.get("camara") or "?"].append(
                (datetime.fromisoformat(v["inicio_utc"]), name, v))
    out = {}
    for items in by_cam.values():
        items.sort()
        for i, (start, name, v) in enumerate(items):
            dur = float(v.get("duracion_s") or 0)
            prev = nxt = None
            if i > 0:
                ps, _, pv = items[i - 1]
                end = ps + timedelta(seconds=float(pv.get("duracion_s") or 0))
                if abs((start - end).total_seconds()) <= CONTIGUOUS_GAP_S:
                    prev = pv["particion"]
            if i + 1 < len(items):
                ns, _, nv = items[i + 1]
                if abs((ns - (start + timedelta(seconds=dur))).total_seconds()) \
                        <= CONTIGUOUS_GAP_S:
                    nxt = nv["particion"]
            out[name] = (prev, nxt, dur)
    return out


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def split_dataset(dataset_dir: str | Path, ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
                  block: str = "dia", test_cameras: tuple[str, ...] = (),
                  data_root: str | Path = "data", margin_s: float = 0.0) -> dict:
    """Escribe ``particion`` en el manifiesto y arma ``cls/`` para Ultralytics.

    Con ``block="carpeta"``, ``ratios`` y ``test_cameras`` no se usan: manda el registro.
    """
    dataset_dir = Path(dataset_dir)
    manifest = dataset_dir / "manifest.csv"
    with open(manifest, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = [f for f in reader.fieldnames or [] if f != "particion"] + ["particion"]
        rows = list(reader)
    if block == "carpeta":
        per_row = registry_splits(rows, data_root, margin_s)
    else:
        assignment = assign_splits(rows, ratios, block, test_cameras)
        per_row = [assignment[block_key(r, block)] for r in rows]
    cls_dir = dataset_dir / "cls"
    if cls_dir.exists():
        shutil.rmtree(cls_dir)  # se regenera completa: nunca mezclar particiones antiguas
    table: dict[str, Counter[str]] = {s: Counter() for s in SPLITS}
    blocks: dict[str, set] = {s: set() for s in SPLITS}
    outside: Counter[str] = Counter()  # cuadros en reserva o excluidos (no se usan)
    for r, split in zip(rows, per_row, strict=True):
        r["particion"] = split
        if split not in SPLITS:
            outside[split] += 1
            continue
        blocks[split].add(block_key(r, block))
        if r["estado"]:
            table[split][r["estado"]] += 1
            src = dataset_dir / r["archivo"]
            _link(src, cls_dir / ULTRALYTICS_SPLIT[split] / r["estado"] / src.name)
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return {
        "bloque": block,
        "proporciones": None if block == "carpeta" else list(ratios),
        "camaras_no_vistas": list(test_cameras),
        "margen_s": margin_s,
        "fuera_de_particion": dict(sorted(outside.items())),
        "por_particion": {s: dict(sorted(table[s].items())) for s in SPLITS},
        "bloques": {s: sorted("/".join(k) for k in blocks[s]) for s in SPLITS},
    }
