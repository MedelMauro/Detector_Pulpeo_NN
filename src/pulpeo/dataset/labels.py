"""Etiquetas por intervalos de tiempo.

El informe de fase 2 define la etiqueta como un intervalo: cámara, inicio, fin,
clase y revisor. Se etiqueta el video (no cuadro a cuadro) porque el pulpeo es un evento que
dura de segundos a minutos; los cuadros de entrenamiento se derivan después de los intervalos.

Formato: un CSV en UTF-8 por clip, junto al video y con su mismo nombre
(``<clip>.etiquetas.csv``; lo escribe la vista de etiquetado del panel), o un CSV
común para varios clips. Una fila por intervalo:

=============  =====================================================================
Columna        Contenido
=============  =====================================================================
``clip``       Ruta del video, relativa a la carpeta del CSV o absoluta.
``camara``     ``camera_id`` (opcional): solo sirve para buscar la ROI al extraer.
``inicio``     Inicio del intervalo, desde el comienzo del clip: ``75.5``, ``1:15.5``
               o ``0:01:15.5`` (segundos, mm:ss o hh:mm:ss, como en un reproductor).
``fin``        Fin del intervalo (excluido), en el mismo formato.
``clase``      Una de :data:`pulpeo.detection.classes.ALL_CLASSES`.
``etiquetador`` Quién etiquetó (iniciales; no se guardan nombres completos).
``revisor``    Quién revisó (vacío si aún no se revisa).
``notas``      Texto libre (opcional).
=============  =====================================================================

Reglas que se validan:

1. ``inicio < fin`` y ambos dentro de la duración del clip (si se conoce).
2. Los intervalos de estado de un mismo clip no se superponen (un estado a la vez).
   Los de calidad pueden superponerse con cualquiera.
3. Clase conocida y etiquetador no vacío.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from pulpeo.detection.classes import family

COLUMNS = ("clip", "camara", "inicio", "fin", "clase", "etiquetador", "revisor", "notas")
LABELS_SUFFIX = ".etiquetas.csv"
HISTORY_DIR = "_historial"
# Carpetas de data/ que no contienen clips de planta: el historial de etiquetas, los conjuntos
# extraídos y los experimentos con datos sintéticos (scripts/exp_*). No se leen ni se listan.
EXCLUDED_DIRS = frozenset({HISTORY_DIR, "dataset", "experimentos"})


def excluded(rel_parts: tuple[str, ...]) -> bool:
    return any(p in EXCLUDED_DIRS or p.startswith(".") for p in rel_parts[:-1])
_TIME = re.compile(r"^\s*(?:(\d+):)?(?:(\d+):)?(\d+(?:[.,]\d+)?)\s*$")


def parse_time(text: str) -> float:
    """``"75.5"``, ``"1:15.5"`` o ``"0:01:15,5"`` → segundos."""
    m = _TIME.match(str(text))
    if not m:
        raise ValueError(f"Tiempo inválido: {text!r} (use s, mm:ss o hh:mm:ss)")
    a, b, sec = m.groups()
    seconds = float(sec.replace(",", "."))
    if a is not None and b is not None:  # hh:mm:ss
        return int(a) * 3600 + int(b) * 60 + seconds
    if a is not None:  # mm:ss
        return int(a) * 60 + seconds
    return seconds


def format_time(seconds: float, decimals: int = 1) -> str:
    """Segundos → ``m:ss.s`` o ``h:mm:ss.s`` (el formato que acepta :func:`parse_time`)."""
    m, s = divmod(round(seconds, decimals), 60)
    h, m = divmod(int(m), 60)
    width = 3 + decimals if decimals else 2
    sec = f"{s:0{width}.{decimals}f}"
    return f"{h}:{m:02d}:{sec}" if h else f"{m}:{sec}"


@dataclass(frozen=True, slots=True)
class Interval:
    row: int  # línea del CSV (1 = encabezado), para los mensajes
    clip: Path
    camera_id: str
    start_s: float
    end_s: float
    label: str
    labeler: str
    reviewer: str = ""
    notes: str = ""
    source: Path | None = None  # CSV de donde viene la fila

    @property
    def family(self) -> str:
        return family(self.label)

    def contains(self, t: float) -> bool:
        return self.start_s <= t < self.end_s


@dataclass
class Issue:
    row: int
    level: str  # "error" o "aviso"
    message: str
    source: str = ""  # nombre del CSV, si hay varios

    def __str__(self) -> str:
        where = f"{self.source}, " if self.source else ""
        return f"{where}línea {self.row}: {self.level}: {self.message}"


@dataclass
class LabelSet:
    path: Path
    intervals: list[Interval] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)  # CSV leídos

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    def by_clip(self) -> dict[Path, list[Interval]]:
        out: dict[Path, list[Interval]] = defaultdict(list)
        for iv in self.intervals:
            out[iv.clip].append(iv)
        return dict(out)


def labels_path_for(video: Path) -> Path:
    """CSV de etiquetas de un clip: mismo nombre que el video."""
    base = video.with_suffix("")
    return base.with_name(base.name + LABELS_SUFFIX)


def read_labels(path: str | Path) -> LabelSet:
    """Lee un CSV, o todos los ``*.etiquetas.csv`` de una carpeta (sin ``_historial``).

    Acumula los problemas de formato en ``issues`` (no lanza excepciones por fila).
    """
    path = Path(path)
    ls = LabelSet(path)
    if path.is_dir():
        files = sorted(f for f in path.rglob(f"*{LABELS_SUFFIX}")
                       if not excluded(f.relative_to(path).parts))
        for f in files:
            _read_file(f, ls, source=str(f.relative_to(path)))
    else:
        _read_file(path, ls)
    return ls


def _read_file(path: Path, ls: LabelSet, source: str = "") -> None:
    ls.files.append(path)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in COLUMNS[:6] if c not in (reader.fieldnames or [])]
        if missing:
            ls.issues.append(Issue(1, "error", f"faltan columnas: {', '.join(missing)}",
                                   source))
            return
        for n, row in enumerate(reader, start=2):
            if not any((v or "").strip() for v in row.values()):
                continue  # fila vacía
            try:
                label = (row["clase"] or "").strip()
                family(label)
                start, end = parse_time(row["inicio"]), parse_time(row["fin"])
            except ValueError as exc:
                ls.issues.append(Issue(n, "error", str(exc), source))
                continue
            clip = Path((row["clip"] or "").strip())
            if not clip.is_absolute():
                clip = (path.parent / clip).resolve()
            ls.intervals.append(Interval(
                n, clip, (row["camara"] or "").strip(), start, end, label,
                (row["etiquetador"] or "").strip(), (row.get("revisor") or "").strip(),
                (row.get("notas") or "").strip(), path))


def write_clip_labels(csv_path: Path, video: Path, camera_id: str, rows: list[dict]) -> None:
    """Escribe el CSV de un clip (atómico). ``rows``: inicio/fin en segundos, clase, etc.

    La columna ``clip`` lleva solo el nombre del video, que está en la misma carpeta.
    """
    tmp = csv_path.with_name(csv_path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (float(r["inicio"]), float(r["fin"]))):
            w.writerow({
                "clip": video.name, "camara": camera_id,
                "inicio": format_time(float(r["inicio"]), 3),
                "fin": format_time(float(r["fin"]), 3),
                "clase": r["clase"], "etiquetador": (r.get("etiquetador") or "").strip(),
                "revisor": (r.get("revisor") or "").strip(),
                "notas": (r.get("notas") or "").strip(),
            })
    tmp.replace(csv_path)


def validate(ls: LabelSet, durations: dict[Path, float] | None = None) -> LabelSet:
    """Agrega a ``ls.issues`` los problemas de contenido (reglas 1 a 3 del módulo)."""
    durations = durations or {}

    def err(iv: Interval, msg: str) -> None:
        ls.issues.append(Issue(iv.row, "error", msg, iv.source.name if iv.source else ""))

    for iv in ls.intervals:
        if not iv.labeler:
            err(iv, "falta el etiquetador")
        if iv.end_s <= iv.start_s:
            err(iv, f"el fin ({format_time(iv.end_s)}) no es posterior al "
                    f"inicio ({format_time(iv.start_s)})")
        dur = durations.get(iv.clip)
        if dur is not None and iv.end_s > dur + 0.5:
            err(iv, f"el fin ({format_time(iv.end_s)}) excede la duración del "
                    f"clip ({format_time(dur)})")
        if not iv.clip.exists():
            err(iv, f"no existe el clip {iv.clip}")
    for clip, ivs in ls.by_clip().items():
        cams = {iv.camera_id for iv in ivs if iv.camera_id}
        if len(cams) > 1:
            err(ivs[0], f"el clip {clip.name} aparece con varias cámaras: {sorted(cams)}")
        states = sorted((iv for iv in ivs if iv.family in ("estado", "incierto")),
                        key=lambda i: i.start_s)
        for a, b in zip(states, states[1:], strict=False):
            if b.start_s < a.end_s - 1e-6:
                err(b, f"se superpone con la línea {a.row} ({a.label} hasta "
                       f"{format_time(a.end_s)}): un clip tiene un estado a la vez")
    return ls


def labels_at(intervals: list[Interval], t: float,
              guard_s: float = 0.0) -> tuple[str | None, list[str], bool]:
    """Etiquetas vigentes en ``t``: (estado, calidades, incierto).

    ``guard_s`` descarta el estado en los primeros y últimos segundos de su intervalo, donde
    la transición es ambigua (el instante exacto de inicio de un pulpeo es discutible).
    """
    state, quality, uncertain = None, [], False
    for iv in intervals:
        if not iv.contains(t):
            continue
        if iv.family == "estado":
            if iv.start_s + guard_s <= t < iv.end_s - guard_s:
                state = iv.label
            else:
                uncertain = True
        elif iv.family == "calidad":
            quality.append(iv.label)
        else:
            uncertain = True
    return state, sorted(quality), uncertain
