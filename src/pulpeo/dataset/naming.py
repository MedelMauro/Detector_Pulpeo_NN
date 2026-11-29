"""Resumen de las condiciones de un clip etiquetado.

El panel lo muestra junto a cada clip de la lista (por ejemplo, «Pulpeo ×2 · Cámara sucia ×1»)
para ver de un vistazo qué contiene sin abrirlo:

- ``pulpeo2-sucia1``: 2 intervalos de pulpeo y 1 de cámara sucia;
- ``normal``: solo rebose normal (o incierto), sin eventos;
- ``sin-etiquetas``: sin intervalos.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

# Nombres de clip reconocidos:
#  - grabador de video de planta:  C1_20261123_231249_clip001.avi  (hora local del grabador)
#  - pulpeo record:                L9_C1_20261120T080000Z.mp4       (hora UTC)
_NAME_LOCAL = re.compile(r"^(?P<cam>.+?)_(?P<d>\d{8})_(?P<t>\d{6})(?:_.*)?$")
_NAME_UTC = re.compile(r"^(?P<cam>.+?)_(?P<d>\d{8})T(?P<t>\d{6})Z(?:_.*)?$")


@dataclass(frozen=True, slots=True)
class ClipName:
    camera_id: str
    start: datetime  # con zona UTC si el nombre la indica; si no, hora local sin zona


def parse_clip_name(stem: str) -> ClipName | None:
    """Cámara y hora de inicio a partir del nombre del clip (sin extensión), si las trae."""
    for rx, utc in ((_NAME_UTC, True), (_NAME_LOCAL, False)):
        m = rx.match(stem)
        if not m:
            continue
        try:
            start = datetime.strptime(m["d"] + m["t"], "%Y%m%d%H%M%S")
        except ValueError:
            continue
        return ClipName(m["cam"], start.replace(tzinfo=UTC) if utc else start)
    return None

# Orden y abreviatura de las condiciones en el resumen.
TAGS: dict[str, str] = {
    "pulpeo": "pulpeo",
    "celda_hundida": "hundida",
    "celda_vacia": "vacia",
    "camara_sucia": "sucia",
    "costrones": "costrones",
}


def condition_tag(labels: Iterable[str]) -> str:
    """``["rebose_normal", "pulpeo", "pulpeo", "camara_sucia"]`` → ``"pulpeo2-sucia1"``."""
    labels = list(labels)
    if not labels:
        return "sin-etiquetas"
    counts = Counter(labels)
    parts = [f"{tag}{counts[c]}" for c, tag in TAGS.items() if counts[c]]
    return "-".join(parts) or "normal"
