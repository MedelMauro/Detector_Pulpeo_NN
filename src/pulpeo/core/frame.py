"""Contrato de datos `Frame`: un cuadro con sus marcas de tiempo."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


@dataclass(frozen=True, slots=True)
class Frame:
    """Cuadro de video entregado por una fuente.

    Relojes:
      - ``t_capture``: reloj monotónico [s] al recibir el cuadro. No retrocede.
      - ``t_wall``: hora UTC de recepción, para registros y publicación.
      - ``t_source_ms``: marca de tiempo de la fuente ya saneada (PTS en archivos), o ``None``
        en fuentes en vivo. Es la referencia de Δt cuando existe.
      - ``t_source_raw_ms``: PTS tal como lo entregó el contenedor, para trazabilidad.

    ``jpeg`` conserva los bytes originales cuando la fuente es MJPEG, para grabar sin
    recomprimir.

    ``loop`` es la pasada de un archivo con ``loop=True`` (0 la primera). La línea de tiempo
    continúa entre pasadas, así que solo con este campo se sabe que el contenido se repite.
    """

    camera_id: str
    seq: int
    t_capture: float
    t_wall: datetime
    image: np.ndarray = field(repr=False)
    t_source_ms: float | None = None
    t_source_raw_ms: float | None = None
    ts_corrected: bool = False
    jpeg: bytes | None = field(default=None, repr=False)  # JPEG original (fuentes MJPEG)
    loop: int = 0  # pasada del archivo en bucle (0 = primera; siempre 0 en vivo)

    @property
    def t_ref(self) -> float:
        """Tiempo de referencia [s] para calcular Δt entre cuadros de una misma fuente."""
        if self.t_source_ms is not None:
            return self.t_source_ms / 1000.0
        return self.t_capture

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])
