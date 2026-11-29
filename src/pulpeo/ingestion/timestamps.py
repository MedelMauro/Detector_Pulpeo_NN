"""Saneamiento de marcas de tiempo de archivos de video.

Los archivos grabados desde streams pueden traer PTS que retroceden o que saltan sin que
haya pasado tiempo real. A la vez, el FPS real de
las cámaras es variable (de 2 a 30 FPS), así que un salto grande también puede ser legítimo.
Por eso la regla por defecto es conservadora: solo se corrige lo físicamente imposible.
"""

from __future__ import annotations

from collections import deque
from statistics import median


class TimestampSanitizer:
    """Convierte una secuencia de PTS en una línea de tiempo estrictamente creciente.

    Un cuadro es inválido si su Δt:
      - no es positivo (retroceso o repetición): siempre se corrige;
      - supera ``max_gap_ms`` (por defecto 1000 ms, es decir, menos de 1 FPS);
      - supera ``max_gap_factor`` × Δt típico, solo si se activa (archivos con PTS
        defectuosos conocidos; no se recomienda con FPS realmente variable).

    El tiempo saneado es ``t = pts + offset``. Ante un cuadro inválido se fija
    ``t = último + Δt típico`` y se recalcula ``offset``; así la línea de tiempo sigue
    siendo continua y los cuadros siguientes vuelven a respetar el espaciado de sus PTS.
    El Δt típico es la mediana de los últimos ``window`` intervalos válidos.
    """

    def __init__(
        self,
        nominal_fps: float | None,
        *,
        max_gap_ms: float | None = 1000.0,
        max_gap_factor: float | None = None,
        window: int = 31,
    ) -> None:
        fps = nominal_fps if nominal_fps and nominal_fps > 0 else 30.0
        self._nominal_dt_ms = 1000.0 / fps
        self._max_gap_ms = max_gap_ms
        self._max_gap_factor = max_gap_factor
        self._dts: deque[float] = deque(maxlen=window)
        self._last_ms: float | None = None
        self._offset_ms = 0.0
        self._restart_pending = False
        self.corrected_count = 0

    @property
    def typical_dt_ms(self) -> float:
        return median(self._dts) if self._dts else self._nominal_dt_ms

    def restart(self) -> None:
        """Continúa la línea de tiempo cuando el archivo se reinicia (``loop``).

        El siguiente PTS se ancla a ``último + Δt típico``, sin contarlo como corrección.
        """
        self._restart_pending = self._last_ms is not None

    def _is_valid(self, dt: float) -> bool:
        if dt <= 0:
            return False
        if self._max_gap_ms is not None and dt > self._max_gap_ms:
            return False
        return not (
            self._max_gap_factor is not None and dt > self._max_gap_factor * self.typical_dt_ms
        )

    def update(self, raw_ms: float | None) -> tuple[float, bool]:
        """Devuelve ``(t_saneado_ms, fue_corregido)`` para el PTS ``raw_ms``."""
        if self._last_ms is None:
            t = raw_ms if raw_ms is not None and raw_ms >= 0 else 0.0
            self._offset_ms = t - (raw_ms if raw_ms is not None else 0.0)
            self._last_ms = t
            return t, False

        dt_typ = self.typical_dt_ms
        if self._restart_pending:
            self._restart_pending = False
            t = self._last_ms + dt_typ
            self._offset_ms = t - (raw_ms if raw_ms is not None else t)
            self._last_ms = t
            return t, False

        if raw_ms is not None:
            t = raw_ms + self._offset_ms
            dt = t - self._last_ms
            if self._is_valid(dt):
                self._dts.append(dt)
                self._last_ms = t
                return t, False

        t = self._last_ms + dt_typ
        if raw_ms is not None:
            self._offset_ms = t - raw_ms
        self._last_ms = t
        self.corrected_count += 1
        return t, True
