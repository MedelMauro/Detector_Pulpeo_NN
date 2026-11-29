"""Control de la tasa de análisis con FPS de entrada variable."""

from __future__ import annotations

from collections import deque


class RateLimiter:
    """Decima cuadros por tiempo, no por cantidad.

    Deja pasar un cuadro solo si han transcurrido al menos ``1 / max_fps`` segundos (de la
    línea de tiempo de la fuente) desde el último aceptado. Así, con una cámara a 30 FPS y
    ``max_fps=10`` se analizan ~10 cuadros/s, y con una cámara a 3 FPS se analizan todos.
    Se tolera un 10 % de anticipo para no descartar cuadros que llegan con *jitter*.
    """

    def __init__(self, max_fps: float | None, tolerance: float = 0.1) -> None:
        self._min_dt = None if max_fps is None else (1.0 - tolerance) / max_fps
        self._last: float | None = None

    def accept(self, t: float) -> bool:
        if self._min_dt is None:
            return True
        if self._last is None or t - self._last >= self._min_dt or t < self._last:
            self._last = t
            return True
        return False


class FpsMeter:
    """FPS medido sobre una ventana deslizante de tiempo (robusto a FPS variable)."""

    def __init__(self, window_s: float = 5.0) -> None:
        self._window_s = window_s
        self._times: deque[float] = deque()

    def tick(self, t: float) -> None:
        self._times.append(t)
        while self._times and t - self._times[0] > self._window_s:
            self._times.popleft()

    @property
    def fps(self) -> float | None:
        if len(self._times) < 2:
            return None
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else None
