"""Muestreo por tiempo y ventana de rasgos para el modelo temporal.

El FPS real de las cámaras varía entre 2 y 30, así que el modelo temporal no puede
recibir "los últimos N cuadros": N cuadros serían 0,3 s a 30 FPS y 5 s a 2 FPS. En su lugar se
muestrea por tiempo: a lo más un cuadro por cada período ``1 / sample_fps`` de ``t_ref``.
La ventana se define en segundos y se entrega con un número fijo de pasos, de modo que el
modelo ve siempre la misma escala de tiempo.

:class:`TimeSampler` se usa igual al extraer el conjunto de datos y al inferir en vivo.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np


class TimeSampler:
    """Acepta a lo más un cuadro por período de ``1 / fps`` segundos de ``t_ref``.

    Cada cuadro cae en una "casilla" ``floor((t - t0) * fps)``; se acepta el primero de cada
    casilla nueva. Si ``t_ref`` retrocede (un archivo que vuelve a empezar), se reinicia.
    """

    def __init__(self, fps: float) -> None:
        if fps <= 0:
            raise ValueError("fps debe ser positivo")
        self.fps = fps
        self._t0: float | None = None
        self._last_slot = -1
        self._last_t = -math.inf

    def reset(self) -> None:
        self._t0, self._last_slot, self._last_t = None, -1, -math.inf

    def accept(self, t_ref: float) -> bool:
        if t_ref < self._last_t:
            self.reset()
        self._last_t = t_ref
        if self._t0 is None:
            self._t0 = t_ref
        slot = math.floor((t_ref - self._t0) * self.fps + 1e-9)
        if slot <= self._last_slot:
            return False
        self._last_slot = slot
        return True


class FeatureWindow:
    """Últimos ``window_s`` segundos de vectores de rasgos, como arreglo de ``steps`` pasos.

    Se alimenta con los cuadros que acepta :class:`TimeSampler`. :meth:`array` devuelve
    ``None`` hasta que la ventana cubre al menos ``min_cover`` de su duración, y luego un
    arreglo ``(steps, d)``: para cada instante objetivo ``t_end - window_s + k·dt`` se toma el
    vector más reciente no posterior a él (retención de orden cero), lo que tolera huecos
    cortos sin inventar valores.
    """

    def __init__(self, window_s: float, steps: int, min_cover: float = 0.8,
                 max_gap_s: float | None = None) -> None:
        if window_s <= 0 or steps < 1:
            raise ValueError("window_s > 0 y steps >= 1")
        self.window_s = window_s
        self.steps = steps
        self.min_cover = min_cover
        # Un hueco mayor que este (cámara detenida) invalida la ventana.
        self.max_gap_s = max_gap_s if max_gap_s is not None else window_s / 2
        self._items: deque[tuple[float, np.ndarray]] = deque()

    def clear(self) -> None:
        self._items.clear()

    def add(self, t_ref: float, feature: np.ndarray) -> None:
        if self._items and t_ref < self._items[-1][0]:
            self._items.clear()  # el tiempo retrocedió: archivo en bucle o fuente reiniciada
        self._items.append((t_ref, np.asarray(feature, dtype=np.float32)))
        # Se guarda un vector anterior al inicio de la ventana, para la retención de orden cero.
        while len(self._items) > 1 and self._items[1][0] <= t_ref - self.window_s:
            self._items.popleft()

    def array(self) -> np.ndarray | None:
        if not self._items:
            return None
        t_end = self._items[-1][0]
        t_start = t_end - self.window_s
        times = [t for t, _ in self._items]
        if t_end - max(times[0], t_start) < self.min_cover * self.window_s:
            return None
        if len(times) > 1 and float(np.max(np.diff(times))) > self.max_gap_s:
            return None
        dt = self.window_s / self.steps
        out = []
        j = 0
        for k in range(1, self.steps + 1):
            target = t_start + k * dt
            while j + 1 < len(times) and times[j + 1] <= target + 1e-9:
                j += 1
            out.append(self._items[j][1])
        return np.stack(out)
