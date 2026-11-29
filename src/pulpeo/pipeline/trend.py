"""Tendencia reciente y alarmas del labio de una cámara.

Guarda, en memoria y por cámara, los últimos minutos de la velocidad de rebose y del estado
del labio (una muestra cada ``period_s``), y los eventos de alarma del labio: cuando queda
a la vista (sin rebose), cuando se cubre de nuevo, cuando la celda se declara hundida y
cuando se recupera. El panel lo muestra como una tendencia de los últimos 3 minutos.

Los tiempos son de reloj (``time.time()``), porque la tendencia se mira en vivo; el análisis
sigue usando ``Frame.t_ref``.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

EVENT_LABELS = {
    "labio_visible": "Labio a la vista (sin rebose)",
    "labio_cubierto": "Rebose restablecido",
    "celda_hundida": "Celda hundida",
    "celda_recuperada": "Celda recuperada",
}


@dataclass(frozen=True, slots=True)
class TrendPoint:
    t: float
    velocity: float | None  # mm/s (o px/s si la cámara no tiene escala)
    lip_fraction: float | None
    lip_detected: bool
    sunk: bool


class TrendRecorder:
    """Historia corta (``keep_s``) de velocidad y labio, con detección de eventos."""

    def __init__(self, keep_s: float = 600.0, period_s: float = 0.5) -> None:
        self.keep_s = keep_s
        self.period_s = period_s
        self._points: deque[TrendPoint] = deque()
        self._events: deque[tuple[float, str]] = deque()
        self._last: TrendPoint | None = None
        self._bucket_t = -float("inf")  # inicio del período de la última muestra
        self._lock = threading.Lock()

    def add(self, t: float, velocity: float | None, lip_fraction: float | None = None,
            lip_detected: bool = False, sunk: bool = False) -> None:
        with self._lock:
            prev = self._last
            if prev is not None:
                if lip_detected != prev.lip_detected:
                    self._events.append((t, "labio_visible" if lip_detected else "labio_cubierto"))
                if sunk != prev.sunk:
                    self._events.append((t, "celda_hundida" if sunk else "celda_recuperada"))
            elif lip_detected:
                self._events.append((t, "labio_visible"))
                if sunk:
                    self._events.append((t, "celda_hundida"))
            p = TrendPoint(t, velocity, lip_fraction, lip_detected, sunk)
            self._last = p
            if self._points and t - self._bucket_t < self.period_s:
                self._points[-1] = p  # una muestra por período: la más reciente
            else:
                self._points.append(p)
                self._bucket_t = t
            while self._points and t - self._points[0].t > self.keep_s:
                self._points.popleft()
            while self._events and t - self._events[0][0] > self.keep_s:
                self._events.popleft()

    def clear(self) -> None:
        with self._lock:
            self._points.clear()
            self._events.clear()
            self._last = None
            self._bucket_t = -float("inf")

    def snapshot(self, now: float, window_s: float = 180.0) -> dict:
        with self._lock:
            pts = [p for p in self._points if now - p.t <= window_s]
            evs = [(t, k) for t, k in self._events if now - t <= window_s]
            last = self._last
        return {
            "now": now,
            "window_s": window_s,
            "points": [[round(p.t, 3), None if p.velocity is None else round(p.velocity, 3),
                        None if p.lip_fraction is None else round(p.lip_fraction, 3),
                        int(p.lip_detected), int(p.sunk)] for p in pts],
            "events": [{"t": t, "kind": k, "label": EVENT_LABELS[k]} for t, k in evs],
            "active": {"lip_detected": bool(last and last.lip_detected),
                       "sunk": bool(last and last.sunk)},
        }
