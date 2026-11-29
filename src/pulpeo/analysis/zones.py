"""Varias zonas de rebose en una cámara.

Una celda cuadrada puede rebosar por dos lados a la vez. Cada zona tiene su área, su labio y su
sentido del flujo, pero la celda tiene una sola velocidad: las zonas son una extensión de
la zona principal (decisión del autor, 2026-10-23). Por eso:

  * velocidad: en cada par de cuadros se juntan los vectores de todas las zonas (cada uno
    proyectado sobre el flujo de su zona) y se aplica el mismo método que con una zona: la
    fracción mínima que cruza, sobre el total de vectores antes de los labios, y la
    mediana de los que cruzan; luego, la misma ventana de tiempo;
  * labio a la vista: la fracción a la vista se calcula sobre el largo total de todos los
    labios, con la misma histéresis, retardos y temporizador de celda hundida.

Con una sola zona el resultado es idéntico al del estimador de esa zona.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pulpeo.analysis.lip import LipState, LipStateMachine, visible_fraction
from pulpeo.analysis.velocity import PairDisplacement, VelocityResult, WindowedVelocity
from pulpeo.core.config import CalibrationConfig, LipConfig


@dataclass(slots=True)
class ZoneOutput:
    """Resultado de una zona (diagnóstico: la medición oficial es la de la celda)."""

    name: str
    result: VelocityResult | None
    lip: LipState | None


@dataclass(slots=True)
class CellResult:
    velocity: VelocityResult | None
    lip: LipState | None  # labio a la vista de la celda (todos los labios juntos)


class CellAggregator:
    """Junta las zonas de una cámara en una sola medición (ver el docstring del módulo)."""

    def __init__(self, calib: CalibrationConfig, lip: LipConfig, *, window_s: float = 2.0,
                 positive_only: bool = False) -> None:
        # la ventana de tiempo y la conversión a mm/s son las de la zona principal (misma escala)
        self._window = WindowedVelocity(calib.model_copy(update={"lip_polyline": []}),
                                        window_s, positive_only)
        self._lip = LipStateMachine(lip)
        self._min_fraction = lip.min_crossing_fraction
        self._last_t1: float | None = None

    def update(self, t_ref: float, estimators: list) -> CellResult:
        # Labio a la vista: todos los tramos de todos los labios, ponderados por su largo.
        segs = [s for e in estimators if e.lip_state is not None for s in e.lip_state.segments]
        lip_state = None
        if segs:
            frac = visible_fraction(segs)
            detected, visible_s, sunk = self._lip.update(frac, t_ref)
            lip_state = LipState(t_ref, frac, detected, visible_s, sunk, segs)

        # Par de cuadros: los vectores de todas las zonas, en una sola mediana.
        if all(e.last_values is not None for e in estimators) and estimators:
            last = estimators[0].pairs[-1] if estimators[0].pairs else None
            if last is not None and last.t1 == t_ref:
                if self._last_t1 is not None and last.t0 < self._last_t1:
                    self._window._pairs.clear()  # la línea de tiempo volvió atrás
                vals = np.concatenate([e.last_values for e in estimators])
                ups = [e.last_upstream_n for e in estimators]
                if any(n is not None for n in ups):  # con labio: fracción mínima que cruza
                    n = sum(n if n is not None else len(e.last_values)
                            for n, e in zip(ups, estimators, strict=True))
                    if n == 0 or len(vals) / n < self._min_fraction:
                        vals = vals[:0]
                d = float(np.median(vals)) if len(vals) else 0.0
                if lip_state is not None and lip_state.detected:
                    d = 0.0  # labio a la vista: no hay rebose
                coherence = float(np.mean([e.pairs[-1].coherence for e in estimators
                                           if e.pairs]))
                self._window._push(PairDisplacement(last.t0, last.t1, d, 0.0, coherence), t_ref)
                self._last_t1 = last.t1
        return CellResult(self._window.result(), lip_state)
