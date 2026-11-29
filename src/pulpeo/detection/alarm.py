"""Alarma con histéresis y retardos en segundos.

Una probabilidad que oscila alrededor del umbral haría "parpadear" la alarma, y el informe de
fase 2 fija un máximo de 2 falsas alarmas por turno y cámara. Por eso la alarma:

- se activa cuando la probabilidad supera ``on_threshold`` de forma sostenida durante
  ``on_delay_s`` segundos;
- se desactiva cuando baja de ``off_threshold`` (< ``on_threshold``) de forma sostenida
  durante ``off_delay_s`` segundos;
- entre ambos umbrales mantiene su estado (histéresis).

Los tiempos se miden con ``t_ref``, no contando cuadros. Si la calidad de imagen es
insuficiente (``valid=False``), la alarma no cambia de estado y los temporizadores se reinician:
con la cámara sucia el sistema declara baja confianza en lugar de alarmar.
Los umbrales se eligen solo con el conjunto de validación.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AlarmState:
    active: bool
    probability: float | None
    since: float | None  # t_ref del último cambio de estado
    changed: bool  # cambió en esta actualización


class HysteresisAlarm:
    def __init__(self, on_threshold: float = 0.7, off_threshold: float = 0.4,
                 on_delay_s: float = 5.0, off_delay_s: float = 10.0) -> None:
        if not 0.0 <= off_threshold < on_threshold <= 1.0:
            raise ValueError("Se requiere 0 <= off_threshold < on_threshold <= 1")
        if on_delay_s < 0 or off_delay_s < 0:
            raise ValueError("Los retardos no pueden ser negativos")
        self.on_threshold = on_threshold
        self.off_threshold = off_threshold
        self.on_delay_s = on_delay_s
        self.off_delay_s = off_delay_s
        self.reset()

    def reset(self) -> None:
        self.active = False
        self._since: float | None = None
        self._pending_from: float | None = None  # inicio de la condición de cambio
        self._last_t: float | None = None

    def update(self, t_ref: float, probability: float | None, valid: bool = True) -> AlarmState:
        if self._last_t is not None and t_ref < self._last_t:
            self.reset()  # el tiempo retrocedió (archivo en bucle)
        self._last_t = t_ref
        changed = False
        if probability is None or not valid:
            self._pending_from = None
        else:
            wants_change = (probability >= self.on_threshold if not self.active
                            else probability <= self.off_threshold)
            if not wants_change:
                self._pending_from = None
            else:
                if self._pending_from is None:
                    self._pending_from = t_ref
                delay = self.off_delay_s if self.active else self.on_delay_s
                if t_ref - self._pending_from >= delay:
                    self.active = not self.active
                    self._since = t_ref
                    self._pending_from = None
                    changed = True
        return AlarmState(self.active, probability, self._since, changed)
