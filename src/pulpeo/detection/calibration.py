"""Calibración de probabilidades por escalado de temperatura.

Las redes profundas suelen ser sobreconfiadas: dicen 0,99 cuando aciertan bastante menos.
El escalado por temperatura divide los *logits* por un único escalar ``T > 0`` ajustado en el
conjunto de validación (nunca en prueba) minimizando la log-verosimilitud negativa. No
cambia la clase predicha (el orden de los logits se mantiene), solo la confianza declarada, que
es la que ve el operador y la que usa la alarma.
"""

from __future__ import annotations

import math

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Log-verosimilitud negativa media."""
    p = softmax(logits, temperature)
    idx = np.arange(len(labels))
    return float(-np.mean(np.log(np.clip(p[idx, labels], 1e-12, None))))


def fit_temperature(logits: np.ndarray, labels: np.ndarray,
                    t_min: float = 0.05, t_max: float = 20.0, iters: int = 80) -> float:
    """Temperatura que minimiza la NLL (búsqueda de sección áurea en ``log T``).

    La NLL es unimodal en ``log T`` en la práctica; la búsqueda no necesita gradientes ni
    dependencias externas, y el resultado es reproducible.
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    a, b = math.log(t_min), math.log(t_max)
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll(logits, labels, math.exp(c)), nll(logits, labels, math.exp(d))
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll(logits, labels, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll(logits, labels, math.exp(d))
    return math.exp((a + b) / 2)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    """ECE: diferencia media (ponderada) entre confianza y exactitud por tramos de confianza."""
    probs = np.asarray(probs)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == np.asarray(labels)).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)
