"""Métricas de la detección de pulpeo. Solo numpy.

- Por ventana: precisión, exhaustividad, F1 y Fβ por clase, matriz de confusión, área
  bajo la curva precisión–exhaustividad (PR-AUC, métrica sin umbral) y, como referencia, el
  área bajo la curva ROC.
- Por evento (lo que vive el operador): fracción de pulpeos con alarma, latencia desde el
  inicio etiquetado, falsas alarmas por turno y precisión de las activaciones.

Fβ = (1 + β²)·P·R / (β²·P + R). Con β = 2 la exhaustividad (los pulpeos perdidos) pesa más
que la precisión (las falsas alarmas): perder un pulpeo es más grave (van Rijsbergen, 1979).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    m = np.zeros((n, n), np.int64)
    np.add.at(m, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return m


def f1_scores(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    m = confusion(y_true, y_pred, n)
    tp = np.diag(m).astype(float)
    prec = tp / np.maximum(m.sum(0), 1)
    rec = tp / np.maximum(m.sum(1), 1)
    return np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)


def fbeta(precision: float, recall: float, beta: float = 2.0) -> float:
    """Fβ a partir de la precisión y la exhaustividad (0 si ambas son 0)."""
    b2 = beta * beta
    den = b2 * precision + recall
    return float((1 + b2) * precision * recall / den) if den > 0 else 0.0


def prf(scores: np.ndarray, positive: np.ndarray, threshold: float,
        betas: tuple[float, ...] = (0.5, 1.0, 2.0)) -> dict:
    """Precisión, exhaustividad y Fβ de la clase positiva con ``score >= threshold``."""
    positive = np.asarray(positive, bool)
    pred = np.asarray(scores) >= threshold
    tp = float(np.sum(pred & positive))
    p = tp / max(float(pred.sum()), 1.0)
    r = tp / max(float(positive.sum()), 1.0)
    out = {"precision": p, "exhaustividad": r, "vp": int(tp),
           "fp": int(pred.sum() - tp), "fn": int(positive.sum() - tp)}
    out.update({f"f{b:g}".replace(".", "_"): fbeta(p, r, b) for b in betas})
    return out


THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def off_threshold(on: float) -> float:
    """Umbral de desactivación de la alarma: 0,3 bajo el de activación, sin bajar de su mitad."""
    return round(max(on - 0.3, on / 2), 3)


def choose_threshold(p: np.ndarray, positive: np.ndarray, beta: float = 2.0,
                     grid: np.ndarray = THRESHOLD_GRID) -> float:
    """Umbral de la grilla (0,05 a 0,95) que maximiza el Fβ de la clase positiva.

    Si varios umbrales empatan, se toma el del centro del tramo empatado: queda más lejos de
    los dos extremos donde el Fβ empieza a caer.
    """
    positive = np.asarray(positive, bool)
    f = np.array([prf(p, positive, float(t), (beta,))[f"f{beta:g}".replace(".", "_")]
                  for t in grid])
    best = np.flatnonzero(f >= f.max() - 1e-9)
    return float(grid[best[len(best) // 2]])


def per_class(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    n = len(classes)
    m = confusion(y_true, y_pred, n)
    tp = np.diag(m).astype(float)
    prec = tp / np.maximum(m.sum(0), 1)
    rec = tp / np.maximum(m.sum(1), 1)
    f1 = f1_scores(y_true, y_pred, n)
    return {c: {"precision": float(prec[i]), "exhaustividad": float(rec[i]), "f1": float(f1[i]),
                "soporte": int(m[i].sum())} for i, c in enumerate(classes)}


def average_precision(scores: np.ndarray, positive: np.ndarray) -> float | None:
    """Área bajo la curva precisión–exhaustividad (precisión media, sin interpolar)."""
    positive = np.asarray(positive, bool)
    n_pos = int(positive.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-np.asarray(scores), kind="stable")
    hits = positive[order]
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(hits) + 1)
    return float(np.sum(precision[hits]) / n_pos)


def pr_curve(scores: np.ndarray, positive: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-np.asarray(scores), kind="stable")
    hits = np.asarray(positive, bool)[order]
    tp = np.cumsum(hits)
    return tp / max(int(hits.sum()), 1), tp / np.arange(1, len(hits) + 1)  # (recall, precision)


def roc_curve(scores: np.ndarray, positive: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(tasa de falsos positivos, exhaustividad) al recorrer los puntajes de mayor a menor."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    hits = np.asarray(positive, bool)[order]
    tp, fp = np.cumsum(hits), np.cumsum(~hits)
    tpr = np.concatenate([[0.0], tp / max(int(hits.sum()), 1)])
    fpr = np.concatenate([[0.0], fp / max(int((~hits).sum()), 1)])
    return fpr, tpr


def roc_auc(scores: np.ndarray, positive: np.ndarray) -> float | None:
    """Área bajo la curva ROC = probabilidad de que un positivo puntúe más que un negativo."""
    positive = np.asarray(positive, bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    from scipy.stats import rankdata

    ranks = rankdata(scores)  # empates: rango medio
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@dataclass
class EventResult:
    start: float
    end: float
    detected: bool
    latency_s: float | None


def rising_edges(times: np.ndarray, active: np.ndarray) -> list[float]:
    prev = np.concatenate([[False], active[:-1]])
    return [float(t) for t in times[active & ~prev]]


def event_metrics(times: np.ndarray, active: np.ndarray, events: list[tuple[float, float]],
                  tolerance_s: float = 30.0) -> tuple[list[EventResult], list[float]]:
    """Eventos detectados con su latencia, y activaciones que no corresponden a un evento.

    Un pulpeo se considera detectado si la alarma está activa en algún momento entre su
    inicio y ``fin + tolerance_s``; la latencia es el tiempo hasta el primer instante activo
    desde el inicio. Una activación es falsa si ocurre fuera de todo pulpeo (ampliado en
    ``tolerance_s`` después de su fin).
    """
    times = np.asarray(times, float)
    active = np.asarray(active, bool)
    results = []
    for a, b in events:
        m = (times >= a) & (times <= b + tolerance_s) & active
        hit = bool(m.any())
        results.append(EventResult(a, b, hit, float(times[m][0] - a) if hit else None))
    false = [t for t in rising_edges(times, active)
             if not any(a <= t <= b + tolerance_s for a, b in events)]
    return results, false


def event_summary(results: list[EventResult], activations: int, false: int,
                  hours: float, shift_h: float = 12.0, beta: float = 2.0) -> dict:
    """Métricas por evento: exhaustividad, precisión de las activaciones y Fβ por evento.

    La precisión es la fracción de activaciones de la alarma que no son falsas (caen en un
    pulpeo o en su tolerancia).
    """
    n = len(results)
    det = sum(e.detected for e in results)
    rec = det / n if n else None
    prec = (activations - false) / activations if activations else None
    lat = [e.latency_s for e in results if e.detected]
    return {"eventos": n, "detectados": det, "exhaustividad": rec,
            "activaciones": activations, "falsas": false, "precision": prec,
            f"f{beta:g}": None if rec is None or prec is None else fbeta(prec, rec, beta),
            "falsas_por_turno": false / (hours / shift_h) if hours else None,
            "latencia_mediana_s": float(np.median(lat)) if lat else None}
