"""Pruebas de hipótesis e intervalos de confianza de la evaluación.

En vez de exigir un valor fijo (F1 ≥ 0,8), se prueba si el desempeño supera con significancia
estadística un valor de referencia ``m0`` (0,5), con nivel de significancia α = 0,05:

- Exhaustividad por evento (H₀: r ≤ m0): prueba binomial exacta unilateral. Cada
  pulpeo de la prueba es un ensayo; se calcula la probabilidad de detectar ``k`` o más de ``n``
  si la exhaustividad real fuera ``m0``.
- Métricas por ventana (F2, PR-AUC): las ventanas vecinas son casi iguales y no son
  independientes, así que se usa ***bootstrap* por clips** (Efron y Tibshirani, 1993): se
  sortean clips completos con reemplazo y se recalcula la métrica. El valor p unilateral es la
  fracción de réplicas con la métrica ≤ ``m0``.
- Comparación de modelos (H₀: el elegido no supera al otro): *bootstrap* pareado de la
  diferencia, con los mismos clips sorteados para ambos modelos. Como se compara contra varios
  modelos, los valores p se ajustan con el método de Holm (1979).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def binomial_greater(k: int, n: int, p0: float = 0.5) -> float:
    """Valor p de H₀: p ≤ p0 frente a H₁: p > p0, habiendo observado ``k`` éxitos en ``n``."""
    from scipy.stats import binom

    if n <= 0:
        return float("nan")
    return float(binom.sf(k - 1, n, p0))


def binomial_power(n: int, p_true: float, p0: float = 0.5,
                   alpha: float = 0.05) -> tuple[int, float]:
    """(éxitos mínimos para rechazar H₀, potencia si la proporción real es ``p_true``)."""
    from scipy.stats import binom

    k = next((k for k in range(n + 1) if binom.sf(k - 1, n, p0) <= alpha), n + 1)
    return k, float(binom.sf(k - 1, n, p_true)) if k <= n else 0.0


def cluster_bootstrap(metric: Callable[[np.ndarray], float], n_clusters: int,
                      n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Réplicas *bootstrap* de ``metric(índices de clips sorteados con reemplazo)``."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = metric(rng.integers(0, n_clusters, n_clusters))
    return out


def bootstrap_indices(n_clusters: int, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Sorteos (n_boot, n_clusters) reutilizables para comparaciones pareadas."""
    return np.random.default_rng(seed).integers(0, n_clusters, (n_boot, n_clusters))


def ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Intervalo percentil bilateral (se ignoran las réplicas sin valor)."""
    s = samples[np.isfinite(samples)]
    if not len(s):
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))


def p_greater(samples: np.ndarray, m0: float) -> float:
    """Valor p unilateral de H₀: métrica ≤ m0, con las réplicas *bootstrap* (corrección +1)."""
    s = samples[np.isfinite(samples)]
    if not len(s):
        return float("nan")
    return float((np.sum(s <= m0) + 1) / (len(s) + 1))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Valores p ajustados por Holm (controla el error de familia al comparar varios modelos)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()
