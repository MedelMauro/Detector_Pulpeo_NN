"""Figuras del protocolo de evaluación. Matplotlib, sin pantalla.

Estilo común: fondo claro, líneas finas, cuadrícula tenue, leyenda con dos o más series y
paleta categórica fija (azul, naranja, aguamarina), asignada siempre en el mismo orden.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from pulpeo.training.metrics import average_precision, pr_curve, prf, roc_curve

SERIES = ("#2a78d6", "#eb6834", "#1baf7a")  # categóricos 1–3, en orden fijo
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3de"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.dpi": 150, "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


def _d(v: float, n: int = 2) -> str:
    return f"{v:.{n}f}".replace(".", ",")


def _comma(x, _pos=None) -> str:
    return f"{x:g}".replace(".", ",")


def _save(fig, path: Path) -> None:
    from matplotlib.ticker import FuncFormatter

    for ax in fig.axes:  # coma decimal en los ejes (convención de la tesis)
        ax.xaxis.set_major_formatter(FuncFormatter(_comma))
        if ax.get_yticklabels() and not any(t.get_text() and not t.get_text()[0].isdigit()
                                            for t in ax.get_yticklabels()):
            ax.yaxis.set_major_formatter(FuncFormatter(_comma))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
    import matplotlib.pyplot as plt

    plt.close(fig)


def pr_roc(curves: list[tuple[str, np.ndarray, np.ndarray]], path: Path, note: str = "") -> None:
    """Curvas PR (izquierda) y ROC (derecha) de hasta tres modelos, con la referencia al azar.

    ``curves``: (nombre, puntajes, positivos) de las ventanas etiquetadas.
    """
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.6))
    prev = float(np.mean(curves[0][2]))
    for (name, s, y), c in zip(curves[:3], SERIES, strict=False):
        r, p = pr_curve(s, y)
        a.plot(r, p, color=c, lw=1.6, label=f"{name} (AP {_d(average_precision(s, y), 2)})")
        fpr, tpr = roc_curve(s, y)
        auc = float(np.trapezoid(tpr, fpr))
        b.plot(fpr, tpr, color=c, lw=1.6, label=f"{name} (AUC {_d(auc, 2)})")
    a.axhline(prev, color=INK2, ls="--", lw=0.9)
    a.text(0.02, prev + 0.02, f"azar = prevalencia ({_d(prev, 3)})", ha="left", va="bottom",
           color=INK2, fontsize=7.5)
    b.plot([0, 1], [0, 1], color=INK2, ls="--", lw=0.9)
    b.text(0.98, 0.9, "azar", ha="right", color=INK2, fontsize=7.5)
    a.set(xlabel="Exhaustividad (sensibilidad)", ylabel="Precisión", xlim=(0, 1),
          ylim=(0, 1.02), title="Curva precisión–exhaustividad (PR)")
    b.set(xlabel="Tasa de falsos positivos", ylabel="Exhaustividad (sensibilidad)",
          xlim=(0, 1), ylim=(0, 1.02), title="Curva ROC")
    a.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    b.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    if note:
        fig.suptitle(note, fontsize=8, color=INK2, x=0.01, ha="left")
    _save(fig, path)


def fbeta_vs_threshold(scores: np.ndarray, positive: np.ndarray, chosen: float, path: Path,
                       note: str = "") -> None:
    """F0,5, F1 y F2 según el umbral: con β mayor, el máximo se corre a umbrales más bajos."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2)
    for beta, c in zip((0.5, 1.0, 2.0), SERIES, strict=True):
        key = f"f{beta:g}".replace(".", "_")
        f = [prf(scores, positive, float(t), (beta,))[key] for t in grid]
        ax.plot(grid, f, color=c, lw=1.6, label=f"F{beta:g}".replace(".", ","))
        i = int(np.argmax(f))
        ax.plot(grid[i], f[i], "o", color=c, ms=5, mec="white", mew=1)
    ax.axvline(chosen, color=INK2, ls=":", lw=0.9)
    ax.text(chosen, 0.03, f" umbral elegido (F2): {_d(chosen, 2)}", color=INK2, fontsize=7.5,
            va="bottom")
    ax.set(xlabel="Umbral de probabilidad de pulpeo", ylabel="Fβ por ventana", xlim=(0, 1),
           ylim=(0, 1.02), title="Fβ según el umbral (validación)")
    ax.legend(loc="upper left", ncol=3)
    if note:
        fig.suptitle(note, fontsize=8, color=INK2, x=0.01, ha="left")
    _save(fig, path)


FAMILY = {"A": (0, "Visión clásica"), "B": (1, "YOLO sin modelo temporal"),
          "C": (1, "YOLO sin modelo temporal"), "D": (1, "YOLO sin modelo temporal"),
          "E": (2, "YOLO + modelo temporal")}


def comparison_forest(result: dict, path: Path, metric: str = "f2", m0: float = 0.5,
                      note: str = "") -> None:
    """F2 de cada modelo con su intervalo de 95 % y la referencia m₀ de la prueba de hipótesis."""
    plt = _plt()
    rows = result["modelos"]
    fig, ax = plt.subplots(figsize=(7.6, 0.34 * len(rows) + 1.7))
    seen = set()
    for i, m in enumerate(rows[::-1]):
        fam, label = FAMILY[m["nivel"]]
        lo, hi = m[f"{metric}_ic95"]
        c = SERIES[fam]
        ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round")
        ax.plot(m[metric], i, "o", color=c, ms=6, mec="white", mew=1.2,
                label=None if label in seen else label)
        seen.add(label)
    ax.axvline(m0, color=INK2, ls="--", lw=0.9)
    ax.text(m0, -0.9, f" m₀ = {_comma(m0)}", color=INK2, fontsize=7.5, va="center")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([("★ " if m["modelo"] == result.get("elegido") else "") +
                        f"{m['nivel']} · {m['modelo']}" for m in rows[::-1]], fontsize=7.5)
    ax.set(xlim=(0, 1), ylim=(-1.3, len(rows) - 0.5),
           xlabel="F2 por ventana (IC 95 %, bootstrap por clips)",
           title="Comparación de modelos ("
           f"{'validación' if result['particion'] == 'validacion' else result['particion']})")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7.5)
    if note:
        fig.suptitle(note, fontsize=8, color=INK2, x=0.01, ha="left")
    _save(fig, path)


def training_curves(cnn_results: Path | None, history: list[dict], path: Path,
                    note: str = "") -> None:
    """Pérdida de entrenamiento y validación por época: CNN (izquierda) y modelo temporal."""
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.4))
    if cnn_results is not None and cnn_results.is_file():
        with open(cnn_results, newline="", encoding="utf-8") as fh:
            rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(fh)]
        ep = [int(float(r["epoch"])) for r in rows]
        a.plot(ep, [float(r["train/loss"]) for r in rows], color=SERIES[0], lw=1.6,
               label="Entrenamiento")
        a.plot(ep, [float(r["val/loss"]) for r in rows], color=SERIES[1], lw=1.6,
               label="Validación")
        if "metrics/fbeta_pulpeo" in rows[0]:
            f = [float(r["metrics/fbeta_pulpeo"]) for r in rows]
            best = int(np.argmax(f))
            a.axvline(ep[best], color=INK2, ls=":", lw=0.9)
            right = ep[best] > (ep[0] + ep[-1]) / 2
            a.text(ep[best], 0.02, f" época elegida ({ep[best]}): F2 = {_d(f[best], 2)} ",
                   color=INK2, fontsize=7.5, va="bottom", ha="right" if right else "left",
                   transform=a.get_xaxis_transform())
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    a.set(xlabel="Época", ylabel="Pérdida (entropía cruzada)", title="CNN por cuadro (YOLO)")
    ep = [h["epoca"] for h in history]
    b.plot(ep, [h["perdida"] for h in history], color=SERIES[0], lw=1.6, label="Entrenamiento")
    b.plot(ep, [h["perdida_val"] for h in history], color=SERIES[1], lw=1.6, label="Validación")
    best = int(np.argmax([h["val"] for h in history]))
    b.axvline(ep[best], color=INK2, ls=":", lw=0.9)
    right = ep[best] > (ep[0] + ep[-1]) / 2
    b.text(ep[best], 0.02, f" época elegida ({ep[best]}): F2 = {_d(history[best]['val'], 2)} ",
           color=INK2, fontsize=7.5, va="bottom", ha="right" if right else "left",
           transform=b.get_xaxis_transform())
    b.set(xlabel="Época", ylabel="Pérdida ponderada", title="Modelo temporal")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    if note:
        fig.suptitle(note, fontsize=8, color=INK2, x=0.01, ha="left")
    _save(fig, path)


def learning_curve(points: list[dict], path: Path, note: str = "") -> None:
    """F2 en validación (media ± desviación entre semillas) según la fracción de datos."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.0, 3.3))
    x = [p["fraccion"] * 100 for p in points]
    m = np.array([p["f2_media"] for p in points])
    sd = np.array([p["f2_desv"] for p in points])
    ax.fill_between(x, m - sd, m + sd, color=SERIES[0], alpha=0.15, lw=0)
    ax.plot(x, m, "o-", color=SERIES[0], lw=1.6, ms=5, mec="white", mew=1)
    for xi, mi in zip(x, m, strict=True):
        ax.text(xi, mi + 0.03, f"{_d(mi, 2)}", ha="center", fontsize=7.5, color=INK)
    ax.set(xlabel="Clips de entrenamiento usados [%]", ylabel="F2 por ventana (validación)",
           ylim=(0, 1), xlim=(0, 105), title="Curva de aprendizaje (media ± desviación)")
    if note:
        fig.suptitle(note, fontsize=8, color=INK2, x=0.01, ha="left")
    _save(fig, path)


def reliability(p_before: np.ndarray, p_after: np.ndarray, positive: np.ndarray, path: Path,
                bins: int = 10, note: str = "") -> None:
    """Diagrama de confiabilidad de la probabilidad de pulpeo, antes y después de la temperatura."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    edges = np.linspace(0, 1, bins + 1)
    for p, name, c in ((p_before, "Sin calibrar", SERIES[0]),
                       (p_after, "Con temperatura", SERIES[1])):
        idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
        xs, ys = [], []
        for b in range(bins):
            m = idx == b
            if m.sum() >= 5:
                xs.append(p[m].mean())
                ys.append(positive[m].mean())
        ax.plot(xs, ys, "o-", color=c, lw=1.6, ms=4, mec="white", mew=1, label=name)
    ax.plot([0, 1], [0, 1], color=INK2, ls="--", lw=0.9)
    ax.text(0.62, 0.66, "calibración perfecta", ha="center", color=INK2, fontsize=7.5,
            rotation=38)
    ax.set(xlabel="Probabilidad de pulpeo predicha", ylabel="Fracción real de pulpeo",
           xlim=(0, 1), ylim=(0, 1), title="Confiabilidad (validación)")
    ax.legend(loc="upper left")
    if note:
        fig.suptitle(note, fontsize=8, color=INK2, x=0.01, ha="left")
    _save(fig, path)
