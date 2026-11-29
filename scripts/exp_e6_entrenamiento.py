"""E6: evidencia de que el entrenamiento fue satisfactorio.

Todo en la partición de validación (la prueba no se toca):

1. Arquitecturas temporales (LSTM, GRU y convolución 1D) con varias semillas: F2 por
   ventana (media ± desviación), PR-AUC, épocas y parámetros.
2. Funciones de pérdida para el desbalance (entropía cruzada simple, ponderada,
   *class-balanced* y *focal*) con la arquitectura elegida.
3. Curva de aprendizaje: F2 al entrenar con 25 %, 50 % y 100 % de los clips de
   entrenamiento. Si sigue subiendo, faltan datos.
4. Curvas de pérdida por época de la CNN (``results.csv`` de Ultralytics) y del modelo
   temporal, con la época elegida.
5. Calibración: diagrama de confiabilidad antes y después de la temperatura.

Uso:  python scripts/exp_e6_entrenamiento.py --model models/pulpeo_v2 --data data/dataset/v2
Salida: <modelo>/experimentos/entrenamiento/ (resumen.md, metrics.json, figuras/). Con
``--docs`` copia además las figuras a docs/figuras/.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

from pulpeo.detection.calibration import expected_calibration_error, softmax
from pulpeo.training import plots
from pulpeo.training.experiments import (
    choose_thresholds,
    clip_stats,
    es_decimal,
    load_experiment,
    save_json,
    summarize,
    temporal_detector,
    threshold_free,
)

DOC_FIGS = {"curvas.png": "fig10_curvas_entrenamiento.png",
            "aprendizaje.png": "fig10_curva_aprendizaje.png",
            "confiabilidad.png": "fig10_confiabilidad.png"}
ARCH_NAME = {"lstm": "LSTM", "gru": "GRU", "conv1d": "Convolución 1D"}
LOSS_NAME = {"ce": "Entropía cruzada simple", "ponderada": "Entropía cruzada ponderada "
             "(inversa de la frecuencia)", "cb": "Class-balanced (Cui et al., 2019)",
             "focal": "Focal, γ = 2 (Lin et al., 2017)"}


def run(ex, arch, seed, loss, on, off, train_clips=None):
    det, rep = temporal_detector(ex, arch, seed, loss, train_clips=train_clips)
    choose_thresholds(ex, [det])
    cs = clip_stats(ex, det, "validacion", on, off)
    m = {**summarize(cs), **threshold_free(cs, roc=False)}
    return det, rep, {"f2": m["f2"], "pr_auc": m["pr_auc"], "eventos": m["eventos_detectados"],
                      "eventos_total": m["eventos"], "falsas_turno": m["falsas_por_turno"],
                      "epocas": rep["epocas"], "mejor_epoca": rep["mejor_epoca"],
                      "parametros": det.params, "segundos": det.fit_s}


def agg(rows: list[dict]) -> dict:
    def ms(k):
        v = np.array([r[k] for r in rows if r[k] is not None], float)
        return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0) if len(v) else \
            (float("nan"), 0.0)
    return {k: ms(k) for k in ("f2", "pr_auc", "eventos", "falsas_turno", "epocas",
                               "segundos")} | {"parametros": rows[0]["parametros"],
                                               "eventos_total": rows[0]["eventos_total"]}


def pm(t, d=2) -> str:
    return f"{t[0]:.{d}f} ± {t[1]:.{d}f}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # consola de Windows
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--arch", default=None, help="arquitectura elegida (por defecto, la del "
                                                 "modelo)")
    ap.add_argument("--seeds", type=int, default=5, help="semillas por arquitectura (5)")
    ap.add_argument("--loss-seeds", type=int, default=3, help="semillas por pérdida (3)")
    ap.add_argument("--docs", action="store_true", help="copiar las figuras a docs/figuras")
    ap.add_argument("--etiqueta", default="", help="texto en las figuras")
    a = ap.parse_args()
    model = Path(a.model)
    out = Path(a.out) if a.out else model / "experimentos" / "entrenamiento"
    figs = out / "figuras"
    figs.mkdir(parents=True, exist_ok=True)
    ex = load_experiment(model, Path(a.data), with_classic=False)
    arch = a.arch or ex.info.arch
    on, off = ex.info.alarm.on_delay_s, ex.info.alarm.off_delay_s
    res: dict = {"arquitecturas": {}, "perdidas": {}, "aprendizaje": []}

    print("1) Arquitecturas temporales × semillas")
    for ar in ("lstm", "gru", "conv1d"):
        rows = [run(ex, ar, s, "ponderada", on, off)[2] for s in range(a.seeds)]
        res["arquitecturas"][ar] = {"semillas": rows, **agg(rows)}
    print("2) Funciones de pérdida × semillas")
    for lo in ("ce", "ponderada", "cb", "focal"):
        rows = [run(ex, arch, s, lo, on, off)[2] for s in range(a.loss_seeds)]
        res["perdidas"][lo] = {"semillas": rows, **agg(rows)}
    print("3) Curva de aprendizaje")
    train_ids = [i for i, c in enumerate(ex.clips) if np.any(c.split == "entrenamiento")]
    with_pulp = [i for i in train_ids if np.any((ex.clips[i].split == "entrenamiento")
                                                & (ex.clips[i].y == ex.k))]
    for frac in (0.25, 0.5, 1.0):
        rows = []
        for s in range(a.loss_seeds):
            rng = np.random.default_rng(100 + s)
            n = max(1, round(frac * len(train_ids)))
            ids = list(rng.permutation(train_ids)[:n])
            if not set(ids) & set(with_pulp):  # al menos un clip con pulpeo
                ids[-1] = int(rng.choice(with_pulp))
            rows.append(run(ex, arch, s, "ponderada", on, off, sorted(ids))[2])
        g = agg(rows)
        res["aprendizaje"].append({"fraccion": frac, "clips": n, "f2_media": g["f2"][0],
                                   "f2_desv": g["f2"][1], "pr_auc": g["pr_auc"]})
    print("4) y 5) Curvas y calibración del modelo elegido (semilla 0)")
    det, rep, _ = run(ex, arch, 0, "ponderada", on, off)
    plots.training_curves(model / "cnn" / "results.csv", rep["historial"],
                          figs / "curvas.png", a.etiqueta)
    plots.learning_curve(res["aprendizaje"], figs / "aprendizaje.png", a.etiqueta)
    va = (ex.split == "validacion") & (ex.y >= 0)
    lg = det.notes["logits"][va]
    y = ex.y[va]
    p0, p1 = softmax(lg)[:, ex.k], softmax(lg, det.notes["temperatura"])[:, ex.k]
    plots.reliability(p0, p1, y == ex.k, figs / "confiabilidad.png", note=a.etiqueta)
    res["calibracion"] = {"temperatura": det.notes["temperatura"],
                          "ece_antes": expected_calibration_error(softmax(lg), y),
                          "ece_despues": expected_calibration_error(
                              softmax(lg, det.notes["temperatura"]), y)}

    lines = [f"# Estudio del entrenamiento — `{model.name}` (validación)", "",
             f"Conjunto `{a.data}` · arquitectura elegida: {ARCH_NAME[arch]} · F2 por ventana "
             "con el umbral elegido por F2 · media ± desviación estándar entre semillas.", "",
             "### Arquitecturas del modelo temporal", "",
             f"| Arquitectura | Semillas | F2 | PR-AUC | Eventos con alarma (de "
             f"{res['arquitecturas']['lstm']['eventos_total']}) | Falsas / turno | Épocas | "
             "Parámetros | Entrenamiento [s] |", "|---|---|---|---|---|---|---|---|---|"]
    for ar, r in res["arquitecturas"].items():
        lines.append(f"| {ARCH_NAME[ar]} | {a.seeds} | {pm(r['f2'])} | {pm(r['pr_auc'])} | "
                     f"{pm(r['eventos'], 1)} | {pm(r['falsas_turno'], 0)} | "
                     f"{pm(r['epocas'], 1)} | {r['parametros']:,} | ".replace(",", " ")
                     + f"{pm(r['segundos'], 0)} |")
    lines += ["", f"### Funciones de pérdida ({ARCH_NAME[arch]})", "",
              "| Pérdida | Semillas | F2 | PR-AUC | Eventos con alarma | Falsas / turno |",
              "|---|---|---|---|---|---|"]
    for lo, r in res["perdidas"].items():
        lines.append(f"| {LOSS_NAME[lo]} | {a.loss_seeds} | {pm(r['f2'])} | {pm(r['pr_auc'])} "
                     f"| {pm(r['eventos'], 1)} | {pm(r['falsas_turno'], 0)} |")
    lines += ["", "### Curva de aprendizaje", "",
              "Varía solo los clips con que se entrena el modelo temporal; la CNN es la misma "
              "(entrenada con todos los clips de entrenamiento).", "",
              "| Clips de entrenamiento | F2 | PR-AUC |", "|---|---|---|"]
    for r in res["aprendizaje"]:
        lines.append(f"| {r['fraccion']:.0%} ({r['clips']}) | {r['f2_media']:.2f} ± "
                     f"{r['f2_desv']:.2f} | {pm(r['pr_auc'])} |")
    c = res["calibracion"]
    lines += ["", f"Calibración (semilla 0): temperatura {c['temperatura']:.2f}; ECE "
              f"{c['ece_antes']:.4f} → {c['ece_despues']:.4f}."]
    (out / "resumen.md").write_text(es_decimal("\n".join(lines) + "\n"), encoding="utf-8")
    save_json(out / "metrics.json", res)
    if a.docs:
        for src, dst in DOC_FIGS.items():
            shutil.copy2(figs / src, Path("docs/figuras") / dst)
    print((out / "resumen.md").read_text(encoding="utf-8"))
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main()
