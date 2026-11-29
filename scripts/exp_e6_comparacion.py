"""E6: comparación de modelos y pruebas de hipótesis.

Compara, sobre las mismas ventanas y con el umbral elegido por F2 en validación, la escalera
de modelos (A: rasgos clásicos + regresión logística/SVM; B y C: rasgos de YOLO + regresión
logística/SVM; D: YOLO promediado en la ventana; E: YOLO + LSTM/GRU/convolución 1D). Elige el
modelo con mayor F2 en validación y prueba:

- H₀: F2 por ventana del elegido ≤ m₀ (*bootstrap* por clips);
- H₀: exhaustividad por evento del elegido ≤ m₀ (binomial exacta);
- H₀: el elegido no supera a cada alternativa (*bootstrap* pareado, Holm).

Sin ``--final`` todo se calcula en validación (desarrollo; las pruebas quedan sesgadas a
favor de los modelos, porque el umbral se eligió ahí). Con ``--final`` se agrega la partición
de prueba, que se usa una sola vez con el conjunto definitivo.

Uso:
  python scripts/exp_e6_comparacion.py --model models/pulpeo_v2 --data data/dataset/v2
  python scripts/exp_e6_comparacion.py --model models/pulpeo_v2 --data data/dataset/v2 --final

Salida: <modelo>/experimentos/comparacion/ (resumen.md, metrics.json, figuras/). Con
``--docs`` copia además las figuras a docs/figuras/.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from pulpeo.training import plots
from pulpeo.training.experiments import (
    LEVELS,
    baseline_detector,
    beta_markdown,
    choose_thresholds,
    classical_detectors,
    comparison_markdown,
    es_decimal,
    evaluate_split,
    hypothesis_markdown,
    load_experiment,
    save_json,
    temporal_detector,
)
from pulpeo.training.stats import binomial_power

DOC_FIGS = {"pr_roc.png": "fig10_pr_roc.png", "fbeta_umbral.png": "fig10_fbeta_umbral.png",
            "comparacion.png": "fig10_comparacion_modelos.png"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # consola de Windows
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="modelo con la CNN entrenada (cnn.pt)")
    ap.add_argument("--data", required=True, help="conjunto particionado")
    ap.add_argument("--out", default=None)
    ap.add_argument("--final", action="store_true",
                    help="evaluar también la partición de PRUEBA (una sola vez)")
    ap.add_argument("--boot", type=int, default=2000, help="réplicas bootstrap (2000)")
    ap.add_argument("--m0", type=float, default=0.5, help="valor de referencia de H₀ (0,5)")
    ap.add_argument("--alpha", type=float, default=0.05, help="nivel de significancia (0,05)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--on-delay", type=float, default=None,
                    help="retardo de activación de la alarma [s] (por defecto, el del modelo)")
    ap.add_argument("--off-delay", type=float, default=None)
    ap.add_argument("--no-classic", action="store_true", help="omitir los rasgos clásicos")
    ap.add_argument("--elegido", choices=["modelo", "f2"], default="modelo",
                    help="modelo elegido: el de la arquitectura del modelo entrenado, elegida "
                         "en el estudio con varias semillas (modelo), o el de mayor F2 en "
                         "validación con una semilla (f2)")
    ap.add_argument("--docs", action="store_true", help="copiar las figuras a docs/figuras")
    ap.add_argument("--etiqueta", default="",
                    help="texto en las figuras (p. ej., «PRELIMINAR — conjunto v1»)")
    a = ap.parse_args()
    model = Path(a.model)
    out = Path(a.out) if a.out else model / "experimentos" / "comparacion"
    figs = out / "figuras"
    figs.mkdir(parents=True, exist_ok=True)

    ex = load_experiment(model, Path(a.data), with_classic=not a.no_classic)
    on = a.on_delay if a.on_delay is not None else ex.info.alarm.on_delay_s
    off = a.off_delay if a.off_delay is not None else ex.info.alarm.off_delay_s
    print("Entrenando los modelos de la comparación (solo con entrenamiento y validación)")
    dets = classical_detectors(ex, a.seed)
    dets.append(baseline_detector(ex))
    for arch in ("lstm", "gru", "conv1d"):
        dets.append(temporal_detector(ex, arch, a.seed)[0])
    choose_thresholds(ex, dets)

    print("Validación: métricas e intervalos")
    val = evaluate_split(ex, dets, "validacion", on, off, a.boot, a.m0, a.alpha, seed=a.seed)
    if a.elegido == "modelo":
        chosen = {"lstm": "YOLO + LSTM", "gru": "YOLO + GRU",
                  "conv1d": "YOLO + conv. 1D"}[ex.info.arch]
        print(f"Elegido: {chosen} (arquitectura del modelo, estudio con varias semillas)")
    else:
        chosen = max(val["modelos"], key=lambda m: m["f2"])["modelo"]
        print(f"Elegido en validación (mayor F2): {chosen}")
    val = evaluate_split(ex, dets, "validacion", on, off, a.boot, a.m0, a.alpha, chosen,
                         a.seed)
    test = evaluate_split(ex, dets, "prueba", on, off, a.boot, a.m0, a.alpha, chosen, a.seed) \
        if a.final else None
    final = test or val

    det = next(d for d in dets if d.name == chosen)
    n_ev = next(m["eventos"] for m in final["modelos"] if m["modelo"] == chosen)
    lines = [f"# Comparación de modelos — `{model.name}`", "",
             f"Conjunto `{a.data}` · β = 2 · m₀ = {a.m0:g} · α = {a.alpha:g} · alarma con "
             f"retardos de {on:g} s y {off:g} s · niveles: " +
             "; ".join(f"{k} = {v}" for k, v in LEVELS.items()) + ".", "",
             comparison_markdown(val, "Validación (selección del modelo)")]
    if test:
        lines.append(comparison_markdown(test, "Prueba (una sola vez)"))
    else:
        lines.append("> Sin `--final`: las pruebas de hipótesis se calculan en **validación**, "
                     "donde se eligieron los umbrales y el modelo. Sirven para revisar el "
                     "procedimiento; la conclusión de la tesis sale de la partición de prueba.\n")
    lines.append(hypothesis_markdown(final))
    k, power = binomial_power(n_ev, 0.8, a.m0, a.alpha)
    lines += [f"Potencia de la prueba binomial con {n_ev} eventos: se rechaza H₀ con {k} o "
              f"más detectados; si la exhaustividad real fuera 0,8, la probabilidad de "
              f"demostrarlo es {power * 100:.0f} %.", "",
              beta_markdown(ex, det)]
    (out / "resumen.md").write_text(es_decimal("\n".join(lines) + "\n"), encoding="utf-8")
    save_json(out / "metrics.json", {"validacion": val, "prueba": test, "elegido": chosen})

    # Figuras: PR y ROC del elegido, del mejor sin modelo temporal y del mejor clásico.
    split = "prueba" if test else "validacion"
    mask = (ex.split == split) & (ex.y >= 0)
    pos = ex.y[mask] == ex.k
    best = {}
    for m in val["modelos"]:
        fam = "E" if m["nivel"] == "E" else ("A" if m["nivel"] == "A" else "BCD")
        if m["modelo"] == chosen or (fam in best and best[fam]["f2"] >= m["f2"]):
            continue
        best[fam] = m
    names = [chosen] + [best[f]["modelo"] for f in ("BCD", "A") if f in best]
    names = list(dict.fromkeys(names))[:3]
    by = {d.name: d for d in dets}
    split_name = "validación" if split == "validacion" else split
    note = f"{a.etiqueta} · {split_name}".strip(" ·")
    plots.pr_roc([(n, by[n].p[mask], pos) for n in names], figs / "pr_roc.png", note)
    va = (ex.split == "validacion") & (ex.y >= 0)
    plots.fbeta_vs_threshold(det.p[va], ex.y[va] == ex.k, det.threshold,
                             figs / "fbeta_umbral.png", f"{a.etiqueta} · {chosen}".strip(" ·"))
    plots.comparison_forest(final, figs / "comparacion.png", m0=a.m0, note=a.etiqueta)
    if a.docs:
        for src, dst in DOC_FIGS.items():
            shutil.copy2(figs / src, Path("docs/figuras") / dst)
    print((out / "resumen.md").read_text(encoding="utf-8"))
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main()
