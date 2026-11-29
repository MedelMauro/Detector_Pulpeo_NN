"""Ajuste del retardo de activación de la alarma en validación.

El umbral se elige por F2 por ventana. El retardo de activación cambia el compromiso
entre pulpeos con alarma y falsas alarmas por turno, que la métrica por ventana no ve. Se
recorre una grilla de retardos con el modelo temporal elegido (misma semilla y datos que
``train temporal``, entrenamiento determinista) y se elige el retardo que maximiza F2 por
evento: exhaustividad de los pulpeos con alarma y precisión de las activaciones, con β = 2.
Solo usa la partición de validación; la prueba no se mira.

Uso::

    python scripts/exp_e6_retardos.py --model models/pulpeo_v2 --data data/dataset/v2
    python scripts/exp_e6_retardos.py ... --aplicar   # escribe el retardo elegido en modelo.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from pulpeo.training.experiments import (
    choose_thresholds,
    clip_stats,
    es_decimal,
    load_experiment,
    summarize,
    temporal_detector,
)

DELAYS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default=None, help="por defecto, la del modelo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--off-delay", type=float, default=None)
    ap.add_argument("--aplicar", action="store_true",
                    help="escribe el retardo elegido en modelo.yaml (alarm.on_delay_s)")
    a = ap.parse_args()
    model = Path(a.model)
    ex = load_experiment(model, Path(a.data), with_classic=False)
    arch = a.arch or ex.info.arch
    off = a.off_delay if a.off_delay is not None else ex.info.alarm.off_delay_s
    det, _ = temporal_detector(ex, arch, a.seed)
    choose_thresholds(ex, [det])
    rows = []
    for d in DELAYS:
        m = summarize(clip_stats(ex, det, "validacion", d, off))
        rows.append({"on_delay_s": d, "umbral": det.threshold, **{k: m[k] for k in (
            "eventos", "eventos_detectados", "exhaustividad_eventos", "activaciones", "falsas",
            "precision_eventos", "f2_eventos", "falsas_por_turno", "latencia_mediana_s")}})
    # A igual F2 por evento (3 decimales), el retardo mayor: más robusto ante picos aislados.
    best = max(rows, key=lambda r: (round(r["f2_eventos"], 3), r["on_delay_s"]))
    out = model / "experimentos" / "retardos"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"filas": rows, "elegido": best["on_delay_s"],
                                                  "off_delay_s": off, "arch": arch},
                                                 indent=2, ensure_ascii=False), "utf-8")
    lines = [f"# Retardo de activación — `{model.name}` (validación)", "",
             f"Modelo temporal {arch}, umbral {det.threshold:.2f} (por F2), retardo de "
             f"desactivación {off:g} s. Criterio: mayor F2 por evento.", "",
             "| Retardo [s] | Pulpeos con alarma | Activaciones | Falsas | Precisión de "
             "activaciones | F2 por evento | Falsas / turno | Latencia mediana [s] |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        mark = " **(elegido)**" if r is best else ""
        lat = "—" if r["latencia_mediana_s"] is None else f"{r['latencia_mediana_s']:.1f}"
        lines.append(f"| {r['on_delay_s']:.1f}{mark} | {r['eventos_detectados']}/{r['eventos']}"
                     f" | {r['activaciones']} | {r['falsas']} | {r['precision_eventos']:.2f} | "
                     f"{r['f2_eventos']:.2f} | {r['falsas_por_turno']:.0f} | {lat} |")
    text = es_decimal("\n".join(lines) + "\n")
    (out / "resumen.md").write_text(text, encoding="utf-8")
    print(text)
    if a.aplicar:
        card = model / "modelo.yaml"
        info = yaml.safe_load(card.read_text(encoding="utf-8"))
        info["alarm"]["on_delay_s"] = float(best["on_delay_s"])
        card.write_text(yaml.safe_dump(info, allow_unicode=True, sort_keys=False), "utf-8")
        print(f"modelo.yaml: on_delay_s = {best['on_delay_s']:g}")


if __name__ == "__main__":
    main()
