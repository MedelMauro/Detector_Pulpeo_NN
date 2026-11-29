"""Protocolo completo de entrenamiento y evaluación.

Encadena, con el conjunto ya extraído y particionado:

1. ``cnn``: ajuste fino de YOLO, con la época elegida por F2 de pulpeo en validación;
2. ``temporal``: modelo temporal, temperatura y umbral por F2 (deja el modelo listo);
3. ``entrenamiento``: arquitecturas y pérdidas con varias semillas, curva de aprendizaje,
   curvas de pérdida y calibración (``exp_e6_entrenamiento.py``);
4. ``retardos``: retardo de activación de la alarma por F2 por evento, que se escribe en el
   modelo (``exp_e6_retardos.py --aplicar``);
5. ``comparacion``: escalera de modelos y pruebas de hipótesis en validación
   (``exp_e6_comparacion.py``);
6. con ``--final`` (una sola vez, con el modelo definitivo): la comparación en prueba,
   la exportación a OpenVINO y la evaluación operativa en prueba con el motor de producción.

Uso (con el conjunto definitivo):
  python scripts/exp_e6_protocolo.py --data data/dataset/v2 --model models/pulpeo_v2 --docs
  python scripts/exp_e6_protocolo.py --data data/dataset/v2 --model models/pulpeo_v2 --docs \\
      --desde comparacion --final

``--desde`` retoma desde un paso (por ejemplo, después de cambiar ``--arch`` según la tabla
de arquitecturas). Cada paso escribe sus resultados en la carpeta del modelo.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from pulpeo.cli.main import main as pulpeo

STEPS = ("cnn", "temporal", "entrenamiento", "retardos", "comparacion")


def script(name: str, *args: str) -> None:
    cmd = [sys.executable, str(Path(__file__).with_name(name)), *args]
    print("\n>>> " + " ".join(cmd), flush=True)
    if subprocess.call(cmd):
        raise SystemExit(f"falló {name}")


def run(args: list[str]) -> None:
    print("\n>>> pulpeo " + " ".join(args), flush=True)
    if pulpeo(args):
        raise SystemExit("falló: pulpeo " + " ".join(args))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # consola de Windows
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--desde", choices=STEPS, default="cnn")
    ap.add_argument("--final", action="store_true", help="usar la partición de PRUEBA (una vez)")
    ap.add_argument("--arch", choices=["lstm", "gru", "conv1d"], default="lstm")
    ap.add_argument("--window", default="4", help="ventana [s] (4)")
    ap.add_argument("--steps", default="20", help="pasos de la ventana (20)")
    ap.add_argument("--guard", default="0", help="s descartados en cada transición (0)")
    ap.add_argument("--on-delay", default="0.4", help="retardo de activación [s] (0,4)")
    ap.add_argument("--off-delay", default="10", help="retardo de desactivación [s] (10)")
    ap.add_argument("--seeds", default="5")
    ap.add_argument("--workers", default="2",
                    help="procesos de carga de imágenes de la CNN (2; con más, Windows puede "
                         "quedarse sin memoria virtual)")
    ap.add_argument("--docs", action="store_true", help="copiar las figuras a docs/figuras")
    ap.add_argument("--etiqueta", default="")
    a = ap.parse_args()
    d, m = a.data, a.model
    start = STEPS.index(a.desde)
    extra = (["--docs"] if a.docs else []) + (["--etiqueta", a.etiqueta] if a.etiqueta else [])
    if start <= 0:
        run(["train", "cnn", "--data", d, "--model", m, "--workers", a.workers])
    if start <= 1:
        run(["train", "temporal", "--data", d, "--model", m, "--arch", a.arch,
             "--window", a.window, "--steps", a.steps, "--guard", a.guard,
             "--on-delay", a.on_delay, "--off-delay", a.off_delay])
    if start <= 2:
        script("exp_e6_entrenamiento.py", "--model", m, "--data", d, "--seeds", a.seeds, *extra)
    if start <= 3:
        script("exp_e6_retardos.py", "--model", m, "--data", d, "--aplicar")
    if start <= 4 and not a.final:  # con --final, la comparación incluye validación
        script("exp_e6_comparacion.py", "--model", m, "--data", d, *extra)
    if a.final:
        script("exp_e6_comparacion.py", "--model", m, "--data", d, "--final", *extra)
        run(["model", "export", "--model", m, "--data", d])
        run(["model", "evaluate", "--model", m, "--data", d, "--split", "prueba",
             "--backend", "openvino"])
    print(f"\nListo. Resultados en {Path(m) / 'experimentos'} y {Path(m) / 'eval'}.")


if __name__ == "__main__":
    main()
