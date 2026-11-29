"""E6: potencia de la prueba binomial por evento.

¿Cuántos pulpeos hacen falta en la partición de prueba para demostrar, con α = 0,05, que la
exhaustividad por evento supera m₀ = 0,5? Para cada número de eventos informa cuántos deben
detectarse para rechazar H₀ y la probabilidad de lograrlo (potencia) si la exhaustividad real
fuera 0,7 o 0,8.

Uso:  python scripts/exp_e6_potencia.py
"""

import sys

from pulpeo.training.stats import binomial_power


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # consola de Windows
    print("| Pulpeos en prueba | Detecciones mínimas para rechazar H₀ | Potencia si la "
          "exhaustividad real es 0,7 | Potencia si es 0,8 |")
    print("|---|---|---|---|")
    for n in (10, 15, 20, 30, 40):
        k, p7 = binomial_power(n, 0.7)
        _, p8 = binomial_power(n, 0.8)
        print(f"| {n} | {k} ({k / n:.0%}) | {p7:.0%} | {p8:.0%} |".replace("%", " %"))


if __name__ == "__main__":
    main()
