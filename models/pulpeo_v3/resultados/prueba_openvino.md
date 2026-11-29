# Evaluación — modelo `pulpeo_v3`, partición prueba

- Clips: 10 · horas evaluadas: 1.42 · motor: openvino · turno de 12 h · tolerancia 30 s

| Detector | Umbral | F2 pulpeo | F1 pulpeo | PR-AUC | ROC-AUC | Eventos con alarma | Latencia mediana | Falsas alarmas / turno | ECE (antes → después) |
|---|---|---|---|---|---|---|---|---|---|
| Línea base: CNN + media en la ventana | 0.70 | 0.82 | 0.82 | 0.92 | 0.99 | 67/82 | 0.2 s | 8.47 | — |
| CNN + modelo temporal | 0.70 | 0.95 | 0.90 | 0.97 | 1.00 | 82/82 | 0.2 s | 42.35 | 0.006 → 0.012 |

**Por clase (modelo temporal):**

| Clase | Precisión | Exhaustividad | F1 | Soporte (ventanas) |
|---|---|---|---|---|
| pulpeo | 0.81 | 0.99 | 0.89 | 2563 |
| rebose_normal | 1.00 | 0.97 | 0.99 | 22256 |

**Matriz de confusión (filas: real; columnas: predicho):**

| | pulpeo | rebose_normal |
|---|---|---|
| pulpeo | 2529 | 34 |
| rebose_normal | 592 | 21664 |
