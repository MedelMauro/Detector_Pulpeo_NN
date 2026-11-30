# Entrenamiento y evaluación del modelo

Resumen de cómo se entrenó, se eligió y se evaluó el modelo de detección de pulpeo (`models/pulpeo_v3`).

## Datos

Son 49 videos de 10 minutos (8,2 h), grabados en distintos períodos y con tres cámaras, con 456 pulpeos etiquetados. Cada pulpeo se etiquetó como un intervalo (inicio y fin) con la herramienta de etiquetado del panel.

Los videos se repartieron completos (60 % entrenamiento, 20 % validación, 20 % prueba), nunca cuadros sueltos. Dos cuadros vecinos son casi iguales, y repartirlos por separado inflaría los resultados. El reparto siguió cuatro criterios:

- cada partición contiene videos de todos los períodos y cámaras;
- los pulpeos cortos, medios y largos están en proporción en cada partición;
- se descarta un margen de 60 s entre videos consecutivos que quedaron en particiones distintas;
- los eventos que guarda el panel durante la operación se usan solo para entrenar.

| Partición | Videos | Pulpeos | Duración promedio |
|-----------|--------|---------|-------------------|
| Entrenamiento | 29 | 272 | 7,0 s |
| Validación | 10 | 90 | 8,0 s |
| Prueba | 10 | 94 | 5,8 s |

## Modelo

1. **Red por cuadro:** YOLO11 nano de clasificación, preentrenada y ajustada con recortes de la ROI de la celda (224×224 px).
2. **Modelo temporal:** convolución 1D sobre los rasgos de los últimos 4 segundos, que entrega la probabilidad de pulpeo.
3. **Alarma:** se activa si la probabilidad supera 0,70 durante 0,8 s, y se apaga tras 10 s bajo 0,40.

El modelo se entrena con PyTorch (Ultralytics) y en el panel se ejecuta con OpenVINO en la CPU.

## Evaluación y selección

- **Métrica principal: F2**, que pesa más no perder un pulpeo que dar una falsa alarma. También se informan la curva precisión–exhaustividad (PR), los pulpeos con alarma y las falsas alarmas por turno.
- **Validación:** se usó para todas las decisiones: arquitectura (LSTM, GRU o convolución 1D), umbral, calibración y retardo de la alarma.
- **Prueba:** se usó una sola vez, al final.
- **Pruebas de hipótesis** (α = 0,05):
  - si el F2 supera 0,5;
  - si la proporción de pulpeos detectados supera 0,5;
  - si el modelo supera a técnicas alternativas: visión clásica con regresión logística o SVM, y YOLO sin modelo temporal.

El procedimiento completo se ejecuta con:

```powershell
python scripts/exp_e6_protocolo.py --data data/dataset/v3 --model models/pulpeo_v3 --arch conv1d
python scripts/exp_e6_protocolo.py --data data/dataset/v3 --model models/pulpeo_v3 --arch conv1d --desde comparacion --final
```

## Resultados en la partición de prueba

| Indicador | Resultado |
|-----------|-----------|
| F2 [IC 95 %] | 0,95 [0,85; 0,96], mayor que 0,5 con significancia (p < 0,001) |
| Pulpeos con alarma | 82 de 82 |
| PR-AUC | 0,97 |
| Falsas alarmas por turno de 12 h | 42 |
| Comparación | Supera con significancia a las técnicas sin modelo temporal; empata con la LSTM y la GRU |

![Comparación de técnicas](figuras/comparacion_modelos.png)

![Curvas PR y ROC](figuras/pr_roc.png)

El modelo temporal aporta sobre todo en los pulpeos breves. En el período con menos actividad, la red sola detecta 2 de 16 pulpeos y el modelo completo, los 16:

![Video de prueba](figuras/prueba_clip.png)

## Limitaciones

- **Falsas alarmas:** siguen lejos de la meta (2 por turno). Una causa probable es que también se etiquetaron como pulpeo descargas muy breves, sin impacto en la operación. Se propone volver a etiquetar, junto con los operadores, solo los pulpeos relevantes.
- **Generalización:** la prueba cubre los mismos períodos de grabación. Falta evaluar con días y cámaras nuevos.
