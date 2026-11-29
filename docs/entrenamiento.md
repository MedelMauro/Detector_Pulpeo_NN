# Entrenamiento y selección del modelo de pulpeo

Este documento describe cómo se entrenó y se eligió el modelo de detección de pulpeo: los datos, cómo se repartieron, qué parámetros se ajustaron y con qué criterio, y cómo se evaluó el modelo final. Todos los valores salen de los scripts de `scripts/` y se pueden reproducir con los mismos comandos.

## 1. Datos

Los datos son videos de 10 minutos grabados en planta, a unos 5 FPS y 640×480 px. Se etiquetaron en la herramienta de etiquetado del panel, que guarda un archivo `<video>.etiquetas.csv` junto a cada video con los intervalos de cada clase: rebose normal, pulpeo, celda hundida, celda vacía o incierto. Un pulpeo es un intervalo con su inicio y su fin.

| | Valor |
|---|---|
| Videos | 49 (8,2 h), de dos noches y tres cámaras |
| Pulpeos etiquetados | 456; duración mediana 2,6 s, percentil 75 6,0 s, máximo 4 min 21 s |
| Proporción de pulpeo | alrededor de 11 % de los cuadros |

Los videos se ordenan en carpetas según su estado:

```
data/
├── *.avi                      sin etiquetar
├── etiquetados/               etiquetados, aún sin partición
├── particiones/
│   ├── entrenamiento/
│   ├── validacion/
│   └── prueba/
├── eventos/                   eventos que guarda el panel durante la operación
└── particiones.json           registro de la partición de cada video
```

## 2. Reparto en entrenamiento, validación y prueba

Dos cuadros vecinos de un video son casi iguales. Si se repartieran cuadros sueltos, el modelo se evaluaría con imágenes que prácticamente ya vio. Por eso la unidad que se reparte es el **video completo** (`pulpeo dataset distribute`).

El reparto busca que las tres particiones sean comparables:

1. **Por cámara y noche.** Cada video pertenece a un estrato (su cámara y su noche). Dentro de cada estrato se fija cuántos videos van a cada partición (60/20/20). Así ninguna noche ni cámara queda solo en entrenamiento. Esto importa porque la primera noche fue tranquila y tuvo pocos pulpeos.
2. **Pulpeos y duraciones equilibrados.** Entre 200 000 repartos al azar que cumplen esos cupos (semilla fija), se elige el que mejor iguala, en cada partición:
   - la proporción de pulpeos;
   - la de pulpeos cortos (< 1,6 s), medios y largos (≥ 5 s);
   - los segundos de pulpeo.

   Luego se mejora intercambiando videos del mismo estrato entre particiones.
3. **Margen entre vecinos.** Los videos de una cámara son consecutivos. Si dos vecinos quedan en particiones distintas, se descartan los 60 s junto al borde (`dataset split --margin 60`), porque esos minutos son casi iguales.
4. **Eventos del panel.** Son clips de 10 s que el propio modelo eligió durante la operación. Solo se usan para entrenar: en validación o prueba sesgarían la evaluación hacia los casos que el modelo ya detecta.

Resultado del reparto (`data/particiones.json`):

| Partición | Videos | Pulpeos | Cortos | Medios | Largos | Segundos de pulpeo |
|-----------|--------|---------|--------|--------|--------|--------------------|
| Entrenamiento | 29 | 272 | 87 | 98 | 87 | 1 907 |
| Validación | 10 | 90 | 28 | 30 | 32 | 717 |
| Prueba | 10 | 94 | 29 | 33 | 32 | 548 |

| Cámara y noche | Entrenamiento | Validación | Prueba |
|----------------|---------------|------------|--------|
| C1, noche del 23-nov | 14 videos / 58 pulpeos | 5 / 20 | 5 / 20 |
| cam1, noche del 25-nov | 11 / 162 | 4 / 56 | 4 / 56 |
| cam4, noche del 25-nov | 4 / 52 | 1 / 14 | 1 / 18 |

Los pulpeos que caen dentro del margen de 60 s no se evalúan. Quedan 66 evaluables en validación y 82 en prueba.

Las cámaras `cam1` y `cam4` no tienen configuración propia. Comparten el montaje óptico de `C1`, así que se recortan con su ROI (`dataset extract --roi-camara cam1=C1 --roi-camara cam4=C1`).

## 3. Modelo

```
video ──► recorte de la ROI (224×224) ──► YOLO11n-cls ──► 1280 rasgos por cuadro
                                                              │ (5 cuadros por segundo)
                                                              ▼
            alarma con histéresis ◄── calibración ◄── modelo temporal (ventana de 4 s)
```

- **Red por cuadro:** YOLO11 nano de clasificación, preentrenada en ImageNet y ajustada con los recortes de la ROI de la celda. Como el pulpeo es minoritario, se sobremuestrea en el entrenamiento.
- **Modelo temporal:** recibe los rasgos de los últimos 4 s (20 pasos) y entrega la probabilidad de pulpeo. Se probaron LSTM, GRU y convolución 1D.
- **Calibración:** escalado por temperatura, ajustado en validación.
- **Alarma:** se activa si la probabilidad supera el umbral durante un retardo, y se apaga 10 s después de bajar del umbral de desactivación.

## 4. Métricas y criterio de selección

- **F2 de la clase pulpeo** como métrica principal. Pesa más la exhaustividad que la precisión, porque no detectar un pulpeo es más grave que una falsa alarma.
- **Curva precisión–exhaustividad (PR)** y su área. Con clases desbalanceadas, la curva ROC se ve optimista.
- **Métricas por evento:** pulpeos con alarma, falsas alarmas por turno de 12 h y latencia, medidas recorriendo cada video completo con la alarma, como en operación.
- **Pruebas de hipótesis** con α = 0,05:
  - F2 > 0,5, con *bootstrap* por videos completos;
  - proporción de pulpeos con alarma > 0,5, con la binomial exacta;
  - superioridad frente a cada alternativa, con *bootstrap* pareado y corrección de Holm.

**Regla:** la partición de **validación** se usa para todas las decisiones. La de **prueba** se usa **una sola vez**, al final, con todo ya fijado.

## 5. Procedimiento

Todo el procedimiento corre con un script:

```powershell
python scripts/exp_e6_protocolo.py --data data/dataset/v3 --model models/pulpeo_v3 --arch conv1d
```

| Paso | Qué se ajusta | Criterio (en validación) |
|------|---------------|--------------------------|
| 1. `cnn` | Ajuste fino de YOLO (30 épocas como máximo, con parada temprana) | Época con mayor F2 de pulpeo por cuadro |
| 2. `temporal` | Modelo temporal, temperatura y umbral de activación | Época y umbral con mayor F2 por ventana; temperatura que minimiza la pérdida logarítmica |
| 3. `entrenamiento` | Arquitectura (LSTM, GRU, convolución 1D) con 5 semillas, y función de pérdida (simple, ponderada, *class-balanced* y *focal*) con 3 semillas; curva de aprendizaje | Mayor F2 medio. Si hay empate dentro de la variación entre semillas, más pulpeos con alarma y menos falsas alarmas |
| 4. `retardos` | Retardo de activación de la alarma (0 a 2 s) | Mayor F2 por evento; a igual valor, el retardo mayor |
| 5. `comparacion` | Comparación con otras técnicas sobre las mismas ventanas, cada una con su umbral elegido por F2 | Pruebas de hipótesis (en validación, solo como revisión) |

Las técnicas comparadas forman una escalera, en la que cada nivel agrega una pieza:

| Nivel | Técnica |
|-------|---------|
| A | Rasgos clásicos (color, textura, movimiento) + regresión logística o SVM |
| B | Rasgos de YOLO de un cuadro + regresión logística o SVM |
| C | Rasgos de YOLO resumidos en la ventana + regresión logística o SVM |
| D | Probabilidad de YOLO promediada en la ventana (línea base) |
| E | YOLO + LSTM, GRU o convolución 1D |

Con las decisiones tomadas, se corre la prueba una sola vez:

```powershell
python scripts/exp_e6_protocolo.py --data data/dataset/v3 --model models/pulpeo_v3 --arch conv1d --desde comparacion --final
```

Esa corrida calcula la comparación y las pruebas de hipótesis en la partición de prueba. Además exporta el modelo a OpenVINO, verifica que entregue lo mismo que PyTorch y evalúa la prueba con ese motor.

## 6. Resultados

### 6.1 Decisiones tomadas en validación

**Red por cuadro.** Se eligió la época 8, con F2 de pulpeo por cuadro = 0,94.

**Arquitectura temporal (5 semillas):**

| Arquitectura | F2 | PR-AUC | Pulpeos con alarma (de 66) | Falsas alarmas por turno |
|---|---|---|---|---|
| LSTM | 0,95 ± 0,00 | 0,98 | 60,8 ± 2,2 | 136 ± 7 |
| GRU | 0,95 ± 0,00 | 0,99 | 61,8 ± 0,8 | 147 ± 6 |
| Convolución 1D | 0,95 ± 0,00 | 0,99 | 61,4 ± 1,1 | 128 ± 9 |

Las tres empatan en F2, y también en pulpeos con alarma dentro de la variación entre semillas. Se eligió la **convolución 1D** por tener menos falsas alarmas. Las cuatro funciones de pérdida dieron el mismo F2 (0,95), y se mantuvo la entropía cruzada ponderada.

**Umbral y calibración.** El umbral de activación es 0,70, elegido por F2. El de desactivación es 0,40 y la temperatura, 0,82.

**Retardo de la alarma:**

| Retardo [s] | Pulpeos con alarma | Activaciones falsas | F2 por evento | Falsas por turno |
|---|---|---|---|---|
| 0,0 | 66/66 | 37 | 0,62 | 303 |
| 0,4 | 63/66 | 16 | 0,78 | 131 |
| **0,8** | 60/66 | 10 | 0,78 | 82 |
| 1,5 | 56/66 | 5 | 0,76 | 41 |

Con 0,4 s y 0,8 s, el F2 por evento es el mismo, así que se eligió 0,8 s, que reduce las falsas alarmas a cerca de la mitad.

![Fβ según el umbral](figuras/fbeta_umbral.png)

![Curvas de entrenamiento](figuras/curvas_entrenamiento.png)

La curva de aprendizaje del modelo temporal es plana (F2 = 0,95 con 25 %, 50 % y 100 % de los videos de entrenamiento). El límite está en la variedad de los datos, no en la cantidad de horas.

![Curva de aprendizaje](figuras/curva_aprendizaje.png)

### 6.2 Prueba (una sola vez)

| Nivel | Técnica | F2 [IC 95 %] | PR-AUC | Pulpeos con alarma | Falsas alarmas por turno |
|---|---|---|---|---|---|
| A | Clásicos + regresión logística | 0,88 [0,66; 0,91] | 0,90 | 70/82 | 42 |
| A | Clásicos + SVM | 0,86 [0,65; 0,90] | 0,87 | 69/82 | 42 |
| B | YOLO, un cuadro + regresión logística | 0,93 [0,81; 0,95] | 0,96 | 77/82 | 17 |
| B | YOLO, un cuadro + SVM | 0,93 [0,82; 0,95] | 0,88 | 74/82 | 17 |
| C | YOLO, ventana + regresión logística | 0,93 [0,82; 0,94] | 0,96 | 74/82 | 25 |
| C | YOLO, ventana + SVM | 0,93 [0,81; 0,95] | 0,86 | 74/82 | 34 |
| D | YOLO, media en la ventana | 0,88 [0,70; 0,91] | 0,92 | 78/82 | 25 |
| E | YOLO + LSTM | 0,95 [0,87; 0,96] | 0,97 | 78/82 | 34 |
| E | YOLO + GRU | 0,95 [0,86; 0,96] | 0,98 | 78/82 | 34 |
| E | **YOLO + convolución 1D (elegido)** | **0,95 [0,85; 0,96]** | 0,97 | **82/82** | 42 |

![Comparación de modelos](figuras/comparacion_modelos.png)

![Curvas PR y ROC](figuras/pr_roc.png)

**Pruebas de hipótesis (α = 0,05):**

- F2 > 0,5: se rechaza H₀ (p < 0,001).
- Exhaustividad por evento > 0,5: 82 de 82, se rechaza H₀ (p < 0,001).
- El modelo elegido supera con significancia a las siete técnicas sin modelo temporal (Holm, p ≤ 0,012). No se distingue de la LSTM ni de la GRU.

Con OpenVINO en la CPU, el modelo da los mismos resultados: diferencias menores que 10⁻⁵ y 82 de 82 pulpeos. La latencia mediana de la alarma es de 0,2 s y el tiempo de inferencia, de alrededor de 1 ms por cuadro.

En la noche tranquila (`C1`), la red sola alarma en 2 de 16 pulpeos de prueba, y el modelo temporal, en los 16. Es donde más se nota la ventana de 4 s:

![Video de prueba de la noche tranquila](figuras/prueba_clip.png)

### 6.3 Limitaciones

- **Falsas alarmas:** son 42 por turno de 12 h (5 activaciones en 1,4 h de prueba), lejos de la referencia de 2. Hace falta definir con especialistas qué cuenta como un evento de pulpeo para el operador.
- **Calibración:** la probabilidad está sobreconfiada en el rango medio, así que en el panel se presenta como un puntaje.
- **Prueba no del todo independiente:**
  - la prueba cubre otros minutos de las mismas dos noches;
  - el reparto final se decidió después de un primer reparto que igualaba solo el total de pulpeos, cuyo resultado de prueba ya se conocía.

  El modelo final se entrenó desde cero y se ajustó solo con su validación. Aun así, la confirmación definitiva requiere días y una cámara que el modelo no haya visto.

