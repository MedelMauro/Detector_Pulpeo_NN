# Comparación de modelos — `pulpeo_v3`

Conjunto `data/dataset/v3` · β = 2 · m₀ = 0,5 · α = 0,05 · alarma con retardos de 0,8 s y 10 s · niveles: A = Rasgos clásicos (ventana); B = Rasgos de YOLO (un cuadro); C = Rasgos de YOLO (ventana); D = YOLO, media en la ventana (línea base); E = YOLO + modelo temporal.

### Validación (selección del modelo)

Partición: **validación** · 10 clips · *bootstrap* por clips con 2000 réplicas · umbral de cada modelo elegido por F2 en validación.

| Nivel | Modelo | Umbral | Precisión | Exhaustividad | F2 [IC 95 %] | F1 | PR-AUC [IC 95 %] | ROC-AUC | Eventos con alarma | Falsas / turno |
|---|---|---|---|---|---|---|---|---|---|---|
| A | Clásicos + regresión logística | 0,15 | 0,81 | 0,94 | 0,91 [0,61; 0,96] | 0,87 | 0,96 [0,62; 0,99] | 0,99 | 56/66 | 123 |
| A | Clásicos + SVM RBF | 0,20 | 0,83 | 0,95 | 0,92 [0,69; 0,96] | 0,88 | 0,95 [0,68; 0,98] | 0,99 | 54/66 | 74 |
| B | YOLO cuadro + regresión logística | 0,25 | 0,89 | 0,95 | 0,94 [0,69; 0,97] | 0,92 | 0,98 [0,69; 0,99] | 0,99 | 52/66 | 74 |
| B | YOLO cuadro + SVM RBF | 0,50 | 0,87 | 0,96 | 0,94 [0,72; 0,97] | 0,91 | 0,93 [0,65; 0,95] | 0,99 | 54/66 | 74 |
| C | YOLO ventana + regresión logística | 0,15 | 0,85 | 0,97 | 0,94 [0,75; 0,97] | 0,90 | 0,98 [0,74; 0,99] | 1,00 | 57/66 | 82 |
| C | YOLO ventana + SVM RBF | 0,35 | 0,86 | 0,96 | 0,94 [0,75; 0,97] | 0,91 | 0,93 [0,76; 0,96] | 0,99 | 54/66 | 65 |
| D | YOLO, media en la ventana | 0,30 | 0,79 | 0,96 | 0,92 [0,69; 0,96] | 0,87 | 0,96 [0,75; 0,99] | 0,99 | 53/66 | 65 |
| E | YOLO + LSTM | 0,60 | 0,89 | 0,97 | 0,95 [0,77; 0,98] | 0,93 | 0,98 [0,80; 1,00] | 1,00 | 57/66 | 90 |
| E | YOLO + GRU | 0,65 | 0,89 | 0,97 | 0,95 [0,77; 0,98] | 0,93 | 0,98 [0,79; 1,00] | 1,00 | 57/66 | 90 |
| E | **YOLO + conv. 1D** | 0,70 | 0,88 | 0,97 | **0,95** [0,76; 0,98] | 0,93 | 0,98 [0,77; 1,00] | 1,00 | 60/66 | 82 |

Prevalencia de pulpeo (PR-AUC de un clasificador al azar): 0,1132.

### Prueba (una sola vez)

Partición: **prueba** · 10 clips · *bootstrap* por clips con 2000 réplicas · umbral de cada modelo elegido por F2 en validación.

| Nivel | Modelo | Umbral | Precisión | Exhaustividad | F2 [IC 95 %] | F1 | PR-AUC [IC 95 %] | ROC-AUC | Eventos con alarma | Falsas / turno |
|---|---|---|---|---|---|---|---|---|---|---|
| A | Clásicos + regresión logística | 0,15 | 0,71 | 0,93 | 0,88 [0,66; 0,91] | 0,80 | 0,90 [0,64; 0,95] | 0,98 | 70/82 | 42 |
| A | Clásicos + SVM RBF | 0,20 | 0,63 | 0,95 | 0,86 [0,65; 0,90] | 0,75 | 0,87 [0,61; 0,93] | 0,98 | 69/82 | 42 |
| B | YOLO cuadro + regresión logística | 0,25 | 0,85 | 0,95 | 0,93 [0,81; 0,95] | 0,90 | 0,96 [0,84; 0,98] | 1,00 | 77/82 | 17 |
| B | YOLO cuadro + SVM RBF | 0,50 | 0,81 | 0,97 | 0,93 [0,82; 0,95] | 0,88 | 0,88 [0,72; 0,91] | 0,99 | 74/82 | 17 |
| C | YOLO ventana + regresión logística | 0,15 | 0,78 | 0,97 | 0,93 [0,82; 0,94] | 0,86 | 0,96 [0,82; 0,98] | 0,99 | 74/82 | 25 |
| C | YOLO ventana + SVM RBF | 0,35 | 0,78 | 0,97 | 0,93 [0,81; 0,95] | 0,87 | 0,86 [0,78; 0,92] | 0,99 | 74/82 | 34 |
| D | YOLO, media en la ventana | 0,30 | 0,70 | 0,94 | 0,88 [0,70; 0,91] | 0,80 | 0,92 [0,68; 0,94] | 0,99 | 78/82 | 25 |
| E | YOLO + LSTM | 0,60 | 0,85 | 0,98 | 0,95 [0,87; 0,96] | 0,91 | 0,97 [0,87; 0,99] | 1,00 | 78/82 | 34 |
| E | YOLO + GRU | 0,65 | 0,85 | 0,98 | 0,95 [0,86; 0,96] | 0,91 | 0,98 [0,88; 0,99] | 1,00 | 78/82 | 34 |
| E | **YOLO + conv. 1D** | 0,70 | 0,83 | 0,98 | **0,95** [0,85; 0,96] | 0,90 | 0,97 [0,85; 0,99] | 1,00 | 82/82 | 42 |

Prevalencia de pulpeo (PR-AUC de un clasificador al azar): 0,1033.

### Pruebas de hipótesis (prueba; α = 0,05, valor de referencia m₀ = 0,5)

| Hipótesis nula (H₀) | Método | Estadístico | Valor p | Decisión |
|---|---|---|---|---|
| F2 por ventana del modelo elegido ≤ 0,5 | *Bootstrap* por clips (unilateral) | F2 = 0,95 [0,85; 0,96] | < 0,001 | Se rechaza H₀ |
| Exhaustividad por evento del modelo elegido ≤ 0,5 | Binomial exacta (unilateral) | 82 de 82 eventos | < 0,001 | Se rechaza H₀ |
| F2 de «YOLO + conv. 1D» ≤ F2 de «Clásicos + regresión logística» | *Bootstrap* pareado, Holm | ΔF2 = +0,07 [0,04; 0,19] | 0,004 | Se rechaza H₀ |
| F2 de «YOLO + conv. 1D» ≤ F2 de «Clásicos + SVM RBF» | *Bootstrap* pareado, Holm | ΔF2 = +0,09 [0,05; 0,20] | 0,004 | Se rechaza H₀ |
| F2 de «YOLO + conv. 1D» ≤ F2 de «YOLO cuadro + regresión logística» | *Bootstrap* pareado, Holm | ΔF2 = +0,02 [0,01; 0,05] | 0,012 | Se rechaza H₀ |
| F2 de «YOLO + conv. 1D» ≤ F2 de «YOLO cuadro + SVM RBF» | *Bootstrap* pareado, Holm | ΔF2 = +0,02 [0,01; 0,03] | 0,012 | Se rechaza H₀ |
| F2 de «YOLO + conv. 1D» ≤ F2 de «YOLO ventana + regresión logística» | *Bootstrap* pareado, Holm | ΔF2 = +0,02 [0,01; 0,04] | 0,004 | Se rechaza H₀ |
| F2 de «YOLO + conv. 1D» ≤ F2 de «YOLO ventana + SVM RBF» | *Bootstrap* pareado, Holm | ΔF2 = +0,02 [0,01; 0,05] | 0,012 | Se rechaza H₀ |
| F2 de «YOLO + conv. 1D» ≤ F2 de «YOLO, media en la ventana» | *Bootstrap* pareado, Holm | ΔF2 = +0,06 [0,05; 0,16] | 0,004 | Se rechaza H₀ |
| F2 de «YOLO + conv. 1D» ≤ F2 de «YOLO + LSTM» | *Bootstrap* pareado, Holm | ΔF2 = -0,00 [-0,02; 0,00] | 1,000 | No se rechaza H₀ |
| F2 de «YOLO + conv. 1D» ≤ F2 de «YOLO + GRU» | *Bootstrap* pareado, Holm | ΔF2 = -0,00 [-0,01; 0,00] | 1,000 | No se rechaza H₀ |

Potencia de la prueba binomial con 82 eventos: se rechaza H₀ con 49 o más detectados; si la exhaustividad real fuera 0,8, la probabilidad de demostrarlo es 100 %.

### Sensibilidad a β (modelo elegido, validación)

| β | β² (peso de la exhaustividad en la fórmula) | Umbral que maximiza Fβ | Precisión | Exhaustividad | Fβ |
|---|---|---|---|---|---|
| 0,5 | 0,25 | 0,95 | 0,94 | 0,94 | 0,94 |
| 1 | 1 | 0,95 | 0,94 | 0,94 | 0,94 |
| 2 | 4 | 0,70 | 0,88 | 0,97 | 0,95 |

