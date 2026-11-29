# Estudio del entrenamiento — `pulpeo_v3` (validación)

Conjunto `data/dataset/v3` · arquitectura elegida: Convolución 1D · F2 por ventana con el umbral elegido por F2 · media ± desviación estándar entre semillas.

### Arquitecturas del modelo temporal

| Arquitectura | Semillas | F2 | PR-AUC | Eventos con alarma (de 66) | Falsas / turno | Épocas | Parámetros | Entrenamiento [s] |
|---|---|---|---|---|---|---|---|---|
| LSTM | 5 | 0,95 ± 0,00 | 0,98 ± 0,00 | 60,8 ± 2,2 | 136 ± 7 | 9,2 ± 0,4 | 347 266 | 20 ± 1 |
| GRU | 5 | 0,95 ± 0,00 | 0,99 ± 0,00 | 61,8 ± 0,8 | 147 ± 6 | 9,4 ± 0,5 | 261 122 | 20 ± 1 |
| Convolución 1D | 5 | 0,95 ± 0,00 | 0,99 ± 0,00 | 61,4 ± 1,1 | 128 ± 9 | 10,6 ± 1,9 | 260 866 | 31 ± 6 |

### Funciones de pérdida (Convolución 1D)

| Pérdida | Semillas | F2 | PR-AUC | Eventos con alarma | Falsas / turno |
|---|---|---|---|---|---|
| Entropía cruzada simple | 3 | 0,95 ± 0,00 | 0,98 ± 0,00 | 62,0 ± 1,0 | 139 ± 16 |
| Entropía cruzada ponderada (inversa de la frecuencia) | 3 | 0,95 ± 0,00 | 0,98 ± 0,00 | 61,7 ± 1,2 | 128 ± 5 |
| Class-balanced (Cui et al., 2019) | 3 | 0,95 ± 0,00 | 0,98 ± 0,00 | 61,3 ± 1,5 | 128 ± 24 |
| Focal, γ = 2 (Lin et al., 2017) | 3 | 0,95 ± 0,00 | 0,98 ± 0,00 | 61,3 ± 0,6 | 131 ± 14 |

### Curva de aprendizaje

Varía solo los clips con que se entrena el modelo temporal; la CNN es la misma (entrenada con todos los clips de entrenamiento).

| Clips de entrenamiento | F2 | PR-AUC |
|---|---|---|
| 25 % (7) | 0,95 ± 0,00 | 0,97 ± 0,01 |
| 50 % (14) | 0,95 ± 0,00 | 0,98 ± 0,00 |
| 100 % (29) | 0,95 ± 0,00 | 0,98 ± 0,00 |

Calibración (semilla 0): temperatura 0,82; ECE 0,0170 → 0,0107.
