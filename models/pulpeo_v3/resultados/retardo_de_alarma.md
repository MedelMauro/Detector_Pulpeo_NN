# Retardo de activación — `pulpeo_v3` (validación)

Modelo temporal conv1d, umbral 0,70 (por F2), retardo de desactivación 10 s. Criterio: mayor F2 por evento.

| Retardo [s] | Pulpeos con alarma | Activaciones | Falsas | Precisión de activaciones | F2 por evento | Falsas / turno | Latencia mediana [s] |
|---|---|---|---|---|---|---|---|
| 0,0 | 66/66 | 49 | 37 | 0,24 | 0,62 | 303 | 0,0 |
| 0,2 | 64/66 | 33 | 20 | 0,39 | 0,75 | 164 | 0,1 |
| 0,4 | 63/66 | 29 | 16 | 0,45 | 0,78 | 131 | 0,0 |
| 0,6 | 61/66 | 25 | 15 | 0,40 | 0,73 | 123 | 0,0 |
| 0,8 **(elegido)** | 60/66 | 20 | 10 | 0,50 | 0,78 | 82 | 0,0 |
| 1,0 | 59/66 | 17 | 9 | 0,47 | 0,76 | 74 | 0,0 |
| 1,5 | 56/66 | 11 | 5 | 0,55 | 0,76 | 41 | 0,0 |
| 2,0 | 49/66 | 6 | 4 | 0,33 | 0,60 | 33 | 0,0 |
