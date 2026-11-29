"""Entrenamiento, evaluación y exportación de los modelos de pulpeo.

Solo se usa en el equipo de desarrollo: depende de PyTorch y Ultralytics (grupo ``train`` de
dependencias). La aplicación en operación usa :mod:`pulpeo.detection.model`
con OpenVINO.

Pasos (``pulpeo train`` y ``pulpeo model``):

1. :mod:`.cnn` — ajuste fino de YOLO nano de clasificación con ``cls/`` del conjunto.
2. :mod:`.features` — rasgos por cuadro de cada clip completo, con la CNN entrenada.
3. :mod:`.temporal` — modelo temporal sobre ventanas de rasgos, temperatura y umbrales.
4. :mod:`.evaluate` — métricas por ventana y por evento, figuras y resumen.
5. :mod:`.export` — exportación a OpenVINO, paridad y costo de inferencia.
"""
