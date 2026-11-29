"""Detección de pulpeo con aprendizaje profundo.

Cadena: cuadro → recorte de la ROI a 224×224 → CNN preentrenada
(YOLO nano de clasificación, ajuste fino) → vector de rasgos → modelo temporal sobre los
últimos segundos muestreados a 2–5 FPS → probabilidades calibradas por temperatura →
alarma con histéresis.

Este paquete contiene las piezas comunes al entrenamiento y a la inferencia, para que el
modelo vea en operación exactamente lo mismo que vio al entrenar:

- :mod:`.classes`: clases del estado de la celda y de la calidad de imagen.
- :mod:`.preprocess`: recorte de la ROI y redimensionado.
- :mod:`.temporal`: muestreo por tiempo (FPS variable) y ventana de rasgos.
- :mod:`.calibration`: escalado por temperatura (Guo et al., 2017).
- :mod:`.alarm`: alarma con histéresis y retardos en segundos.
"""
