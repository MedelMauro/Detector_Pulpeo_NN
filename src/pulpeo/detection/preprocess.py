"""Recorte de la ROI de la celda y redimensionado a la entrada de la CNN.

La misma función se usa al extraer el conjunto de datos (``pulpeo dataset extract``) y al
inferir en vivo: si el recorte difiriera entre ambos, el modelo vería en operación imágenes
distintas de las de entrenamiento (*training-serving skew*).

El recorte es el cuadrado más pequeño que contiene la ROI poligonal de la calibración,
centrado en ella; así se conserva la proporción de la espuma y del labio. Si el cuadrado se sale
de la imagen se desplaza hacia adentro y, solo si la imagen es más angosta que él, se rellena
con negro. Sin ROI se usa el cuadrado central de la imagen.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

INPUT_SIZE = 224  # entrada de YOLO nano de clasificación


def square_box(image_size: tuple[int, int],
               polygon: Sequence[Sequence[float]] | None) -> tuple[int, int, int]:
    """Cuadrado ``(x0, y0, lado)`` en píxeles que contiene la ROI, dentro de la imagen si cabe."""
    w, h = image_size
    if polygon is not None and len(polygon) >= 3:
        pts = np.asarray(polygon, dtype=np.float64)
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
        side = max(x_max - x_min, y_max - y_min)
    else:
        cx, cy, side = w / 2, h / 2, min(w, h)
    side = max(1, int(round(side)))
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    # Se desplaza hacia adentro; si no cabe (lado > ancho o alto), queda centrado y se rellena.
    x0 = min(max(x0, 0), w - side) if side <= w else (w - side) // 2
    y0 = min(max(y0, 0), h - side) if side <= h else (h - side) // 2
    return x0, y0, side


def crop_roi(image: np.ndarray, polygon: Sequence[Sequence[float]] | None,
             size: int = INPUT_SIZE) -> np.ndarray:
    """Recorte cuadrado de la ROI, redimensionado a ``size``×``size`` (BGR, ``uint8``)."""
    h, w = image.shape[:2]
    x0, y0, side = square_box((w, h), polygon)
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x0 + side, w), min(y0 + side, h)
    crop = image[ya:yb, xa:xb]
    if crop.shape[0] != side or crop.shape[1] != side:  # relleno si la ROI excede la imagen
        canvas = np.zeros((side, side, *image.shape[2:]), dtype=image.dtype)
        canvas[ya - y0:ya - y0 + crop.shape[0], xa - x0:xa - x0 + crop.shape[1]] = crop
        crop = canvas
    interp = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)
