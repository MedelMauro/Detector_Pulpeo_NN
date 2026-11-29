"""Operaciones geométricas de la calibración.

Convención de la imagen: x hacia la derecha, y hacia abajo. El ángulo del flujo se mide en
grados desde +x en sentido horario (0° = derecha, 90° = abajo).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np

Point = tuple[float, float]


def roi_mask(size: tuple[int, int], polygon: Sequence[Point]) -> np.ndarray:
    """Máscara ``uint8`` (alto × ancho) con 255 dentro del polígono; todo 255 si no hay ROI."""
    w, h = size
    if not polygon:
        return np.full((h, w), 255, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.round(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def flow_unit_vector(angle_deg: float) -> tuple[float, float]:
    """Vector unitario (dx, dy) de la dirección del flujo en coordenadas de imagen."""
    a = math.radians(angle_deg)
    return math.cos(a), math.sin(a)


def project_on_flow(dx: np.ndarray | float, dy: np.ndarray | float, angle_deg: float):
    """Componente de un desplazamiento (px) a lo largo de la dirección del flujo."""
    ux, uy = flow_unit_vector(angle_deg)
    return dx * ux + dy * uy


def scale_points(points: Sequence[Point], from_size: tuple[int, int],
                 to_size: tuple[int, int]) -> list[Point]:
    """Reescala puntos si la cámara cambió de resolución (mismo encuadre)."""
    sx = to_size[0] / from_size[0]
    sy = to_size[1] / from_size[1]
    return [(x * sx, y * sy) for x, y in points]
