"""Texto superpuesto en los visores (`pulpeo view`, `pulpeo multiview`)."""

from __future__ import annotations

import cv2
import numpy as np

YELLOW = (0, 255, 255)
RED = (0, 0, 255)


def draw_lines(img: np.ndarray, lines: list[str], color=YELLOW, scale: float = 0.6) -> None:
    """Escribe ``lines`` arriba a la izquierda, con contorno para leerse sobre la espuma."""
    step = int(26 * scale / 0.6)
    for k, text in enumerate(lines):
        y = int(10 + step * (k + 1))
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def grid(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    """Compone imágenes del mismo tamaño en una grilla de ``cols`` columnas."""
    h, w = tiles[0].shape[:2]
    rows = -(-len(tiles) // cols)
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = t
    return canvas
