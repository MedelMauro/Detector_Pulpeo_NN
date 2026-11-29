"""Espuma sintética con velocidad conocida (sección de validación).

Se genera una textura de "burbujas" (círculos con sombra y brillo) y se desplaza con
precisión subpíxel según ``posición(t) = v · t`` en la dirección indicada, en instantes
arbitrarios (FPS variable). Opcionalmente se agregan ruido y compresión JPEG.

Limitación: la textura solo se traslada; no simula burbujas que revientan ni cambios de
forma, que en la espuma real degradan el flujo óptico. Por eso esta validación es una cota
optimista y se complementa con el clip real.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime

import cv2
import numpy as np

from pulpeo.core.frame import Frame


def froth_texture(width: int = 1024, height: int = 1024, seed: int = 0) -> np.ndarray:
    """Textura BGR de burbujas, periódica en ambos ejes (se puede desplazar sin bordes)."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width), 95, np.float32)
    n = int(width * height / 260)
    for _ in range(n):
        r = float(rng.uniform(4, 22))
        cx, cy = float(rng.uniform(0, width)), float(rng.uniform(0, height))
        shade = float(rng.uniform(120, 190))
        for ox in (-width, 0, width):  # repetir en los bordes: textura periódica
            for oy in (-height, 0, height):
                x, y = cx + ox, cy + oy
                if -r <= x <= width + r and -r <= y <= height + r:
                    c = (int(x * 16), int(y * 16))
                    cv2.circle(img, c, int(r * 16), shade * 0.55, -1, cv2.LINE_AA, 4)
                    cv2.circle(img, c, int(r * 0.82 * 16), shade, -1, cv2.LINE_AA, 4)
                    hl = (int((x - r * 0.35) * 16), int((y - r * 0.35) * 16))
                    cv2.circle(img, hl, int(max(r * 0.18, 1.2) * 16), 245, -1, cv2.LINE_AA, 4)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    gray = np.clip(img, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
    bgr *= np.array([0.92, 1.0, 0.95], np.float32)  # tono gris verdoso
    return np.clip(bgr, 0, 255).astype(np.uint8)


def render(texture: np.ndarray, dx: float, dy: float, size: tuple[int, int]) -> np.ndarray:
    """Vista de ``size`` (ancho, alto) de la textura desplazada (dx, dy) px, con subpíxeles."""
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(texture, m, (texture.shape[1], texture.shape[0]),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    w, h = size
    return shifted[:h, :w].copy()


def frames(times: Iterable[float], *, speed_px_s: float, angle_deg: float,
           size: tuple[int, int] = (640, 360), noise: float = 0.0, jpeg_quality: int | None = None,
           camera_id: str = "sim", seed: int = 0) -> Iterator[Frame]:
    """Cuadros sintéticos en los instantes ``times`` [s] (``t_ref`` = cada instante)."""
    tex = froth_texture(max(1024, size[0] * 2), max(1024, size[1] * 2), seed=seed)
    ux, uy = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    rng = np.random.default_rng(seed + 1)
    for i, t in enumerate(times):
        img = render(tex, speed_px_s * t * ux, speed_px_s * t * uy, size)
        if noise > 0:
            img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
        jpeg = None
        if jpeg_quality is not None:
            jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])[1].tobytes()
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        yield Frame(camera_id, i, t, datetime.now(UTC), img, t_source_ms=t * 1000.0, jpeg=jpeg)


def timeline(duration_s: float, fps: float, jitter: float = 0.0, seed: int = 0) -> list[float]:
    """Instantes de captura a ``fps`` con *jitter* relativo (0,2 = ±20 % del período)."""
    rng = np.random.default_rng(seed)
    period = 1.0 / fps
    t, out = 0.0, []
    while t <= duration_s:
        out.append(t)
        t += period * (1 + rng.uniform(-jitter, jitter)) if jitter else period
    return out


def lip_frames(times: Iterable[float], *, speed_px_s: float, cover, size=(640, 360),
               lip_y: float = 250.0, angle_deg: float = 90.0, noise: float = 2.0,
               camera_id: str = "sim-labio", seed: int = 0) -> Iterator[Frame]:
    """Escena sintética con un labio de rebose horizontal en ``y = lip_y``.

    - Arriba, espuma que avanza a ``speed_px_s`` en la dirección ``angle_deg`` (90° = abajo).
    - En el labio: una línea recta brillante (el borde metálico) sobre una franja gris (la
      pared interior), visibles solo donde la espuma no rebosa. Abajo, la canaleta oscura.
    - ``cover(t)`` (o un número fijo) es la fracción del labio tapada por espuma que
      rebosa, desde la izquierda: ahí la espuma cruza el labio y cuelga unos píxeles bajo él
      con un borde irregular. Donde no rebosa, la espuma termina 14 px antes del labio.
    """
    w, h = size
    tex = froth_texture(max(1024, w * 2), max(1024, h * 2), seed=seed)
    rng = np.random.default_rng(seed + 1)
    xs = np.arange(w)
    drip = 7 + 4 * np.sin(xs / 23.0) + 3 * np.sin(xs / 7.3 + 1.0)  # borde irregular colgante
    yy = np.arange(h)[:, None]
    ly = int(round(lip_y))
    for i, t in enumerate(times):
        c = float(cover(t)) if callable(cover) else float(cover)
        img = np.full((h, w, 3), 38, np.uint8)  # canaleta
        img[ly - 12: ly - 1] = 112  # pared interior del labio
        img[ly - 1: ly + 2] = 215  # borde del labio
        a = math.radians(angle_deg)
        froth = render(tex, speed_px_s * t * math.cos(a), speed_px_s * t * math.sin(a), size)
        covered = xs < c * w
        edge = np.where(covered, lip_y + drip, lip_y - 14)  # límite inferior de la espuma
        m = yy < edge[None, :]
        img[m] = froth[m]
        if noise > 0:
            img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
        yield Frame(camera_id, i, t, datetime.now(UTC), img, t_source_ms=t * 1000.0)
