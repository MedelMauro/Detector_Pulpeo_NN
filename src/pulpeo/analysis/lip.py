"""Labio de rebose: cruce de vectores y labio a la vista.

Cruce del labio. El labio es una polilínea fija dibujada en la calibración. Un vector de
movimiento (de ``p0`` a ``p1``) *cruza el labio* si su segmento, prolongado en su propia
dirección hasta ``approach_px``, corta algún tramo de la polilínea y avanza hacia afuera: su
componente sobre la normal del tramo, orientada en el sentido del flujo, es positiva, y
también su componente sobre la dirección del flujo. Solo esos vectores cuentan para la
velocidad de rebose: la espuma que se mueve dentro de la celda sin dirigirse a través del
labio no rebosa.

La prolongación es necesaria porque, con FPS alto, el desplazamiento entre dos cuadros (1–5
px) es menor que el radio de una burbuja: el centro de una burbuja segmentada dentro de la ROI
casi nunca queda a esa distancia del labio, y los píxeles justo sobre el labio arrastran el
sesgo del borde fijo de este en el flujo óptico.

Labio a la vista. Cuando la espuma no rebosa, el borde del labio (una estructura recta y
fija) queda a la vista. Para cada tramo de ``segment_px`` del labio se extrae una franja
rectificada de ±``band_px`` alrededor de la línea (``cv2.remap``) y se calcula el gradiente
perpendicular a la línea:

  * contraste: el máximo del perfil medio del gradiente (promedio a lo largo del tramo);
  * alineación: ese máximo dividido por el máximo del perfil medio de su valor absoluto.
    Un borde recto y paralelo a la línea se suma en forma coherente (alineación ≈ 1); los
    bordes curvos y cambiantes de las burbujas se cancelan (alineación baja);
  * posición: el borde debe estar sobre la línea dibujada (±``position_tol_px``). El
    labio es fijo; el borde inferior de la espuma que cuelga sobre él, aunque también sea
    casi paralelo, aparece desplazado y cambia de lugar;
  * referencia (opcional, recomendada): correlación del perfil medio del gradiente con el
    de una imagen en que el labio está a la vista (la imagen de la calibración), con ±2 px de
    holgura.

Un tramo está a la vista si supera el contraste y la alineación mínimos, su borde está en
la posición del labio y, si hay referencia, se le parece lo suficiente. La fracción de
tramos a la vista (ponderada por su largo) se compara con umbrales con histéresis y retardos
(``on_delay_s``, ``off_delay_s``); si el labio sigue a la vista ``sunk_after_s`` segundos, la
celda se declara hundida.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from pulpeo.core.config import LipConfig, Point


# -- geometría del cruce ---------------------------------------------------------------------
def _outward_normals(poly: np.ndarray, flow_u: tuple[float, float]) -> np.ndarray:
    """Normal unitaria de cada tramo, orientada hacia el sentido del flujo."""
    d = poly[1:] - poly[:-1]
    n = np.stack([-d[:, 1], d[:, 0]], axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    s = n @ np.asarray(flow_u)
    n[s < 0] *= -1
    return n


def crossing_mask(p0: np.ndarray, p1: np.ndarray, polyline: list[Point],
                  flow_u: tuple[float, float], extend_px: float = 0.0) -> np.ndarray:
    """Para N vectores ``p0 → p1`` (arreglos N×2), ¿cuáles cruzan el labio hacia afuera?

    Con ``extend_px`` > 0, cada vector se prolonga en su dirección hasta ese largo (si es más
    corto) antes de buscar la intersección.
    """
    p0 = np.asarray(p0, np.float64).reshape(-1, 2)
    p1 = np.asarray(p1, np.float64).reshape(-1, 2)
    if extend_px > 0 and len(p0):
        d0 = p1 - p0
        n0 = np.hypot(d0[:, 0], d0[:, 1])
        k = np.where(n0 > 1e-9, np.maximum(n0, extend_px) / np.maximum(n0, 1e-9), 0.0)
        p1 = p0 + d0 * k[:, None]
    out = np.zeros(len(p0), bool)
    if len(p0) == 0 or len(polyline) < 2:
        return out
    poly = np.asarray(polyline, np.float64)
    a, b = poly[:-1], poly[1:]  # M tramos
    normals = _outward_normals(poly, flow_u)
    d = p1 - p0  # N×2
    e = b - a  # M×2
    # Intersección de segmentos: p0 + t·d = a + s·e, con t, s ∈ [0, 1].
    den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]  # N×M
    ap = a[None, :, :] - p0[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (ap[..., 0] * e[None, :, 1] - ap[..., 1] * e[None, :, 0]) / den
        s = (ap[..., 0] * d[:, None, 1] - ap[..., 1] * d[:, None, 0]) / den
    hit = (np.abs(den) > 1e-12) & (t >= 0) & (t <= 1) & (s >= 0) & (s <= 1)
    outward = (d @ normals.T) > 0  # N×M: avanza hacia afuera respecto de ese tramo
    out = (hit & outward).any(axis=1)
    forward = d @ np.asarray(flow_u) > 0
    return out & forward


def beyond_mask(shape: tuple[int, int], origin: tuple[float, float], scale: float,
                polyline: list[Point], flow_u: tuple[float, float]) -> np.ndarray:
    """Máscara (en la escala de proceso: ``shape``, ``origin`` y ``scale``) de los píxeles
    más allá del labio (canaleta), es decir, aguas abajo de la polilínea."""
    h, w = shape
    poly = np.asarray(polyline, np.float64)
    normals = _outward_normals(poly, flow_u)
    vert_n = np.zeros_like(poly)
    vert_n[:-1] += normals
    vert_n[1:] += normals
    vert_n /= np.maximum(np.linalg.norm(vert_n, axis=1, keepdims=True), 1e-9)
    far = 4.0 * max(h, w) / max(scale, 1e-9)
    region = np.vstack([poly, (poly + vert_n * far)[::-1]])
    pts = np.round([((x - origin[0]) * scale, (y - origin[1]) * scale) for x, y in region])
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [pts.astype(np.int32)], 1)
    return m.astype(bool)


def distance_to_polyline(points: np.ndarray, polyline: list[Point]) -> np.ndarray:
    """Distancia de cada punto (N×2) a la polilínea."""
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    poly = np.asarray(polyline, np.float64)
    best = np.full(len(pts), np.inf)
    for a, b in zip(poly[:-1], poly[1:], strict=True):
        e = b - a
        L2 = max(float(e @ e), 1e-12)
        t = np.clip(((pts - a) @ e) / L2, 0, 1)
        q = a + t[:, None] * e
        best = np.minimum(best, np.hypot(*(pts - q).T))
    return best


# -- detección del labio a la vista ----------------------------------------------------------
@dataclass(frozen=True, slots=True)
class LipSegment:
    p0: tuple[float, float]
    p1: tuple[float, float]
    visible: bool
    contrast: float
    alignment: float
    offset: float  # posición del borde respecto de la línea [px]
    corr: float | None


@dataclass(slots=True)
class LipState:
    t_ref: float
    fraction: float  # fracción del labio a la vista (0 a 1)
    detected: bool  # labio a la vista (con histéresis)
    visible_s: float  # segundos seguidos a la vista
    sunk: bool  # celda hundida
    segments: list[LipSegment] = field(default_factory=list)


class _Strip:
    """Franja rectificada de un tramo del labio: filas = normal (−band…+band), columnas = tramo."""

    def __init__(self, p0: np.ndarray, p1: np.ndarray, band: float, flow_u) -> None:
        self.p0, self.p1 = p0, p1
        e = p1 - p0
        L = float(np.hypot(*e))
        self.length = L
        u = e / max(L, 1e-9)
        n = np.array([-u[1], u[0]])
        if n @ np.asarray(flow_u) < 0:  # filas crecen hacia afuera (sentido del flujo)
            n = -n
        cols = np.arange(max(int(round(L)), 2), dtype=np.float32)
        rows = np.arange(-int(round(band)), int(round(band)) + 1, dtype=np.float32)
        gx = p0[0] + cols[None, :] * u[0] + rows[:, None] * n[0]
        gy = p0[1] + cols[None, :] * u[1] + rows[:, None] * n[1]
        self.mapx, self.mapy = gx.astype(np.float32), gy.astype(np.float32)

    def sample(self, gray: np.ndarray) -> np.ndarray:
        return cv2.remap(gray, self.mapx, self.mapy, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def _profile_stats(strip: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Contraste, alineación y posición del borde paralelo a la línea; perfil del gradiente.

    La posición es la distancia (px, con signo; + = hacia afuera) del máximo del perfil
    coherente a la línea dibujada. El perfil medio del gradiente (con signo) es la "firma"
    del labio que se compara con la referencia: un borde metálico delgado da dos picos de
    signo opuesto muy juntos, que el borde de la espuma colgante no reproduce.
    """
    s = cv2.GaussianBlur(strip, (0, 0), sigmaX=2.0, sigmaY=0.7)  # suaviza a lo largo del tramo
    g = np.diff(s, axis=0)  # gradiente perpendicular a la línea
    coherent = np.abs(g.mean(axis=1))  # se cancela si el borde no es paralelo y recto
    total = np.abs(g).mean(axis=1)
    k = int(coherent.argmax())
    contrast = float(coherent[k])
    alignment = contrast / max(float(total.max()), 1e-6)
    offset = k + 0.5 - (strip.shape[0] - 1) / 2
    return contrast, alignment, offset, g.mean(axis=1)


def _shifted_corr(a: np.ndarray, b: np.ndarray, max_shift: int = 2) -> float:
    best = -1.0
    for k in range(-max_shift, max_shift + 1):
        x = a[max(k, 0): len(a) + min(k, 0)]
        y = b[max(-k, 0): len(b) + min(-k, 0)]
        if len(x) < 4 or x.std() < 1e-6 or y.std() < 1e-6:
            continue
        best = max(best, float(np.corrcoef(x, y)[0, 1]))
    return best


class LipStateMachine:
    """Labio a la vista con histéresis y retardos, y celda hundida tras ``sunk_after_s``.

    Se usa por zona (``LipDetector``) y para la celda completa, con la fracción a la vista de
    todos los labios juntos (``analysis/zones.py``)."""

    def __init__(self, params: LipConfig) -> None:
        self.params = params
        self._detected = False
        self._since: float | None = None
        self._pending: float | None = None  # desde cuándo se cumple la condición de cambio

    def update(self, frac: float, t_ref: float) -> tuple[bool, float, bool]:
        """(a la vista, segundos a la vista, celda hundida) para la fracción ``frac``."""
        p = self.params
        # el estado cambia solo si la condición de cambio se mantiene on_delay_s (entrar) u
        # off_delay_s (salir) segundos seguidos
        change = frac < p.release_threshold if self._detected else frac >= p.visible_threshold
        if change:
            if self._pending is None:
                self._pending = t_ref
            delay = p.off_delay_s if self._detected else p.on_delay_s
            if t_ref - self._pending >= delay:
                self._detected = not self._detected
                self._pending = None
                if self._detected:
                    self._since = t_ref - delay  # a la vista desde que empezó la condición
        else:
            self._pending = None
        if self._detected:
            if self._since is None:
                self._since = t_ref
        else:
            self._since = None
        visible_s = 0.0 if self._since is None else max(t_ref - self._since, 0.0)
        return self._detected, visible_s, visible_s >= p.sunk_after_s

    def reset(self) -> None:
        self._detected = False
        self._since = None
        self._pending = None


class LipDetector:
    """Fracción del labio a la vista en cada cuadro, con histéresis y temporizador."""

    def __init__(self, polyline: list[Point], params: LipConfig,
                 flow_u: tuple[float, float], reference: np.ndarray | None = None) -> None:
        if len(polyline) < 2:
            raise ValueError("El labio debe tener al menos 2 vértices")
        self.params = params
        self.polyline = polyline
        self._strips: list[_Strip] = []
        poly = np.asarray(polyline, np.float64)
        for a, b in zip(poly[:-1], poly[1:], strict=True):
            L = float(np.hypot(*(b - a)))
            n = max(int(round(L / params.segment_px)), 1)
            for k in range(n):
                self._strips.append(_Strip(a + (b - a) * k / n, a + (b - a) * (k + 1) / n,
                                           params.band_px, flow_u))
        self._ref: list[np.ndarray] | None = None
        if reference is not None:
            g = _gray(reference)
            self._ref = [_profile_stats(s.sample(g))[3] for s in self._strips]
        self._state = LipStateMachine(params)

    @property
    def has_reference(self) -> bool:
        return self._ref is not None

    def measure(self, image: np.ndarray) -> list[LipSegment]:
        g = _gray(image)
        p = self.params
        out = []
        for i, s in enumerate(self._strips):
            contrast, align, offset, prof = _profile_stats(s.sample(g))
            corr = _shifted_corr(prof, self._ref[i]) if self._ref is not None else None
            visible = (contrast >= p.min_contrast and align >= p.min_alignment
                       and abs(offset) <= p.position_tol_px
                       and (corr is None or corr >= p.ref_min_corr))
            out.append(LipSegment(tuple(s.p0), tuple(s.p1), bool(visible), contrast, align,
                                  offset, corr))
        return out

    def update(self, image: np.ndarray, t_ref: float) -> LipState:
        segs = self.measure(image)
        frac = visible_fraction(segs)
        detected, visible_s, sunk = self._state.update(frac, t_ref)
        return LipState(t_ref, frac, detected, visible_s, sunk, segs)

    def reset(self) -> None:
        self._state.reset()


def segment_length(s: LipSegment) -> float:
    return float(np.hypot(s.p1[0] - s.p0[0], s.p1[1] - s.p0[1]))


def visible_fraction(segs: list[LipSegment]) -> float:
    """Fracción a la vista, ponderada por el largo de cada tramo."""
    total = sum(segment_length(s) for s in segs)
    return sum(segment_length(s) for s in segs if s.visible) / max(total, 1e-9)


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
