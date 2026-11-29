"""Velocidad de rebose por flujo óptico.

Para cada par de cuadros consecutivos analizados:
  1. se recorta el rectángulo que contiene la ROI y se reduce a ``proc_width`` px de ancho;
  2. se calcula el flujo óptico denso. Método principal (``PhaseFarnebackFlow``): la
     correlación de fase de la ROI da el desplazamiento global, que se usa como punto de
     partida de Farnebäck. Así se miden desplazamientos grandes entre cuadros (FPS bajo), que
     Farnebäck solo (``FarnebackFlow``, línea base) no alcanza;
  3. el desplazamiento de cada píxel de la ROI se proyecta sobre la dirección del flujo y se
     resume con la mediana (robusta a burbujas que revientan o zonas sin textura).

La velocidad se calcula por ventana de tiempo: con los pares de los últimos
``window_s`` segundos,

    v [px/s] = Σ d_∥ / (t_último − t_primero),   v [mm/s] = v [px/s] · mm/px

de modo que los errores de los Δt intermedios se cancelan y el cálculo vale con FPS variable.

Labio de rebose: si la cámara tiene labio (``lip_polyline``) y la referencia de
velocidad es ``"labio"``, por par solo cuentan los vectores que cruzan el labio hacia
afuera en la dirección del flujo (si ninguno cruza, el desplazamiento del par es 0). Además,
mientras el labio está a la vista (no hay rebose), el desplazamiento del par se toma como 0.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from pulpeo.analysis.lip import (
    LipDetector,
    LipState,
    beyond_mask,
    crossing_mask,
    distance_to_polyline,
)
from pulpeo.calibration.geometry import flow_unit_vector, roi_mask
from pulpeo.core.config import CalibrationConfig, LipConfig
from pulpeo.core.frame import Frame

FARNEBACK = dict(pyr_scale=0.5, levels=5, winsize=21, iterations=3, poly_n=7,
                 poly_sigma=1.5, flags=0)


@dataclass(frozen=True, slots=True)
class PairDisplacement:
    """Desplazamiento entre dos cuadros, en píxeles de la imagen original."""

    t0: float
    t1: float
    d_par: float  # mediana de la componente en la dirección del flujo
    d_perp: float  # mediana de la componente perpendicular (diagnóstico)
    coherence: float  # fracción de píxeles que se mueven en la dirección del flujo (±30°)
    response: float | None = None  # nitidez de la correlación de fase (si se usó)


@dataclass(frozen=True, slots=True)
class VelocityResult:
    t_ref: float  # tiempo del último cuadro de la ventana
    px_per_s: float
    mm_per_s: float | None  # None si la cámara no tiene escala
    window_s: float  # tiempo efectivamente cubierto por la ventana
    n_pairs: int
    coherence: float  # coherencia media de los pares de la ventana


class FarnebackFlow:
    """Línea base: flujo óptico denso de Farnebäck (OpenCV), sin inicialización."""

    name = "farneback"

    def __init__(self, **params) -> None:
        self.params = {**FARNEBACK, **params}
        self.last_response: float | None = None

    def flow(self, prev: np.ndarray, curr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return cv2.calcOpticalFlowFarneback(prev, curr, None, **self.params)


class PhaseFarnebackFlow(FarnebackFlow):
    """Farnebäck inicializado con el desplazamiento global de la correlación de fase.

    La correlación de fase se calcula solo con la ROI (fuera de ella, la imagen se anula
    tras restar la media) y con ventana de Hanning, para que las paredes quietas no atraigan
    el máximo hacia desplazamiento cero. ``last_response`` (0 a 1) indica la nitidez del
    máximo: baja con desplazamientos cercanos a la mitad de la imagen o con poca textura.
    """

    name = "fase+farneback"

    def flow(self, prev: np.ndarray, curr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        win = cv2.createHanningWindow((prev.shape[1], prev.shape[0]), cv2.CV_32F)
        m = mask.astype(np.float32)
        a, b = prev.astype(np.float32), curr.astype(np.float32)
        a = (a - a[mask].mean()) * m
        b = (b - b[mask].mean()) * m
        (sx, sy), resp = cv2.phaseCorrelate(a, b, win)
        self.last_response = float(resp)
        init = np.empty(prev.shape + (2,), np.float32)
        init[..., 0], init[..., 1] = sx, sy
        params = {**self.params, "flags": self.params["flags"] | cv2.OPTFLOW_USE_INITIAL_FLOW}
        return cv2.calcOpticalFlowFarneback(prev, curr, init, **params)


def crop_box(size: tuple[int, int], polygon: list, lip: list | None = None
             ) -> tuple[int, int, int, int]:
    """Rectángulo de trabajo: el del polígono, ampliado para incluir el labio y un margen más
    allá de él (los vectores que cruzan el labio terminan fuera de la ROI)."""
    w, h = size
    pts = list(polygon)
    if not pts:
        return 0, 0, w, h
    if lip:
        m = max(40.0, 0.06 * max(w, h))
        pts += [(x + dx, y + dy) for x, y in lip for dx in (-m, m) for dy in (-m, m)]
    xs = [q[0] for q in pts]
    ys = [q[1] for q in pts]
    return (max(int(min(xs)), 0), max(int(min(ys)), 0),
            min(int(np.ceil(max(xs))), w), min(int(np.ceil(max(ys))), h))


class _RoiPreprocessor:
    """Recorta la zona de velocidad, reduce la imagen y prepara la máscara (escala de proceso)."""

    def __init__(self, size: tuple[int, int], calib: CalibrationConfig, proc_width: int,
                 lip: list | None = None) -> None:
        polygon = calib.velocity_zone
        x0, y0, x1, y1 = crop_box(size, polygon, lip)
        self.box = (x0, y0, x1, y1)
        self.scale = min(1.0, proc_width / max(x1 - x0, 1))
        shifted = [(x - x0, y - y0) for x, y in polygon]
        full = roi_mask((x1 - x0, y1 - y0), shifted)
        pw, ph = round((x1 - x0) * self.scale), round((y1 - y0) * self.scale)
        self.size = (max(pw, 8), max(ph, 8))
        self.mask = cv2.resize(full, self.size, interpolation=cv2.INTER_NEAREST) > 0

    def __call__(self, image: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = self.box
        crop = image[y0:y1, x0:x1]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        return cv2.resize(gray, self.size, interpolation=cv2.INTER_AREA)


class WindowedVelocity:
    """Ventana de tiempo de desplazamientos por par → velocidad. Base común."""

    def __init__(self, calib: CalibrationConfig, window_s: float,
                 positive_only: bool = False, *, lip: LipConfig | None = None,
                 lip_reference: np.ndarray | None = None, crossing: bool = True) -> None:
        if calib.flow_angle_deg is None:
            raise ValueError("La cámara no tiene definida la dirección del flujo")
        self.calib = calib
        self.window_s = window_s
        # Solo valores positivos: la ventana suma igual los desplazamientos netos (hacia
        # adelante y hacia atrás), y solo el resultado publicado se acota a ≥ 0.
        self.positive_only = positive_only
        self._ux, self._uy = flow_unit_vector(calib.flow_angle_deg)
        self._pairs: deque[PairDisplacement] = deque()
        # Labio de rebose
        self.lip_polyline = list(calib.lip_polyline)
        self.use_crossing = bool(self.lip_polyline) and crossing
        self.approach_px = (lip or LipConfig()).approach_px
        self.min_crossing_fraction = (lip or LipConfig()).min_crossing_fraction
        self.last_crossing_fraction: float | None = None
        self.lip_detector = (LipDetector(self.lip_polyline, lip or LipConfig(),
                                         (self._ux, self._uy), lip_reference)
                             if self.lip_polyline else None)
        self.lip_state: LipState | None = None
        # Vectores del último par, para juntar varias zonas en una sola mediana:
        # componente a lo largo del flujo de cada vector usado [px originales] y, con labio,
        # cuántos vectores había antes del labio (para la fracción mínima que cruza).
        self.last_values: np.ndarray | None = None
        self.last_upstream_n: int | None = None

    def _observe_lip(self, frame: Frame) -> None:
        if self.lip_detector is not None:
            self.lip_state = self.lip_detector.update(frame.image, frame.t_ref)

    def _crossing_pair(self, t0: float, t1: float, p0: np.ndarray, d: np.ndarray,
                       response: float | None = None, upstream: np.ndarray | None = None
                       ) -> tuple[PairDisplacement, np.ndarray]:
        """Par a partir de los vectores (orígenes ``p0`` y desplazamientos ``d``, px originales)
        que cruzan el labio hacia afuera. Si ninguno cruza, o lo hace menos de
        ``min_crossing_fraction`` de los vectores cercanos antes del labio (``upstream``;
        ruido de un movimiento lateral), el desplazamiento del par es 0."""
        cross = crossing_mask(p0, p0 + d, self.lip_polyline, (self._ux, self._uy),
                              self.approach_px)
        if upstream is not None:
            cross &= upstream
            n = int(upstream.sum())
        else:
            n = len(cross)
        frac = float(cross.sum() / n) if n else 0.0
        self.last_crossing_fraction = frac
        self.last_values = d[cross] @ np.array([self._ux, self._uy])
        self.last_upstream_n = n
        if frac < self.min_crossing_fraction:
            return self._summary(t0, t1, d[:0], response), cross
        return self._summary(t0, t1, d[cross], response), cross

    def _summary(self, t0: float, t1: float, d: np.ndarray,
                 response: float | None = None) -> PairDisplacement:
        if len(d) == 0:
            return PairDisplacement(t0, t1, 0.0, 0.0, 0.0, response)
        par = d[:, 0] * self._ux + d[:, 1] * self._uy
        perp = -d[:, 0] * self._uy + d[:, 1] * self._ux
        mag = np.hypot(d[:, 0], d[:, 1])
        moving = mag > 0.3
        coh = moving & (par > np.cos(np.radians(30)) * mag)
        coherence = float(coh.sum() / moving.sum()) if moving.any() else 0.0
        return PairDisplacement(t0, t1, float(np.median(par)), float(np.median(perp)),
                                coherence, response)

    def _push(self, pair: PairDisplacement | None, t: float) -> None:
        if pair is not None and self.lip_state is not None and self.lip_state.detected:
            # labio a la vista: no hay rebose en este instante
            pair = PairDisplacement(pair.t0, pair.t1, 0.0, 0.0, pair.coherence, pair.response)
        if pair is not None:
            self._pairs.append(pair)
        while self._pairs and t - self._pairs[0].t0 > self.window_s:
            self._pairs.popleft()

    def result(self) -> VelocityResult | None:
        if not self._pairs:
            return None
        span = self._pairs[-1].t1 - self._pairs[0].t0
        if span <= 0:
            return None
        px_s = sum(p.d_par for p in self._pairs) / span
        if self.positive_only and px_s < 0:
            px_s = 0.0
        mm = self.calib.mm_per_px
        return VelocityResult(
            t_ref=self._pairs[-1].t1,
            px_per_s=px_s,
            mm_per_s=px_s * mm if mm else None,
            window_s=span,
            n_pairs=len(self._pairs),
            coherence=sum(p.coherence for p in self._pairs) / len(self._pairs),
        )

    @property
    def pairs(self) -> list[PairDisplacement]:
        return list(self._pairs)


class VelocityEstimator(WindowedVelocity):
    """Estimador de velocidad de rebose por flujo óptico, para una cámara."""

    def __init__(self, calib: CalibrationConfig, *, window_s: float = 2.0,
                 proc_width: int = 480, flow: FarnebackFlow | None = None,
                 positive_only: bool = False, lip: LipConfig | None = None,
                 lip_reference: np.ndarray | None = None, crossing: bool = True) -> None:
        # flow=None → método principal (correlación de fase + Farnebäck)
        super().__init__(calib, window_s, positive_only, lip=lip, lip_reference=lip_reference,
                         crossing=crossing)
        self.proc_width = proc_width
        self.flow_method = flow or PhaseFarnebackFlow()
        self._pre: _RoiPreprocessor | None = None
        self._prev: tuple[float, np.ndarray] | None = None
        self._last_flow: np.ndarray | None = None  # flujo del último par (escala de proceso)
        self._beyond: np.ndarray | None = None  # píxeles más allá del labio (escala de proceso)
        self._last_dt = 0.0

    def reset(self) -> None:
        """Olvida el cuadro anterior y la ventana (p. ej. tras una reconexión)."""
        self._prev = None
        self._pairs.clear()

    def pair(self, prev: np.ndarray, curr: np.ndarray, t0: float, t1: float) -> PairDisplacement:
        """Desplazamiento entre dos imágenes ya preprocesadas (escala de proceso)."""
        assert self._pre is not None
        m = self._pre.mask
        f = self.flow_method.flow(prev, curr, m)
        self._last_flow, self._last_dt = f, t1 - t0
        if self.use_crossing:
            return self._flow_crossing(f, t0, t1)
        fx, fy = f[..., 0][m], f[..., 1][m]
        par = fx * self._ux + fy * self._uy
        perp = -fx * self._uy + fy * self._ux
        mag = np.hypot(fx, fy)
        moving = mag > 0.2
        coherent = moving & (par > np.cos(np.radians(30)) * mag)
        coherence = float(coherent.sum() / moving.sum()) if moving.any() else 0.0
        s = self._pre.scale
        self.last_values, self.last_upstream_n = par / s, None
        return PairDisplacement(t0, t1, float(np.median(par)) / s, float(np.median(perp)) / s,
                                coherence, self.flow_method.last_response)

    def _flow_crossing(self, f: np.ndarray, t0: float, t1: float) -> PairDisplacement:
        """Vectores del flujo denso que cruzan el labio (muestreo cada 2 px de proceso)."""
        assert self._pre is not None
        s, (x0, y0) = self._pre.scale, self._pre.box[:2]
        if self._beyond is None:
            self._beyond = beyond_mask(f.shape[:2], (x0, y0), s, self.lip_polyline,
                                       (self._ux, self._uy))
        ys, xs = np.mgrid[0:f.shape[0]:2, 0:f.shape[1]:2]
        p0 = np.stack([x0 + xs / s, y0 + ys / s], axis=-1).reshape(-1, 2)
        d = (f[ys, xs] / s).reshape(-1, 2).astype(np.float64)
        upstream = ~self._beyond[ys, xs].reshape(-1)
        reach = max(float(np.percentile(np.hypot(d[:, 0], d[:, 1]), 99)),
                    self.approach_px) + 2.0
        near = distance_to_polyline(p0, self.lip_polyline) <= reach
        pair, _ = self._crossing_pair(t0, t1, p0[near], d[near],
                                      self.flow_method.last_response, upstream[near])
        return pair

    def _lip_vector_field(self, spacing_px: float = 35.0
                          ) -> list[tuple[float, float, float, float, bool]]:
        """Flechas a lo largo del labio: en puntos cada ``spacing_px`` sobre la polilínea,
        desplazados aguas arriba media distancia de aproximación, con el flujo mediano de una
        ventana pequeña; ``cruza`` indica si esa flecha cuenta para la velocidad."""
        assert self._last_flow is not None and self._pre is not None
        f, pre = self._last_flow, self._pre
        s, (x0, y0) = pre.scale, pre.box[:2]
        h, w = f.shape[:2]
        poly = np.asarray(self.lip_polyline, np.float64)
        pts = []
        for a, b in zip(poly[:-1], poly[1:], strict=True):
            e = b - a
            # normal hacia aguas arriba (contra el flujo)
            n = np.array([-e[1], e[0]]) / max(float(np.hypot(*e)), 1e-9)
            if n @ np.array([self._ux, self._uy]) > 0:
                n = -n
            k = max(int(np.hypot(*e) // spacing_px), 1)
            for j in range(k):
                p = a + e * (j + 0.5) / k + n * (self.approach_px / 2)
                pts.append(p)
        r = max(int(round(spacing_px * s / 3)), 2)
        out = []
        for x, y in pts:
            cx, cy = int(round((x - x0) * s)), int(round((y - y0) * s))
            if not (0 <= cx < w and 0 <= cy < h):
                continue
            win = f[max(cy - r, 0):cy + r + 1, max(cx - r, 0):cx + r + 1].reshape(-1, 2)
            dx, dy = (float(np.median(win[:, 0])) / s, float(np.median(win[:, 1])) / s)
            out.append((float(x), float(y), dx / self._last_dt, dy / self._last_dt, (dx, dy)))
        if not out:
            return []
        p0 = np.array([(o[0], o[1]) for o in out])
        d = np.array([o[4] for o in out])
        cross = crossing_mask(p0, p0 + d, self.lip_polyline, (self._ux, self._uy),
                              self.approach_px)
        return [(o[0], o[1], o[2], o[3], bool(c)) for o, c in zip(out, cross, strict=True)]

    def update(self, frame: Frame) -> VelocityResult | None:
        """Procesa un cuadro y entrega la velocidad de la ventana (``None`` si aún no hay)."""
        if self._pre is None:
            self._pre = _RoiPreprocessor((frame.width, frame.height), self.calib, self.proc_width,
                                         self.lip_polyline or None)
        self._observe_lip(frame)
        self.last_values = self.last_upstream_n = None
        img = self._pre(frame.image)
        t = frame.t_ref
        pair = None
        if self._prev is not None:
            t_prev, img_prev = self._prev
            if t > t_prev:
                pair = self.pair(img_prev, img, t_prev, t)
            else:  # marca de tiempo no creciente: se reinicia la ventana
                self._pairs.clear()
        self._prev = (t, img)
        self._push(pair, t)
        return self.result()

    def vector_field(self, cells: int = 16) -> list[tuple[float, float, float, float, bool]]:
        """Campo de velocidad del último par, para dibujarlo como flechas.

        Divide la zona de velocidad en una grilla de ``cells`` columnas (celdas cuadradas) y
        entrega, por celda con al menos la mitad dentro de la zona, ``(x, y, vx, vy, cruza)``:
        el centro en píxeles de la imagen original, la velocidad mediana en px/s y si ese
        vector cruza el labio (siempre ``True`` si no se usa el labio).
        """
        if self._last_flow is None or self._pre is None or self._last_dt <= 0:
            return []
        if self.use_crossing:
            return self._lip_vector_field()
        f, m, pre = self._last_flow, self._pre.mask, self._pre
        h, w = m.shape
        step = max(w // cells, 4)
        x0, y0 = pre.box[0], pre.box[1]
        out = []
        for cy in range(0, h - step + 1, step):
            for cx in range(0, w - step + 1, step):
                cm = m[cy:cy + step, cx:cx + step]
                if cm.mean() < 0.5:
                    continue
                cf = f[cy:cy + step, cx:cx + step][cm]
                vx = float(np.median(cf[:, 0])) / pre.scale / self._last_dt
                vy = float(np.median(cf[:, 1])) / pre.scale / self._last_dt
                out.append((x0 + (cx + step / 2) / pre.scale, y0 + (cy + step / 2) / pre.scale,
                            vx, vy, True))
        if self.use_crossing and out:
            # una flecha "cruza" si su desplazamiento en el último par corta el labio
            p0 = np.array([(o[0], o[1]) for o in out])
            d = np.array([(o[2], o[3]) for o in out]) * self._last_dt
            cross = crossing_mask(p0, p0 + d, self.lip_polyline, (self._ux, self._uy),
                                  self.approach_px)
            out = [(*o[:4], bool(c)) for o, c in zip(out, cross, strict=True)]
        return out
