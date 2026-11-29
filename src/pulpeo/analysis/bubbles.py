"""Segmentación de burbujas y seguimiento entre cuadros.

Segmentación (watershed por bordes, parametrizable por cámara). La apariencia de la
espuma cambia entre cámaras: en unas, las burbujas son domos brillantes separados por bordes
oscuros; en otras, celdas oscuras separadas por películas brillantes. El método trabaja sobre
el mapa de bordes, cuya polaridad se configura:

  1. gris, CLAHE opcional y suavizado gaussiano;
  2. mapa de bordes: *top-hat* blanco (bordes brillantes) o *black-hat* (bordes oscuros), con
     un elemento estructurante de ``border_kernel`` px;
  3. bordes = píxeles sobre el percentil ``border_percentile`` del mapa, dentro de la zona;
  4. distancia de cada píxel interior al borde más cercano; las semillas son los máximos
     locales de esa distancia mayores que ``seed_min_distance`` (centros de las celdas);
  5. *watershed* sobre la distancia invertida; se descartan regiones fuera del rango de
     diámetro ``[min_diameter_px, max_diameter_px]`` (px de la imagen original).

Seguimiento. Para cada par de cuadros se predice la posición de cada burbuja con el
desplazamiento global de la correlación de fase (robusto a desplazamientos grandes, FPS bajo).
Luego, según ``track_mode``:

  * ``plantilla`` (por defecto): se busca la apariencia de cada burbuja del cuadro anterior
    (un recorte de su tamaño) en el cuadro nuevo, a menos de ``track_gate`` × diámetro de la
    posición predicha, por correlación normalizada con ajuste subpíxel. Se acepta si la
    correlación supera ``track_min_corr``. No depende de que la segmentación del cuadro nuevo
    reproduzca el mismo contorno, así que el centroide no "salta".
  * ``centroide``: se asocia con la burbuja segmentada más cercana del cuadro nuevo si está a
    menos de ``track_gate`` × diámetro y su área no cambia más que ``track_max_area_ratio``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pulpeo.analysis.lip import beyond_mask, distance_to_polyline
from pulpeo.analysis.velocity import (
    PairDisplacement,
    VelocityResult,
    WindowedVelocity,
    crop_box,
)
from pulpeo.core.config import CalibrationConfig, SegmentationConfig


@dataclass(frozen=True, slots=True)
class Bubble:
    x: float  # centroide, px de la imagen original
    y: float
    area: float  # px² de la imagen original
    diameter: float  # diámetro equivalente, px de la imagen original


@dataclass(frozen=True, slots=True)
class Segmentation:
    bubbles: list[Bubble]
    labels: np.ndarray  # etiquetas en la escala de proceso (0 = fuera, -1 = borde)
    border: np.ndarray  # máscara de bordes detectados (escala de proceso)
    scale: float  # escala de proceso / original
    offset: tuple[int, int]  # esquina del recorte en la imagen original
    ms: float


@dataclass(frozen=True, slots=True)
class Match:
    x0: float
    y0: float
    x1: float
    y1: float
    diameter: float


class BubbleSegmenter:
    """Segmenta burbujas dentro de un polígono, con los parámetros de ``SegmentationConfig``."""

    def __init__(self, params: SegmentationConfig, size: tuple[int, int],
                 polygon: list[tuple[float, float]], lip: list | None = None) -> None:
        # con labio, el recorte se amplía más allá de él (allí terminan las burbujas que rebosan)
        self.p = params
        x0, y0, x1, y1 = crop_box(size, polygon, lip)
        self.box = (x0, y0, x1, y1)
        self.scale = min(1.0, params.proc_width / max(x1 - x0, 1))
        pw, ph = max(round((x1 - x0) * self.scale), 8), max(round((y1 - y0) * self.scale), 8)
        self.size = (pw, ph)
        mask = np.zeros((ph, pw), np.uint8)
        if polygon:
            pts = np.round([((x - x0) * self.scale, (y - y0) * self.scale) for x, y in polygon])
            cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
        else:
            mask[:] = 1
        self.mask = mask.astype(bool)
        k = max(int(params.border_kernel) | 1, 3)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self._clahe = (cv2.createCLAHE(params.clahe_clip, (8, 8))
                       if params.clahe_clip > 0 else None)

    def gray(self, image: np.ndarray) -> np.ndarray:
        """Recorte reducido, en gris y preprocesado (escala de proceso)."""
        x0, y0, x1, y1 = self.box
        crop = image[y0:y1, x0:x1]
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        g = cv2.resize(g, self.size, interpolation=cv2.INTER_AREA)
        if self._clahe is not None:
            g = self._clahe.apply(g)
        if self.p.blur_sigma > 0:
            g = cv2.GaussianBlur(g, (0, 0), self.p.blur_sigma)
        return g

    def segment(self, image: np.ndarray, gray: np.ndarray | None = None) -> Segmentation:
        import time

        t0 = time.perf_counter()
        p, m = self.p, self.mask
        g = self.gray(image) if gray is None else gray
        op = cv2.MORPH_TOPHAT if p.border_polarity == "brillante" else cv2.MORPH_BLACKHAT
        ridge = cv2.morphologyEx(g, op, self._kernel)
        thr = np.percentile(ridge[m], p.border_percentile) if m.any() else 255
        border = (ridge > thr) & m
        inside = (~border & m).astype(np.uint8)
        dist = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
        r = max(int(round(p.seed_min_distance)), 1)
        sk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        seeds = (dist >= cv2.dilate(dist, sk)) & (dist >= p.seed_min_distance)
        n, cc = cv2.connectedComponents(seeds.astype(np.uint8))
        markers = np.zeros(g.shape, np.int32)
        markers[cc > 0] = cc[cc > 0] + 1
        # Fuera de la ROI y los bordes detectados son "fondo" (marcador 1): así ninguna burbuja
        # se extiende por la red de bordes, que en el relieve es una meseta plana.
        markers[~m | border] = 1
        # cv2.watershed inunda según la diferencia de intensidad entre vecinos: el interior lleva
        # un relieve suave (distancia, 0-64) y los bordes un salto fuerte (255), que detiene el
        # avance de cada burbuja en su borde; donde el borde tiene huecos, decide la distancia.
        relief = ((1.0 - dist / max(float(dist.max()), 1.0)) * 64).astype(np.uint8)
        relief[border] = 255
        labels = cv2.watershed(cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR), markers)

        bubbles: list[Bubble] = []
        lab = labels.ravel()
        valid = lab > 1
        if valid.any():
            ids = lab[valid]
            ys, xs = np.divmod(np.flatnonzero(valid), labels.shape[1])
            count = np.bincount(ids)
            sx = np.bincount(ids, weights=xs)
            sy = np.bincount(ids, weights=ys)
            x0, y0 = self.box[0], self.box[1]
            s = self.scale
            for i in np.flatnonzero(count):
                area = count[i] / (s * s)
                d = 2.0 * np.sqrt(area / np.pi)
                if p.min_diameter_px <= d <= p.max_diameter_px:
                    bubbles.append(Bubble(x0 + sx[i] / count[i] / s, y0 + sy[i] / count[i] / s,
                                          float(area), float(d)))
        return Segmentation(bubbles, labels, border, self.scale, (self.box[0], self.box[1]),
                            (time.perf_counter() - t0) * 1000)


def overlay_png(seg: Segmentation, color=(10, 214, 255)) -> bytes:
    """PNG con transparencia: los bordes de la segmentación en ``color`` (BGR), el resto vacío."""
    h, w = seg.labels.shape
    rgba = np.zeros((h, w, 4), np.uint8)
    edge = seg.labels == -1
    inside = seg.labels > 1
    # el watershed marca también el contorno exterior de la zona: se conserva solo el interior
    edge &= cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    rgba[edge, :3] = color
    rgba[edge, 3] = 230
    return cv2.imencode(".png", rgba)[1].tobytes()


def diameter_stats(bubbles: list[Bubble]) -> dict:
    if not bubbles:
        return {"n": 0, "d10": None, "d50": None, "d90": None}
    d = np.array([b.diameter for b in bubbles])
    return {"n": len(bubbles), "d10": float(np.percentile(d, 10)),
            "d50": float(np.percentile(d, 50)), "d90": float(np.percentile(d, 90))}


def global_shift(prev: np.ndarray, curr: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Desplazamiento global (dx, dy) entre dos imágenes de proceso, por correlación de fase."""
    win = cv2.createHanningWindow((prev.shape[1], prev.shape[0]), cv2.CV_32F)
    mf = mask.astype(np.float32)
    a = ((prev.astype(np.float32) - np.float32(prev[mask].mean())) * mf).astype(np.float32)
    b = ((curr.astype(np.float32) - np.float32(curr[mask].mean())) * mf).astype(np.float32)
    (sx, sy), _ = cv2.phaseCorrelate(a, b, win)
    return sx, sy


def match_bubbles(prev: list[Bubble], curr: list[Bubble], shift: tuple[float, float],
                  gate: float, max_area_ratio: float) -> list[Match]:
    """Asocia burbujas de dos cuadros (vecino más cercano a la posición predicha, voraz)."""
    if not prev or not curr:
        return []
    pp = np.array([(b.x + shift[0], b.y + shift[1]) for b in prev])
    cp = np.array([(b.x, b.y) for b in curr])
    pa = np.array([b.area for b in prev])
    ca = np.array([b.area for b in curr])
    d = np.hypot(pp[:, None, 0] - cp[None, :, 0], pp[:, None, 1] - cp[None, :, 1])
    big = np.maximum(pa[:, None], ca[None, :])
    ratio = big / np.maximum(np.minimum(pa[:, None], ca[None, :]), 1e-9)
    limit = gate * np.array([b.diameter for b in prev])[:, None]
    d[(d > limit) | (ratio > max_area_ratio)] = np.inf
    matches: list[Match] = []
    order = np.argsort(d, axis=None)
    used_p, used_c = set(), set()
    for idx in order:
        i, j = divmod(int(idx), d.shape[1])
        if not np.isfinite(d[i, j]):
            break
        if i in used_p or j in used_c:
            continue
        used_p.add(i)
        used_c.add(j)
        matches.append(Match(prev[i].x, prev[i].y, curr[j].x, curr[j].y, curr[j].diameter))
    return matches


def _subpixel(r: np.ndarray, i: int, j: int) -> tuple[float, float]:
    """Ajuste parabólico del máximo de la correlación en (fila i, columna j)."""
    def peak(a: float, b: float, c: float) -> float:
        den = a - 2 * b + c
        return 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0

    h, w = r.shape
    dx = peak(r[i, j - 1], r[i, j], r[i, j + 1]) if 0 < j < w - 1 else 0.0
    dy = peak(r[i - 1, j], r[i, j], r[i + 1, j]) if 0 < i < h - 1 else 0.0
    return dx, dy


def track_templates(prev_gray: np.ndarray, curr_gray: np.ndarray, bubbles: list[Bubble],
                    shift: tuple[float, float], scale: float, offset: tuple[int, int],
                    gate: float, min_corr: float, valid: np.ndarray | None = None
                    ) -> list[Match]:
    """Busca cada burbuja del cuadro anterior en el nuevo por correlación de su apariencia.

    Las posiciones y diámetros están en px originales; ``prev_gray``/``curr_gray`` son las
    imágenes de proceso (escala ``scale``, origen ``offset``); ``shift`` es la predicción
    global en px originales. ``valid`` (opcional, escala de proceso) limita el recorte de cada
    burbuja a los píxeles válidos: junto al labio, solo la espuma, para que el borde fijo del
    labio no "atraiga" la correlación hacia desplazamiento cero.
    """
    h, w = prev_gray.shape
    out: list[Match] = []
    x0, y0 = offset
    for b in bubbles:
        r = max(int(round(0.6 * b.diameter * scale)), 4)  # medio lado del recorte
        cx, cy = (b.x - x0) * scale, (b.y - y0) * scale
        ci, cj = int(round(cy)), int(round(cx))
        if ci - r < 0 or cj - r < 0 or ci + r >= h or cj + r >= w:
            continue
        tpl = prev_gray[ci - r: ci + r + 1, cj - r: cj + r + 1]
        tmask = None
        if valid is not None:
            vm = valid[ci - r: ci + r + 1, cj - r: cj + r + 1]
            if vm.mean() < 0.35:  # la burbuja está casi toda fuera de la espuma
                continue
            if not vm.all():
                tmask = vm.astype(np.uint8) * 255
        if float((tpl[tmask > 0] if tmask is not None else tpl).std()) < 2.0:
            continue  # sin textura: la correlación no es confiable
        px, py = cx + shift[0] * scale, cy + shift[1] * scale
        g = max(int(np.ceil(gate * b.diameter * scale)), 2)
        pi, pj = int(round(py)), int(round(px))
        a0, a1 = pi - r - g, pi + r + g + 1
        b0, b1 = pj - r - g, pj + r + g + 1
        if a0 < 0 or b0 < 0 or a1 > h or b1 > w:
            continue
        res = cv2.matchTemplate(curr_gray[a0:a1, b0:b1], tpl, cv2.TM_CCOEFF_NORMED, mask=tmask)
        if tmask is not None:
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, best, _, (j, i) = cv2.minMaxLoc(res)
        if best < min_corr:
            continue
        sx, sy = _subpixel(res, i, j)
        nx = (b0 + j + sx + r) / scale + x0
        ny = (a0 + i + sy + r) / scale + y0
        # el centro del recorte (ci, cj) es la posición entera; se conserva la fracción
        nx += b.x - ((cj / scale) + x0)
        ny += b.y - ((ci / scale) + y0)
        out.append(Match(b.x, b.y, float(nx), float(ny), b.diameter))
    return out


class BubbleVelocityEstimator(WindowedVelocity):
    """Velocidad de rebose por seguimiento de burbujas segmentadas.

    - Se segmenta en la ROI base (``roi_polygon``, la zona amplia de espuma).
    - La velocidad usa solo las burbujas seguidas cuya posición actual cae en la zona de
      velocidad (``velocity_polygon``; si no hay, la misma ROI base).
    - Por par de cuadros: d_∥ = mediana de los desplazamientos de esas burbujas proyectados
      sobre la dirección del flujo. La ventana de tiempo es la misma que en el flujo óptico.
    """

    def __init__(self, calib: CalibrationConfig, params: SegmentationConfig, *,
                 window_s: float = 2.0, positive_only: bool = False, lip=None,
                 lip_reference: np.ndarray | None = None, crossing: bool = True) -> None:
        super().__init__(calib, window_s, positive_only, lip=lip, lip_reference=lip_reference,
                         crossing=crossing)
        self.params = params
        self._seg: BubbleSegmenter | None = None
        self._zone: np.ndarray | None = None  # máscara de la zona de velocidad (proceso)
        self._prev: tuple[float, np.ndarray, list[Bubble]] | None = None
        self.last_segmentation: Segmentation | None = None
        self.last_matches: list[Match] = []
        self.last_crossing: list[bool] = []
        self._inside: np.ndarray | None = None  # espuma antes del labio (escala de proceso)
        self._last_dt = 0.0

    def _setup(self, size: tuple[int, int]) -> None:
        self._seg = BubbleSegmenter(self.params, size, self.calib.roi_polygon,
                                    self.lip_polyline or None)
        zone = self.calib.velocity_polygon
        if zone:
            s, (x0, y0) = self._seg.scale, self._seg.box[:2]
            m = np.zeros(self._seg.mask.shape, np.uint8)
            pts = np.round([((x - x0) * s, (y - y0) * s) for x, y in zone]).astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
            self._zone = m.astype(bool) & self._seg.mask
        else:
            self._zone = self._seg.mask

    def in_zone(self, x: float, y: float) -> bool:
        assert self._seg is not None and self._zone is not None
        s, (x0, y0) = self._seg.scale, self._seg.box[:2]
        c, r = int((x - x0) * s), int((y - y0) * s)
        h, w = self._zone.shape
        return 0 <= r < h and 0 <= c < w and bool(self._zone[r, c])

    def update(self, frame) -> VelocityResult | None:
        if self._seg is None:
            self._setup((frame.width, frame.height))
        assert self._seg is not None
        self._observe_lip(frame)
        self.last_values = self.last_upstream_n = None
        gray = self._seg.gray(frame.image)
        seg = self._seg.segment(frame.image, gray)
        self.last_segmentation = seg
        t = frame.t_ref
        pair = None
        if self._prev is not None:
            t_prev, gray_prev, bubbles_prev = self._prev
            if t > t_prev:
                sx, sy = global_shift(gray_prev, gray, self._seg.mask)
                s = self._seg.scale
                p = self.params
                if self.use_crossing:
                    pair = self._lip_pair(gray_prev, gray, bubbles_prev, seg.bubbles,
                                          (sx / s, sy / s), t_prev, t)
                    self._prev = (t, gray, seg.bubbles)
                    self._push(pair, t)
                    return self.result()
                if p.track_mode == "plantilla":
                    # solo las burbujas que pueden llegar a la zona de velocidad
                    cand = [b for b in bubbles_prev if self.in_zone(b.x + sx / s, b.y + sy / s)]
                    matches = track_templates(gray_prev, gray, cand, (sx / s, sy / s), s,
                                              self._seg.box[:2], p.track_gate, p.track_min_corr)
                else:
                    matches = match_bubbles(bubbles_prev, seg.bubbles, (sx / s, sy / s),
                                            p.track_gate, p.track_max_area_ratio)
                matches = [m for m in matches if self.in_zone(m.x1, m.y1)]
                self.last_matches = matches
                self.last_crossing = [True] * len(matches)
                self._last_dt = t - t_prev
                self.last_values = np.array(
                    [(m.x1 - m.x0) * self._ux + (m.y1 - m.y0) * self._uy for m in matches])
                if matches:
                    dx = np.array([m.x1 - m.x0 for m in matches])
                    dy = np.array([m.y1 - m.y0 for m in matches])
                    par = dx * self._ux + dy * self._uy
                    perp = -dx * self._uy + dy * self._ux
                    mag = np.hypot(dx, dy)
                    moving = mag > 0.3
                    coh = moving & (par > np.cos(np.radians(30)) * mag)
                    coherence = float(coh.sum() / moving.sum()) if moving.any() else 0.0
                    pair = PairDisplacement(t_prev, t, float(np.median(par)),
                                            float(np.median(perp)), coherence)
            else:
                self._pairs.clear()
        self._prev = (t, gray, seg.bubbles)
        self._push(pair, t)
        return self.result()

    def _lip_pair(self, gray_prev: np.ndarray, gray: np.ndarray, prev: list[Bubble],
                  curr: list[Bubble], shift: tuple[float, float], t0: float,
                  t1: float) -> PairDisplacement:
        """Burbujas seguidas cerca del labio; solo cuentan las que lo cruzan hacia afuera."""
        assert self._seg is not None
        p, s = self.params, self._seg.scale
        x0, y0 = self._seg.box[:2]
        if self._inside is None:  # espuma: píxeles antes del labio
            self._inside = ~beyond_mask(gray.shape, (x0, y0), s, self.lip_polyline,
                                        (self._ux, self._uy))
        if prev:
            pts = np.array([(b.x, b.y) for b in prev])
            # la misma franja que el flujo óptico: a lo más la distancia de aproximación (más el
            # desplazamiento esperado y medio diámetro, porque se mide desde el centro)
            reach = (max(np.hypot(*shift), 0.0) + self.approach_px
                     + 0.5 * np.array([b.diameter for b in prev]))
            near = distance_to_polyline(pts, self.lip_polyline) <= reach
            h, w = self._inside.shape
            cols = np.clip(((pts[:, 0] - x0) * s).astype(int), 0, w - 1)
            rows = np.clip(((pts[:, 1] - y0) * s).astype(int), 0, h - 1)
            near &= self._inside[rows, cols]  # solo burbujas que aún no cruzan
            cand = [b for b, k in zip(prev, near, strict=True) if k]
        else:
            cand = []
        if p.track_mode == "plantilla":
            matches = track_templates(gray_prev, gray, cand, shift, s, self._seg.box[:2],
                                      p.track_gate, p.track_min_corr, valid=self._inside)
        else:  # por centroide (las burbujas fuera de la ROI no se segmentan: poco útil aquí)
            matches = match_bubbles(cand, curr, shift, p.track_gate, p.track_max_area_ratio)
        self.last_matches = matches
        self._last_dt = t1 - t0
        if not matches:
            self.last_crossing = []
            self.last_values, self.last_upstream_n = np.zeros(0), len(cand)
            return PairDisplacement(t0, t1, 0.0, 0.0, 0.0)
        p0 = np.array([(m.x0, m.y0) for m in matches])
        d = np.array([(m.x1 - m.x0, m.y1 - m.y0) for m in matches])
        pair, cross = self._crossing_pair(t0, t1, p0, d)
        self.last_crossing = [bool(c) for c in cross]
        return pair

    def reset(self) -> None:
        self._prev = None
        self._pairs.clear()

    def vector_field(self, cells: int = 0) -> list[tuple[float, float, float, float, bool]]:
        """Una flecha por burbuja seguida: (x, y, vx, vy, cruza el labio) en px y px/s."""
        if self._last_dt <= 0:
            return []
        flags = self.last_crossing or [True] * len(self.last_matches)
        return [(m.x1, m.y1, (m.x1 - m.x0) / self._last_dt, (m.y1 - m.y0) / self._last_dt, c)
                for m, c in zip(self.last_matches, flags, strict=False)]
