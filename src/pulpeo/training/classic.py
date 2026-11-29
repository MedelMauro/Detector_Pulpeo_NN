"""Modelos clásicos de comparación.

Sirven para responder si la alternativa elegida (YOLO + modelo temporal) supera a técnicas
más simples con los mismos datos, recortes, ventanas y umbral elegido por F2:

- Rasgos clásicos por cuadro (:class:`ClassicEncoder`), calculados sobre el mismo recorte
  de 224×224 que ve la CNN: intensidad y color (HSV), histogramas, brillos especulares,
  bordes y gradientes, textura de Haralick (matriz de co-ocurrencia; Haralick et al., 1973),
  patrones binarios locales (LBP; Ojala et al., 2002) y movimiento respecto del cuadro
  anterior. Son el tipo de rasgos de la visión clásica de espuma (Aldrich et al., 2010).
- Resumen de la ventana (:func:`window_stats`): media, desviación, mínimo, máximo y cambio
  (último − primero) de cada rasgo en los segundos de la ventana.
- Clasificadores: regresión logística y SVM de núcleo RBF (Cortes y Vapnik, 1995), con
  pesos por clase balanceados, y escalado de Platt (1999) en validación para obtener una
  probabilidad comparable a la de las redes.
"""

from __future__ import annotations

import cv2
import numpy as np

CLASSIC_NAMES = (
    ["gris_media", "gris_desv", "s_media", "s_desv", "v_media", "v_desv", "h_media", "h_desv"]
    + [f"hist_v{i}" for i in range(8)] + [f"hist_s{i}" for i in range(4)]
    + ["brillo_frac", "oscuro_frac", "laplaciano_var", "grad_media", "grad_desv", "bordes_frac"]
    + ["glcm_contraste", "glcm_homogeneidad", "glcm_energia", "glcm_entropia",
       "glcm_correlacion"]
    + [f"lbp{i}" for i in range(10)] + ["movimiento"])


def _lbp_lut() -> np.ndarray:
    """Código LBP de 8 vecinos → clase uniforme invariante a la rotación (0–9; Ojala, 2002)."""
    lut = np.empty(256, np.int64)
    for c in range(256):
        bits = [(c >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        lut[c] = sum(bits) if transitions <= 2 else 9
    return lut


_LUT = _lbp_lut()
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def _glcm(q: np.ndarray, levels: int = 16) -> np.ndarray:
    """Matriz de co-ocurrencia normalizada y simétrica, desplazamientos (0, 1) y (1, 0)."""
    m = np.zeros((levels, levels))
    for a, b in ((q[:, :-1], q[:, 1:]), (q[:-1, :], q[1:, :])):
        np.add.at(m, (a.ravel(), b.ravel()), 1)
    m = m + m.T
    return m / m.sum()


def frame_features(crop_bgr: np.ndarray, prev_gray: np.ndarray | None) -> tuple[np.ndarray,
                                                                                np.ndarray]:
    """Vector de rasgos clásicos de un recorte y su imagen gris reducida (para el movimiento)."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(np.float32) for i in range(3))
    g = gray.astype(np.float32)
    f = [g.mean() / 255, g.std() / 255, s.mean() / 255, s.std() / 255, v.mean() / 255,
         v.std() / 255, h.mean() / 180, h.std() / 180]
    f += list(np.histogram(v, 8, (0, 256))[0] / v.size)
    f += list(np.histogram(s, 4, (0, 256))[0] / s.size)
    f += [float((v > 220).mean()), float((v < 40).mean())]
    f += [float(cv2.Laplacian(gray, cv2.CV_32F).var()) / 1e3]
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)
    f += [float(mag.mean()) / 255, float(mag.std()) / 255,
          float((cv2.Canny(gray, 50, 150) > 0).mean())]
    small = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
    p = _glcm((small // 16).astype(np.int64))
    i, j = np.indices(p.shape)
    mu_i, mu_j = (i * p).sum(), (j * p).sum()
    sd_i = np.sqrt(((i - mu_i) ** 2 * p).sum())
    sd_j = np.sqrt(((j - mu_j) ** 2 * p).sum())
    nz = p[p > 0]
    f += [float(((i - j) ** 2 * p).sum()) / 225, float((p / (1 + np.abs(i - j))).sum()),
          float((p * p).sum()), float(-(nz * np.log2(nz)).sum()) / 8,
          float(((i - mu_i) * (j - mu_j) * p).sum() / max(sd_i * sd_j, 1e-9))]
    c = small[1:-1, 1:-1].astype(np.int16)
    code = np.zeros(c.shape, np.int64)
    for bit, (dy, dx) in enumerate(_OFFSETS):
        nb = small[1 + dy:small.shape[0] - 1 + dy, 1 + dx:small.shape[1] - 1 + dx]
        code |= (nb.astype(np.int16) >= c).astype(np.int64) << bit
    f += list(np.bincount(_LUT[code].ravel(), minlength=10) / code.size)
    tiny = cv2.resize(gray, (56, 56), interpolation=cv2.INTER_AREA).astype(np.float32)
    f += [0.0 if prev_gray is None else float(np.abs(tiny - prev_gray).mean()) / 255]
    return np.asarray(f, np.float32), tiny


class ClassicEncoder:
    """Misma interfaz que los codificadores de la CNN (``encode``), con rasgos clásicos.

    Recuerda el cuadro anterior para el rasgo de movimiento: llame a :meth:`reset` al empezar
    cada clip.
    """

    dim = len(CLASSIC_NAMES)

    def __init__(self) -> None:
        self._prev: np.ndarray | None = None

    def reset(self) -> None:
        self._prev = None

    def encode(self, crops_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = np.empty((len(crops_bgr), self.dim), np.float32)
        for n, crop in enumerate(crops_bgr):
            out[n], self._prev = frame_features(crop, self._prev)
        return out, np.zeros((len(crops_bgr), 2), np.float32)


def window_stats(frames: np.ndarray, rows: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Media, desviación, mínimo, máximo y cambio de cada rasgo en cada ventana: (N, 5·d)."""
    out = []
    for i in range(0, len(rows), chunk):
        w = frames[rows[i:i + chunk]]  # (n, pasos, d)
        out.append(np.concatenate([w.mean(1), w.std(1), w.min(1), w.max(1),
                                   w[:, -1] - w[:, 0]], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 5 * frames.shape[1]), np.float32)


class SkDetector:
    """Regresión logística o SVM RBF sobre un vector por ventana, con escalado de Platt.

    - ``reduce``: componentes principales (PCA) antes del clasificador (rasgos de YOLO).
    - La SVM se entrena con todos los positivos y, como máximo, ``max_train`` ventanas en
      total (submuestreo aleatorio de negativos): su costo crece con el cuadrado de los datos.
    """

    def __init__(self, kind: str, reduce: int | None = None, seed: int = 0,
                 max_train: int = 12000) -> None:
        if kind not in ("lr", "svm"):
            raise ValueError("kind: lr o svm")
        self.kind, self.reduce, self.seed, self.max_train = kind, reduce, seed, max_train
        self.pipe = None
        self.platt = None

    def _build(self):
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        steps = [StandardScaler()]
        if self.reduce:
            steps.append(PCA(self.reduce, random_state=self.seed))
        steps.append(LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0)
                     if self.kind == "lr" else
                     SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"))
        return make_pipeline(*steps)

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray | None = None,
            y_val: np.ndarray | None = None) -> SkDetector:
        from sklearn.linear_model import LogisticRegression

        y = np.asarray(y, bool)
        if self.kind == "svm" and len(y) > self.max_train:
            rng = np.random.default_rng(self.seed)
            pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
            keep = rng.choice(neg, max(self.max_train - len(pos), 1), replace=False)
            sel = np.sort(np.concatenate([pos, keep]))
            x, y = x[sel], y[sel]
        self.pipe = self._build().fit(x, y)
        if x_val is not None and y_val is not None and len(np.unique(y_val)) == 2:
            self.platt = LogisticRegression(C=1e6, max_iter=1000).fit(
                self._raw(x_val)[:, None], np.asarray(y_val, bool))
        return self

    def _raw(self, x: np.ndarray) -> np.ndarray:
        return self.pipe.decision_function(x)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Probabilidad de pulpeo (calibrada con Platt si hubo validación con ambas clases)."""
        raw = self._raw(x)
        if self.platt is not None:
            return self.platt.predict_proba(raw[:, None])[:, 1]
        return 1 / (1 + np.exp(-raw))
