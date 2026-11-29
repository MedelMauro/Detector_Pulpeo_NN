"""Modelo de detección de pulpeo: metadatos, motores de inferencia y cadena en el tiempo.

Este módulo es el que usa la aplicación en operación:
solo depende de numpy y, para inferir, del *runtime* de OpenVINO. El entrenamiento
(``pulpeo.training``) produce una carpeta de modelo con esta estructura::

    models/<nombre>/
      modelo.yaml            metadatos: clases, muestreo, ventana, temperatura, alarma
      openvino/cnn.xml|bin   CNN por cuadro: entrada (N,3,224,224) RGB/255 → (rasgos, logits)
      openvino/temporal.xml  modelo temporal: entrada (N, pasos, d) → logits

La misma cadena (:func:`run_timeline` y :class:`PulpDetector`) se usa al evaluar un clip y
en vivo, para que la evaluación mida exactamente lo que verá el operador.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from pulpeo.detection.alarm import HysteresisAlarm
from pulpeo.detection.calibration import softmax
from pulpeo.detection.preprocess import INPUT_SIZE, crop_roi
from pulpeo.detection.temporal import FeatureWindow, TimeSampler

MODEL_FILE = "modelo.yaml"


# -- metadatos --------------------------------------------------------------------------------
class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AlarmParams(_Model):
    on_threshold: float = Field(0.7, gt=0, le=1)
    off_threshold: float = Field(0.4, ge=0, lt=1)
    on_delay_s: float = Field(5.0, ge=0)
    off_delay_s: float = Field(10.0, ge=0)


class ModelInfo(_Model):
    """Contenido de ``modelo.yaml``."""

    name: str
    classes: list[str] = Field(description="Orden de las salidas de la CNN y del modelo temporal")
    input_size: int = INPUT_SIZE
    sample_fps: float = 2.0
    window_s: float = 8.0
    steps: int = 16
    embed_dim: int | None = None
    cnn_base: str | None = None
    arch: str | None = Field(None, description="lstm o conv1d (None: aún sin modelo temporal)")
    temperature: float = 1.0
    alarm: AlarmParams = AlarmParams()
    dataset: dict = Field(default_factory=dict)
    training: dict = Field(default_factory=dict)
    export: dict = Field(default_factory=dict)
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(
        timespec="seconds"))

    @property
    def pulpeo_index(self) -> int | None:
        return self.classes.index("pulpeo") if "pulpeo" in self.classes else None

    def save(self, model_dir: Path) -> None:
        (Path(model_dir) / MODEL_FILE).write_text(
            yaml.safe_dump(self.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
            encoding="utf-8")

    @classmethod
    def load(cls, model_dir: Path) -> ModelInfo:
        data = yaml.safe_load((Path(model_dir) / MODEL_FILE).read_text(encoding="utf-8"))
        return cls.model_validate(data)


# -- motores --------------------------------------------------------------------------------
class Encoder(Protocol):
    def encode(self, crops_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N,224,224,3) BGR uint8 → (rasgos (N,d), logits (N,C))."""


class Temporal(Protocol):
    def logits(self, windows: np.ndarray) -> np.ndarray:
        """(N, pasos, d) → logits (N, C) sin calibrar."""


def to_input(crops_bgr: np.ndarray) -> np.ndarray:
    """Recortes BGR uint8 → tensor (N,3,H,W) RGB en [0, 1].

    Es el preprocesamiento de clasificación de Ultralytics para una imagen que ya mide
    224×224: sin cambio de tamaño, ``ToTensor`` y normalización con media 0 y desviación 1.
    """
    x = np.ascontiguousarray(crops_bgr[..., ::-1], dtype=np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def _compile(xml: Path, device: str, precision: str):
    """Compila un modelo OpenVINO con la precisión pedida.

    En CPU con bf16 nativo (por ejemplo, AVX-512 BF16), OpenVINO infiere en bf16 por
    defecto, lo que cambia los resultados. Se fuerza ``f32`` salvo que
    se pida otra precisión explícitamente.
    """
    import openvino as ov

    config = {"INFERENCE_PRECISION_HINT": precision} if device.upper() == "CPU" else {}
    return ov.Core().compile_model(str(xml), device, config)


class OpenVinoEncoder:
    def __init__(self, xml: Path, device: str = "CPU", precision: str = "f32") -> None:
        self._compiled = _compile(xml, device, precision)
        self._request = self._compiled.create_infer_request()

    def encode(self, crops_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = self._request.infer({0: to_input(crops_bgr)})
        emb, logits = (out[self._compiled.output(i)] for i in (0, 1))
        return np.asarray(emb, np.float32), np.asarray(logits, np.float32)


class OpenVinoTemporal:
    def __init__(self, xml: Path, device: str = "CPU", precision: str = "f32") -> None:
        self._compiled = _compile(xml, device, precision)
        self._request = self._compiled.create_infer_request()

    def logits(self, windows: np.ndarray) -> np.ndarray:
        out = self._request.infer({0: np.ascontiguousarray(windows, np.float32)})
        return np.asarray(out[self._compiled.output(0)], np.float32)


@dataclass
class ModelBundle:
    """Un modelo listo para inferir: metadatos + motores (OpenVINO o PyTorch)."""

    info: ModelInfo
    encoder: Encoder
    temporal: Temporal | None
    backend: str
    path: Path | None = None

    @classmethod
    def load_openvino(cls, model_dir: str | Path, device: str = "CPU",
                      precision: str = "f32") -> ModelBundle:
        model_dir = Path(model_dir)
        info = ModelInfo.load(model_dir)
        ov_dir = model_dir / "openvino"
        if not (ov_dir / "cnn.xml").is_file():
            raise FileNotFoundError(f"{model_dir}: falta exportar el modelo (pulpeo model export)")
        temporal = OpenVinoTemporal(ov_dir / "temporal.xml", device, precision) \
            if (ov_dir / "temporal.xml").is_file() else None
        return cls(info, OpenVinoEncoder(ov_dir / "cnn.xml", device, precision), temporal,
                   "openvino", model_dir)


# -- cadena en el tiempo ----------------------------------------------------------------------
@dataclass
class Timeline:
    """Resultado de recorrer un clip: una fila por cuadro muestreado."""

    times: np.ndarray  # (N,) s desde el inicio del clip
    temporal_logits: np.ndarray  # (N, C) logits del modelo temporal (NaN sin ventana)
    probs: np.ndarray  # (N, C) probabilidades calibradas del modelo temporal (NaN sin ventana)
    base_probs: np.ndarray  # (N, C) línea base: media de la softmax de la CNN en la ventana
    alarm: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # (N,) activa
    base_alarm: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))


def run_timeline(times: Sequence[float], emb: np.ndarray, cnn_logits: np.ndarray,
                 info: ModelInfo, temporal: Temporal | None) -> Timeline:
    """Ventanas, modelo temporal, calibración y alarma sobre los rasgos de un clip.

    Las ventanas se arman cuadro a cuadro con :class:`FeatureWindow`, exactamente como en
    vivo; el modelo temporal se evalúa en lote solo por eficiencia.
    """
    times = np.asarray(times, np.float64)
    n, c = len(times), len(info.classes)
    # Ventanas como índices de cuadros (misma lógica que FeatureWindow en vivo, sin copiar).
    fw = FeatureWindow(info.window_s, info.steps)
    ends, rows = [], []
    for i in range(n):
        fw.add(times[i], np.array([i], np.float32))
        a = fw.array()
        if a is not None:
            ends.append(i)
            rows.append(a[:, 0].astype(np.int64))
    cnn_p = softmax(cnn_logits)
    base = np.full((n, c), np.nan)
    raw = np.full((n, c), np.nan)
    probs = np.full((n, c), np.nan)
    if rows:
        idx = np.stack(rows)
        base[ends] = cnn_p[idx].mean(axis=1)
        if temporal is not None:
            lg = np.concatenate([temporal.logits(emb[idx[k:k + 256]])
                                 for k in range(0, len(idx), 256)])
            raw[ends] = lg
            probs[ends] = softmax(lg, info.temperature)
    tl = Timeline(times, raw, probs, base)
    tl.alarm = alarm_track(times, probs, info)
    tl.base_alarm = alarm_track(times, base, info)
    return tl


def alarm_track(times: np.ndarray, probs: np.ndarray, info: ModelInfo) -> np.ndarray:
    """Estado de la alarma de pulpeo en cada instante (histéresis y retardos en segundos)."""
    k = info.pulpeo_index
    out = np.zeros(len(times), bool)
    if k is None:
        return out
    a = info.alarm
    alarm = HysteresisAlarm(a.on_threshold, a.off_threshold, a.on_delay_s, a.off_delay_s)
    for i, t in enumerate(times):
        p = probs[i, k]
        out[i] = alarm.update(float(t), None if math.isnan(p) else float(p)).active
    return out


def encode_clip(clip: Path, roi: list | None, encoder: Encoder, sample_fps: float,
                batch: int = 64, progress=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recorre un clip con el tiempo de la extracción y devuelve (tiempos, rasgos, logits)."""
    from pulpeo.dataset.clips import open_clip

    source = open_clip(Path(clip))
    sampler = TimeSampler(sample_fps)
    times: list[float] = []
    embs: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    pending: list[np.ndarray] = []
    t0 = None

    def flush() -> None:
        if pending:
            e, lg = encoder.encode(np.stack(pending))
            embs.append(e)
            logits.append(lg)
            pending.clear()

    source.open()
    try:
        while (frame := source.read()) is not None:
            if t0 is None:
                t0 = frame.t_ref
            if not sampler.accept(frame.t_ref):
                continue
            times.append(frame.t_ref - t0)
            pending.append(crop_roi(frame.image, roi))
            if len(pending) >= batch:
                flush()
                if progress:
                    progress(times[-1])
        flush()
    finally:
        source.close()
    if not times:
        raise ValueError(f"{Path(clip).name}: sin cuadros")
    return np.asarray(times), np.concatenate(embs), np.concatenate(logits)


# -- detector en vivo -----------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class DetectionState:
    t_ref: float
    probs: dict[str, float] | None  # None mientras la ventana no está completa
    label: str | None
    alarm: bool
    alarm_since: float | None


class PulpDetector:
    """Detección de pulpeo de una cámara en vivo: un cuadro a la vez."""

    def __init__(self, bundle: ModelBundle) -> None:
        if bundle.temporal is None:
            raise ValueError("El modelo no tiene modelo temporal")
        self.bundle = bundle
        info = bundle.info
        self.sampler = TimeSampler(info.sample_fps)
        self.window = FeatureWindow(info.window_s, info.steps)
        a = info.alarm
        self.alarm = HysteresisAlarm(a.on_threshold, a.off_threshold, a.on_delay_s, a.off_delay_s)
        self.last: DetectionState | None = None
        self._t_last = -math.inf

    def update(self, t_ref: float, image: np.ndarray, roi: list | None) -> DetectionState | None:
        """Procesa un cuadro; devuelve el estado si el cuadro fue muestreado."""
        if t_ref < self._t_last:  # archivo en bucle: se reinicia todo
            self.sampler.reset()
            self.window.clear()
            self.alarm.reset()
        self._t_last = t_ref
        if not self.sampler.accept(t_ref):
            return None
        info = self.bundle.info
        emb, _ = self.bundle.encoder.encode(crop_roi(image, roi)[None])
        self.window.add(t_ref, emb[0])
        w = self.window.array()
        probs = None
        p_pulpeo = None
        if w is not None:
            p = softmax(self.bundle.temporal.logits(w[None]), info.temperature)[0]
            probs = {c: float(v) for c, v in zip(info.classes, p, strict=True)}
            k = info.pulpeo_index
            p_pulpeo = None if k is None else float(p[k])
        st = self.alarm.update(t_ref, p_pulpeo)
        label = None if probs is None else max(probs, key=probs.get)
        self.last = DetectionState(t_ref, probs, label, st.active, st.since)
        return self.last
