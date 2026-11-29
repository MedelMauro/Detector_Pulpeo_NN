"""Gestor de cámaras: configuración, lectura en paralelo y último cuadro de cada cámara.

Es el puente entre la configuración (YAML en ``config/cameras/``), la adquisición
(``ThreadedReader``) y la API web; además ejecuta el
análisis de cada cuadro.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

from pulpeo.analysis.bubbles import (
    BubbleSegmenter,
    BubbleVelocityEstimator,
    Segmentation,
    diameter_stats,
    overlay_png,
)
from pulpeo.analysis.lip import LipDetector, LipState
from pulpeo.analysis.velocity import (
    FarnebackFlow,
    PhaseFarnebackFlow,
    VelocityEstimator,
    VelocityResult,
)
from pulpeo.analysis.zones import CellAggregator, CellResult, ZoneOutput
from pulpeo.calibration.geometry import flow_unit_vector
from pulpeo.core.config import (
    AnalysisConfig,
    CalibrationConfig,
    CameraConfig,
    LipConfig,
    load_camera_config,
    save_camera_config,
)
from pulpeo.core.frame import Frame
from pulpeo.core.settings import AppSettings, DetectionConfig
from pulpeo.events.capture import EventCapture
from pulpeo.events.store import EventStore
from pulpeo.ingestion.base import SourceError, SourceState
from pulpeo.ingestion.factory import create_source_from_config
from pulpeo.ingestion.rate import FpsMeter, RateLimiter
from pulpeo.ingestion.reader import ThreadedReader
from pulpeo.ingestion.stream_source import redact_uri
from pulpeo.pipeline.trend import TrendRecorder

log = logging.getLogger(__name__)

DELETED_DIR = "_eliminadas"
HISTORY_DIR = "_historial"
# Ventana del pico de probabilidad de pulpeo publicado en el estado [s]. El estado llega al
# panel una vez por segundo (STATUS_PERIOD_S) y la detección muestrea varias veces por segundo:
# sin el pico, un pulpeo breve que cae entre dos estados no se vería (borde de alarma).
PEAK_WINDOW_S = 1.5


@dataclass
class _JpegCache:
    seq: int
    data: bytes


def _value(r: VelocityResult | None) -> float | None:
    """Velocidad publicada: mm/s si hay escala, si no px/s."""
    if r is None:
        return None
    return r.mm_per_s if r.mm_per_s is not None else r.px_per_s


class CameraRuntime:
    """Una cámara en ejecución: su lector, un hilo que guarda el último cuadro, un caché JPEG
    y un hilo de análisis (velocidad de rebose, si la cámara tiene dirección del flujo)."""

    def __init__(self, cfg: CameraConfig, measurement: bool = True,
                 detection: DetectionConfig | None = None,
                 events: EventStore | None = None) -> None:
        self.cfg = cfg
        # Registro de eventos de pulpeo: búfer de los últimos segundos y disparo.
        self.capture: EventCapture | None = None if events is None else EventCapture(
            cfg.camera_id, lambda: events.cfg, events.submit, source_kind=cfg.source.type)
        # Detección de pulpeo: None si está desactivada.
        self.detection_cfg = detection
        self._detection: threading.Thread | None = None
        self._det: dict | None = None if detection is None else \
            {"state": "iniciando", "model": None, "message": ""}
        # Medición de velocidad, labio y zonas. Se puede apagar desde
        # config/app.yaml (features.measurement): no se lanza el hilo de análisis.
        self.measurement = measurement
        self.reader: ThreadedReader | None = None
        self._latest: Frame | None = None
        self._seq = 0  # contador propio: crece con cada cuadro recibido
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._pump: threading.Thread | None = None
        self._jpeg_cache: dict[tuple[int, int], _JpegCache] = {}
        self.error: str | None = None
        self._new_frame = threading.Event()
        self._analysis: threading.Thread | None = None
        self._velocity: VelocityResult | None = None
        self._analysis_ms: float | None = None
        self._vectors: dict[tuple[int, int], tuple[float, float, bool]] = {}
        self._vectors_seq = 0
        self._segmentation: Segmentation | None = None
        self._segmentation_seq = 0
        self._seg_wanted_until = 0.0  # algún panel pidió la capa de segmentación
        self._seg_last = 0.0
        self._segmenter: BubbleSegmenter | None = None
        # Labio de rebose: estado y referencia (imagen de la calibración)
        self.calibration_image: Callable[[int], Path] | None = None
        self.reference_token = 0  # cambia al guardar una imagen de calibración
        self._lip: LipState | None = None
        self._lip_seq = 0
        self.trend = TrendRecorder()  # últimos minutos de velocidad y alarmas (la celda)
        self._zones: list[ZoneOutput] = []  # último resultado de cada zona (diagnóstico)
        self._cell: CellResult | None = None
        self._analysis_fps = FpsMeter(window_s=5.0)  # cuadros efectivamente analizados

    # -- ciclo de vida -------------------------------------------------------------------
    def start(self) -> None:
        if not self.cfg.enabled:
            return
        try:
            # Los archivos se muestran como una cámara: ritmo real y repetición continua.
            overrides = {"pacing": "realtime", "loop": True} \
                if self.cfg.source.type == "file" else {}
            source = create_source_from_config(self.cfg, **overrides)
        except (SourceError, KeyError, ValueError) as exc:
            self.error = str(exc)
            log.warning("Cámara %s: %s", self.cfg.camera_id, exc)
            return
        src = self.cfg.source
        self.reader = ThreadedReader(
            source, queue_size=2, min_valid_fps=src.fps.min_valid,
            stale_timeout_s=src.stale_timeout_s,
        ).start()
        self._stop.clear()
        self._pump = threading.Thread(target=self._run_pump, daemon=True,
                                      name=f"pump-{self.cfg.camera_id}")
        self._pump.start()
        if self.measurement:
            self._analysis = threading.Thread(target=self._run_analysis, daemon=True,
                                              name=f"analysis-{self.cfg.camera_id}")
            self._analysis.start()
        if self.detection_cfg is not None:
            self._detection = threading.Thread(target=self._run_detection, daemon=True,
                                               name=f"detection-{self.cfg.camera_id}")
            self._detection.start()

    def stop(self) -> None:
        self._stop.set()
        if self.reader is not None:
            self.reader.stop()
        self._new_frame.set()
        for th in (self._pump, self._analysis, self._detection):
            if th is not None:
                th.join(timeout=3)
        if self.capture is not None:
            self.capture.flush()  # el evento en curso se guarda tal como está

    def _run_pump(self) -> None:
        assert self.reader is not None
        while not self._stop.is_set():
            frame = self.reader.get(timeout=0.5)
            if frame is None:
                if self.reader.finished:
                    return
                continue
            with self._lock:
                self._latest = frame
                self._seq += 1
            self._new_frame.set()
            if self.capture is not None:
                try:
                    self.capture.add_frame(frame)
                except Exception as exc:  # el registro de eventos no debe detener la cámara
                    log.warning("Cámara %s: error en el búfer de eventos: %s",
                                self.cfg.camera_id, exc)

    # -- detección de pulpeo -----------------------------------------
    def _run_detection(self) -> None:
        """Muestrea el último cuadro por tiempo y actualiza la alarma de pulpeo de la cámara."""
        from pulpeo.dataset.extract import roi_for
        from pulpeo.detection.model import ModelBundle, PulpDetector

        cfg = self.detection_cfg
        assert cfg is not None
        model_dir = Path(cfg.model_dir)
        try:
            bundle = ModelBundle.load_openvino(model_dir, precision=cfg.precision)
            detector = PulpDetector(bundle)
        except FileNotFoundError:
            self._det = {"state": "sin_modelo", "model": None,
                         "message": f"No hay un modelo exportado en {model_dir}"}
            return
        except Exception as exc:  # un modelo dañado no debe detener la cámara
            log.warning("Cámara %s: no se pudo cargar el modelo: %s", self.cfg.camera_id, exc)
            self._det = {"state": "error", "model": None, "message": str(exc)}
            return
        name = bundle.info.name
        self._det = {"state": "esperando", "model": name, "message": ""}
        if self.capture is not None:
            a = bundle.info.alarm
            self.capture.set_model(name, a.on_threshold, a.off_threshold, bundle.info.sample_fps)
        last_seq, roi, roi_key = 0, None, None
        recent: deque[tuple[float, float]] = deque()  # (t_ref, p) para el pico
        while not self._stop.is_set():
            seq, frame = self.latest()
            if frame is None or seq == last_seq:
                time.sleep(0.02)
                continue
            last_seq = seq
            key = (self.cfg.calibration.version, frame.width, frame.height)
            if key != roi_key:
                try:
                    roi = roi_for(self.cfg.calibration, (frame.width, frame.height))
                except ValueError:
                    roi = None  # calibración de otra proporción: cuadrado central
                roi_key = key
            try:
                st = detector.update(frame.t_ref, frame.image, roi)
            except Exception as exc:
                log.warning("Cámara %s: error en la detección: %s", self.cfg.camera_id, exc)
                self._det = {"state": "error", "model": name, "message": str(exc)}
                time.sleep(1.0)
                continue
            if st is None:
                continue
            p = None if st.probs is None else st.probs.get("pulpeo")
            if self.capture is not None:
                self.capture.add_detection(st.t_ref, p, st.alarm)
            if recent and st.t_ref < recent[-1][0]:
                recent.clear()  # el tiempo retrocedió
            if p is not None:
                recent.append((st.t_ref, p))
            while recent and st.t_ref - recent[0][0] > PEAK_WINDOW_S:
                recent.popleft()
            self._det = {
                "state": "activo" if st.probs is not None else "esperando",
                "model": name, "message": "", "probs": st.probs, "label": st.label,
                "pulpeo": p,
                # máximo de los últimos PEAK_WINDOW_S segundos (borde de alarma del panel)
                "pulpeo_peak": max((q for _, q in recent), default=None),
                "alarm": st.alarm,
                "alarm_for_s": None if not st.alarm or st.alarm_since is None
                else round(st.t_ref - st.alarm_since, 1),
            }

    def lip_reference(self, calib: CalibrationConfig | None = None) -> np.ndarray | None:
        """Imagen de la calibración vigente, si en ella el labio (de la zona) está a la vista."""
        calib = calib or self.cfg.calibration
        if not (calib.lip_polyline and calib.lip_reference and self.calibration_image):
            return None
        path = self.calibration_image(calib.version)
        if not path.is_file():
            return None
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        return img

    def _make_estimator(self, calib: CalibrationConfig):
        a = self.cfg.analysis
        if calib.flow_angle_deg is None:
            return None
        lip = dict(lip=a.lip, lip_reference=self.lip_reference(calib),
                   crossing=a.velocity_reference == "labio")
        if a.velocity_method == "burbujas":
            return BubbleVelocityEstimator(calib, a.segmentation, window_s=a.velocity_window_s,
                                           positive_only=a.velocity_positive_only, **lip)
        flow = PhaseFarnebackFlow() if a.velocity_method == "fase+farneback" else FarnebackFlow()
        return VelocityEstimator(calib, window_s=a.velocity_window_s,
                                 proc_width=a.velocity_proc_width, flow=flow,
                                 positive_only=a.velocity_positive_only, **lip)

    def _make_estimators(self) -> list[tuple[str, object]]:
        """Un estimador por zona de rebose: (nombre, estimador)."""
        out = []
        for name, calib in self.cfg.calibration.zone_calibrations():
            est = self._make_estimator(calib)
            if est is not None:
                out.append((name, est))
        return out

    def _run_analysis(self) -> None:
        """Analiza el último cuadro disponible, con un tope de FPS por tiempo."""
        limiter = RateLimiter(self.cfg.source.fps.max_process)
        estimators: list[tuple[str, object]] = []
        aggregator: CellAggregator | None = None
        cfg_seen, last_seq = None, 0
        while not self._stop.is_set():
            self._new_frame.wait(0.5)
            self._new_frame.clear()
            cfg_now = (self.cfg.calibration, self.cfg.analysis, self.reference_token)
            if cfg_now != cfg_seen:  # calibración o parámetros nuevos: se rehace
                cfg_seen = cfg_now
                estimators = self._make_estimators()
                a = self.cfg.analysis
                aggregator = (CellAggregator(self.cfg.calibration, a.lip,
                                             window_s=a.velocity_window_s,
                                             positive_only=a.velocity_positive_only)
                              if estimators else None)
                self._segmenter = None
                self._velocity = None
                self._vectors = {}
                self._lip = None
                self._zones = []
                self._cell = None
                self._lip_seq += 1
            estimator = estimators[0][1] if estimators else None
            seq, frame = self.latest()
            if frame is None or seq == last_seq:
                continue
            self._maybe_segment(frame, estimator)
            if estimator is None:
                continue
            last_seq = seq
            if not limiter.accept(frame.t_ref):
                continue
            t0 = time.perf_counter()
            if self._analysis_fps._times and frame.t_ref < self._analysis_fps._times[-1]:
                self._analysis_fps = FpsMeter(window_s=5.0)  # el archivo volvió a empezar
            self._analysis_fps.tick(frame.t_ref)
            zones: list[ZoneOutput] = []
            failed = False
            for name, est in estimators:
                try:
                    res = est.update(frame)
                except Exception as exc:  # un error de análisis no debe detener la cámara
                    log.warning("Cámara %s (%s): error en el análisis: %s",
                                self.cfg.camera_id, name, exc)
                    est.reset()
                    failed = True
                    break
                zones.append(ZoneOutput(name, res, est.lip_state))
            if failed:
                continue
            ms = (time.perf_counter() - t0) * 1000
            prev = self._analysis_ms
            self._analysis_ms = ms if prev is None else 0.9 * prev + 0.1 * ms
            # Una sola medición de la celda: todas las zonas juntas.
            cell = aggregator.update(frame.t_ref, [est for _, est in estimators])
            self._zones, self._cell = zones, cell
            self._velocity = cell.velocity
            self._lip = cell.lip
            if cell.lip is not None:
                self._lip_seq += 1
            lip = cell.lip
            self.trend.add(time.time(), _value(cell.velocity),
                           None if lip is None else lip.fraction,
                           bool(lip and lip.detected), bool(lip and lip.sunk))
            field = [v for _, est in estimators for v in est.vector_field()]
            self._smooth_vectors(field)
            if isinstance(estimator, BubbleVelocityEstimator) and estimator.last_segmentation:
                self._publish_segmentation(estimator.last_segmentation)

    # -- capa de segmentación ------------------------------------------------------------
    def request_segmentation(self) -> None:
        """Un panel muestra la capa de segmentación: se calcula aunque el método sea otro."""
        self._seg_wanted_until = time.monotonic() + 3.0

    def _maybe_segment(self, frame: Frame, estimator) -> None:
        if isinstance(estimator, BubbleVelocityEstimator):
            return  # el estimador ya segmenta cada cuadro analizado
        now = time.monotonic()
        if now > self._seg_wanted_until or now - self._seg_last < 0.5:
            return
        if self._segmenter is None:
            self._segmenter = BubbleSegmenter(self.cfg.analysis.segmentation,
                                              (frame.width, frame.height),
                                              self.cfg.calibration.roi_polygon)
        self._seg_last = now
        self._publish_segmentation(self._segmenter.segment(frame.image))

    def _publish_segmentation(self, seg: Segmentation) -> None:
        self._segmentation = seg
        self._segmentation_seq += 1

    def segmentation(self) -> tuple[int, dict | None]:
        """Capa de segmentación para el panel: PNG de bordes, posición y estadísticas."""
        seg = self._segmentation
        if seg is None:
            return self._segmentation_seq, None
        h, w = seg.labels.shape
        mm = self.cfg.calibration.mm_per_px
        return self._segmentation_seq, {
            "png": base64.b64encode(overlay_png(seg)).decode("ascii"),
            "box": [seg.offset[0], seg.offset[1], seg.offset[0] + w / seg.scale,
                    seg.offset[1] + h / seg.scale],
            "image_size": self.cfg.calibration.image_size,
            "roi": self.cfg.calibration.roi_polygon,
            "zone": self.cfg.calibration.velocity_zone,
            "stats": diameter_stats(seg.bubbles),
            "mm_per_px": mm,
            "ms": seg.ms,
        }

    def _smooth_vectors(self, field: list[tuple[float, float, float, float, bool]],
                        alpha: float = 0.35) -> None:
        """Suaviza en el tiempo el campo de vectores (media móvil por celda), para dibujarlo.
        El quinto valor indica si el vector cruza el labio (se toma el último)."""
        new = {}
        for x, y, vx, vy, *rest in field:
            cross = bool(rest[0]) if rest else True
            key = (round(x), round(y))
            old = self._vectors.get(key)
            new[key] = (vx, vy, cross) if old is None else (
                old[0] + alpha * (vx - old[0]), old[1] + alpha * (vy - old[1]), cross)
        self._vectors = new
        self._vectors_seq += 1

    def vectors(self) -> tuple[int, dict]:
        """Campo de vectores para la capa del panel: posiciones en px de la imagen y px/s."""
        calib = self.cfg.calibration
        crossing = self.cfg.analysis.velocity_reference == "labio"
        return self._vectors_seq, {
            "image_size": calib.image_size,
            "zone": calib.velocity_zone,
            "flow_angle_deg": calib.flow_angle_deg,
            "lip": calib.lip_polyline,
            "crossing": bool(calib.lip_polyline) and crossing,
            "approach_px": self.cfg.analysis.lip.approach_px,
            # todas las zonas de rebose: labio y flujo de cada una
            "zones": [{"name": n, "lip": c.lip_polyline, "flow_angle_deg": c.flow_angle_deg,
                       "roi": c.roi_polygon, "crossing": bool(c.lip_polyline) and crossing}
                      for n, c in calib.zone_calibrations()],
            "vectors": [[x, y, round(vx, 2), round(vy, 2), int(c)]
                        for (x, y), (vx, vy, c) in self._vectors.items()],
        }

    def trend_snapshot(self, window_s: float = 180.0) -> dict:
        """Tendencia de los últimos ``window_s`` segundos (la celda) y alarmas del labio."""
        mm = self.cfg.calibration.mm_per_px
        calib = self.cfg.calibration
        return {**self.trend.snapshot(time.time(), window_s),
                "unit": "mm/s" if mm else "px/s",
                "lip_defined": any(c.lip_polyline for _, c in calib.zone_calibrations())}

    def lip(self) -> tuple[int, dict | None]:
        """Estado del labio para el panel: tramos (a la vista o no), fracción y celda hundida."""
        calib = self.cfg.calibration
        zcal = [(n, c) for n, c in calib.zone_calibrations() if c.lip_polyline]
        if not zcal:
            return self._lip_seq, None
        states = {z.name: z.lip for z in self._zones}
        zones = []
        for name, c in zcal:
            st = states.get(name)
            zones.append({
                "name": name, "polyline": c.lip_polyline,
                "segments": [] if st is None else [
                    [*s.p0, *s.p1, int(s.visible)] for s in st.segments],
                "fraction": None if st is None else st.fraction,
                "detected": False if st is None else st.detected,
                "visible_s": 0.0 if st is None else st.visible_s,
                "sunk": False if st is None else st.sunk,
            })
        cl = self._cell.lip if self._cell else None
        first = zones[0]
        return self._lip_seq, {
            "image_size": calib.image_size,
            "polyline": first["polyline"], "segments": first["segments"],
            # celda: fracción a la vista sobre todos los labios juntos
            "fraction": None if cl is None else cl.fraction,
            "detected": bool(cl and cl.detected),
            "visible_s": 0.0 if cl is None else cl.visible_s,
            "sunk": bool(cl and cl.sunk),
            "zones": zones,
        }

    def lip_preview(self, params: LipConfig, zone: int = 0) -> dict:
        """Evalúa el labio en el último cuadro con ``params`` (sin guardar): para ajustarlo.
        ``zone`` es el índice de la zona de rebose (0 = la principal)."""
        zcal = self.cfg.calibration.zone_calibrations()
        if not 0 <= zone < len(zcal):
            raise ValueError(f"La zona {zone + 1} no existe")
        calib = zcal[zone][1]
        if not calib.lip_polyline or calib.flow_angle_deg is None:
            raise ValueError("La cámara no tiene labio o dirección del flujo calibrados")
        _, frame = self.latest()
        if frame is None:
            raise ValueError("La cámara aún no entrega cuadros")
        det = LipDetector(calib.lip_polyline, params, flow_unit_vector(calib.flow_angle_deg),
                          self.lip_reference(calib))
        t0 = time.perf_counter()
        segs = det.measure(frame.image)
        ms = (time.perf_counter() - t0) * 1000
        total = sum(np.hypot(s.p1[0] - s.p0[0], s.p1[1] - s.p0[1]) for s in segs)
        vis = sum(np.hypot(s.p1[0] - s.p0[0], s.p1[1] - s.p0[1]) for s in segs if s.visible)
        # recorte del mismo cuadro alrededor del labio, para dibujar los tramos encima
        xs = [p[0] for p in calib.lip_polyline]
        ys = [p[1] for p in calib.lip_polyline]
        m = max(30.0, 2 * params.band_px + 10, params.approach_px + 20)
        x0, y0 = max(int(min(xs) - m), 0), max(int(min(ys) - m), 0)
        x1, y1 = min(int(max(xs) + m), frame.width), min(int(max(ys) + m), frame.height)
        crop = frame.image[y0:y1, x0:x1]
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return {
            "zone": zcal[zone][0],
            "zones": [n for n, _ in zcal],
            "lip": calib.lip_polyline,
            "flow_angle_deg": calib.flow_angle_deg,
            "image": base64.b64encode(buf.tobytes()).decode("ascii") if ok else None,
            "box": [x0, y0, x1, y1],
            "fraction": float(vis / max(total, 1e-9)),
            "has_reference": det.has_reference,
            "ms": ms,
            "image_size": [frame.width, frame.height],
            "segments": [{"p0": s.p0, "p1": s.p1, "visible": s.visible,
                          "contrast": round(s.contrast, 1), "alignment": round(s.alignment, 2),
                          "offset": round(s.offset, 1),
                          "corr": None if s.corr is None else round(s.corr, 2)} for s in segs],
        }

    def velocity(self) -> VelocityResult | None:
        """Última velocidad, si es reciente (de la ventana actual)."""
        v = self._velocity
        _, frame = self.latest()
        if v is None or frame is None:
            return None
        if frame.t_ref - v.t_ref > 2 * self.cfg.analysis.velocity_window_s:
            return None
        return v

    # -- acceso al último cuadro ---------------------------------------------------------
    @property
    def seq(self) -> int:
        return self._seq

    def latest(self) -> tuple[int, Frame | None]:
        with self._lock:
            return self._seq, self._latest

    def jpeg(self, width: int | None = None, quality: int = 80) -> tuple[int, bytes] | None:
        """JPEG del último cuadro, reducido a ``width`` px de ancho. Se comparte entre clientes."""
        seq, frame = self.latest()
        if frame is None:
            return None
        key = (width or 0, quality)
        cached = self._jpeg_cache.get(key)
        if cached is not None and cached.seq == seq:
            return seq, cached.data
        img = frame.image
        if width and width < img.shape[1]:
            h = round(img.shape[0] * width / img.shape[1])
            img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        elif frame.jpeg is not None and not width:
            self._jpeg_cache[key] = _JpegCache(seq, frame.jpeg)
            return seq, frame.jpeg
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None
        data = buf.tobytes()
        self._jpeg_cache[key] = _JpegCache(seq, data)
        return seq, data

    # -- estado --------------------------------------------------------------------------
    def status(self) -> dict:
        cfg, src = self.cfg, self.cfg.source
        uri = redact_uri(src.uri) if src.type != "file" else src.uri
        host = urlsplit(src.uri).hostname if src.type != "file" else None
        base = {
            "camera_id": cfg.camera_id,
            "name": cfg.name or cfg.camera_id,
            "enabled": cfg.enabled,
            "kind": src.type,
            "uri": uri,
            "host": host,
            "port": urlsplit(src.uri).port if src.type != "file" else None,
            "expected_fps": src.fps.expected,
            "calibrated": cfg.calibration.is_complete,
            "detection": self._det,
            "events": None if self.capture is None else self.capture.status(),
            "calibration_version": cfg.calibration.version,
        }
        v = self.velocity()
        base.update({
            "velocity_mm_s": None if v is None else v.mm_per_s,
            "velocity_px_s": None if v is None else v.px_per_s,
            "velocity_window_s": None if v is None else v.window_s,
            "velocity_coherence": None if v is None else v.coherence,
            "analysis_ms": self._analysis_ms,
        })
        afps = self._analysis_fps.fps if self._analysis_ms is not None else None
        base.update({
            "analysis_fps": afps,
            # En espuma real la velocidad se subestima con FPS bajo.
            "velocity_low_fps": (afps is not None and v is not None
                                 and afps < cfg.analysis.min_velocity_fps),
        })
        cl = self._cell.lip if self._cell else None
        zones = self._zones
        base.update({
            "lip_defined": self.measurement and any(
                c.lip_polyline for _, c in cfg.calibration.zone_calibrations()),
            # celda: todos los labios juntos
            "lip_fraction": None if cl is None else cl.fraction,
            "lip_detected": None if cl is None else cl.detected,
            "lip_visible_s": None if cl is None else cl.visible_s,
            "cell_sunk": None if cl is None else cl.sunk,
            "zones": [{"name": z.name,
                       "velocity_mm_s": None if z.result is None else z.result.mm_per_s,
                       "velocity_px_s": None if z.result is None else z.result.px_per_s,
                       "lip_fraction": None if z.lip is None else z.lip.fraction,
                       "lip_detected": None if z.lip is None else z.lip.detected,
                       "sunk": None if z.lip is None else z.lip.sunk} for z in zones],
        })
        _, frame = self.latest()
        size = None if frame is None else [frame.width, frame.height]
        if self.reader is None:
            return {**base, "state": "DESACTIVADA" if not cfg.enabled else "ERROR",
                    "degraded": cfg.enabled, "fps": None, "size": size, "latency_ms": None,
                    "frames": 0, "dropped": 0, "reconnections": 0, "ts_corrected": 0,
                    "last_frame_age_s": None, "error": self.error}
        h = self.reader.health
        return {
            **base,
            "state": h.state.value,
            "degraded": h.degraded,
            "fps": h.fps_in,
            "size": size,
            "latency_ms": h.latency_ms,
            "frames": h.frames_read,
            "dropped": h.frames_dropped,
            "reconnections": h.reconnections,
            "ts_corrected": h.ts_corrected,
            "last_frame_age_s": h.last_frame_age_s,
            "error": h.last_error if h.state is not SourceState.STREAMING else None,
        }


class CameraManager:
    """Carga las cámaras de ``config_dir`` y aplica altas, bajas, cambios y calibraciones."""

    def __init__(self, config_dir: str | Path, settings: AppSettings | None = None,
                 events: EventStore | None = None) -> None:
        self.config_dir = Path(config_dir)
        self.settings = settings or AppSettings()
        self.events = events
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self._cams: dict[str, CameraRuntime] = {}
        self._lock = threading.RLock()

    # -- ciclo de vida -------------------------------------------------------------------
    def start(self) -> None:
        for path in sorted(self.config_dir.glob("*.yaml")):
            try:
                cfg = load_camera_config(path, expand=False)
            except Exception as exc:  # un YAML inválido no debe impedir el arranque
                log.error("No se pudo cargar %s: %s", path.name, exc)
                continue
            if path.stem != cfg.camera_id:
                log.warning("%s: el nombre del archivo no coincide con camera_id=%s",
                            path.name, cfg.camera_id)
            self._start_camera(cfg)

    def stop(self) -> None:
        with self._lock:
            for cam in self._cams.values():
                cam.stop()
            self._cams.clear()

    def _start_camera(self, cfg: CameraConfig) -> CameraRuntime:
        cam = CameraRuntime(cfg, measurement=self.settings.features.measurement,
                            detection=self.settings.detection
                            if self.settings.features.detection else None,
                            events=self.events)
        cam.calibration_image = lambda v, cid=cfg.camera_id: self.calibration_image_path(cid, v)
        cam.start()
        with self._lock:
            self._cams[cfg.camera_id] = cam
        return cam

    # -- consulta ------------------------------------------------------------------------
    def ids(self) -> list[str]:
        with self._lock:
            return list(self._cams)

    def get(self, camera_id: str) -> CameraRuntime:
        with self._lock:
            if camera_id not in self._cams:
                raise KeyError(camera_id)
            return self._cams[camera_id]

    def statuses(self) -> list[dict]:
        with self._lock:
            cams = list(self._cams.values())
        return [c.status() for c in cams]

    def trends(self, window_s: float = 180.0) -> dict:
        """Tendencia de todas las cámaras, para compararlas en un mismo gráfico."""
        with self._lock:
            cams = list(self._cams.values())
        now = time.time()
        out = []
        for c in cams:
            snap = c.trend_snapshot(window_s)
            out.append({"camera_id": c.cfg.camera_id, "name": c.cfg.name or c.cfg.camera_id,
                        **{k: v for k, v in snap.items() if k not in ("now", "window_s")}})
        return {"now": now, "window_s": window_s, "cameras": out}

    def path_for(self, camera_id: str) -> Path:
        return self.config_dir / f"{camera_id}.yaml"

    def mark_event(self, camera_id: str) -> float:
        """Botón «Marcar pulpeo» de una cámara. ``ValueError`` si no se puede."""
        cam = self.get(camera_id)
        if cam.capture is None:
            raise ValueError("El registro de eventos no está disponible (requiere la detección)")
        return cam.capture.mark()

    # -- cambios -------------------------------------------------------------------------
    def create(self, cfg: CameraConfig) -> CameraRuntime:
        with self._lock:
            if cfg.camera_id in self._cams or self.path_for(cfg.camera_id).exists():
                raise FileExistsError(cfg.camera_id)
            save_camera_config(cfg, self.path_for(cfg.camera_id))
            return self._start_camera(cfg)

    def update(self, camera_id: str, cfg: CameraConfig) -> CameraRuntime:
        """Reemplaza la configuración y reinicia solo esa cámara (cambio en caliente)."""
        if cfg.camera_id != camera_id:
            raise ValueError("No se puede cambiar camera_id; cree una cámara nueva")
        with self._lock:
            old = self.get(camera_id)
            # La calibración y el análisis tienen sus propias pestañas y endpoints: si la
            # solicitud no los trae, se conservan (no se reemplazan por los valores por defecto).
            keep = {k: getattr(old.cfg, k) for k in ("calibration", "analysis")
                    if k not in cfg.model_fields_set}
            if keep:
                cfg = cfg.model_copy(update=keep)
            save_camera_config(cfg, self.path_for(camera_id))
            old.stop()
            return self._start_camera(cfg)

    def update_analysis(self, camera_id: str, analysis: AnalysisConfig) -> AnalysisConfig:
        """Guarda los parámetros de análisis; se aplican en caliente (sin reiniciar la lectura)."""
        with self._lock:
            cam = self.get(camera_id)
            cfg = cam.cfg.model_copy(update={"analysis": analysis})
            save_camera_config(cfg, self.path_for(camera_id))
            cam.cfg = cfg
            return analysis

    def update_calibration(self, camera_id: str, calib: CalibrationConfig) -> CalibrationConfig:
        """Guarda una nueva versión de la calibración y archiva la anterior en el historial."""
        with self._lock:
            cam = self.get(camera_id)
            previous = cam.cfg.calibration
            if previous.version > 0:
                hist = self.config_dir / HISTORY_DIR / camera_id
                hist.mkdir(parents=True, exist_ok=True)
                stamp = (previous.updated_at or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
                snapshot = cam.cfg.model_copy(update={"calibration": previous})
                save_camera_config(snapshot, hist / f"v{previous.version:03d}_{stamp}.yaml")
            new = CalibrationConfig.model_validate({
                **calib.model_dump(mode="json"),
                "version": previous.version + 1,
                "updated_at": datetime.now(UTC).isoformat(),
            })
            cfg = cam.cfg.model_copy(update={"calibration": new})
            save_camera_config(cfg, self.path_for(camera_id))
            cam.cfg = cfg  # la calibración no requiere reiniciar la lectura
            return new

    def calibration_image_path(self, camera_id: str, version: int) -> Path:
        """Imagen con la que se hizo una versión de la calibración (evidencia)."""
        return self.config_dir / HISTORY_DIR / camera_id / f"v{version:03d}_imagen.jpg"

    def save_calibration_image(self, camera_id: str, version: int, jpeg: bytes) -> Path:
        cam = self.get(camera_id)
        if version < 1 or version > cam.cfg.calibration.version:
            raise ValueError(f"La versión {version} de la calibración no existe")
        if not jpeg.startswith(b"\xff\xd8") or len(jpeg) > 20 * 1024 * 1024:
            raise ValueError("Se esperaba una imagen JPEG de hasta 20 MB")
        path = self.calibration_image_path(camera_id, version)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(jpeg)
        cam.reference_token += 1  # puede ser la referencia del labio: se rehace el análisis
        return path

    def calibration_history(self, camera_id: str) -> list[dict]:
        hist = self.config_dir / HISTORY_DIR / camera_id
        out = []
        for p in sorted(hist.glob("v*.yaml")) if hist.is_dir() else []:
            c = load_camera_config(p, expand=False).calibration
            out.append({"version": c.version, "updated_at": c.updated_at,
                        "scale_method": c.scale_method, "mm_per_px": c.mm_per_px,
                        "mm_per_px_cv": c.mm_per_px_cv, "archivo": p.name,
                        "imagen": self.calibration_image_path(camera_id, c.version).is_file()})
        return out

    def delete(self, camera_id: str) -> Path:
        """Detiene la cámara y mueve su YAML a ``_eliminadas/`` (recuperable)."""
        with self._lock:
            cam = self.get(camera_id)
            cam.stop()
            del self._cams[camera_id]
            src = self.path_for(camera_id)
            dest_dir = self.config_dir / DELETED_DIR
            dest_dir.mkdir(exist_ok=True)
            dest = dest_dir / f"{camera_id}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.yaml"
            if src.exists():
                src.replace(dest)
            return dest


def probe_source(cfg: CameraConfig, timeout_s: float = 15.0) -> dict:
    """Prueba de conexión: abre la fuente y lee un cuadro (para el botón "Probar")."""
    result: dict = {}

    def run() -> None:
        try:
            src = create_source_from_config(cfg, pacing="asfast")
            t0 = time.perf_counter()
            src.open()
            frame = src.read()
            info = src.info
            src.close()
            if frame is None:
                result["error"] = "La fuente se abrió pero no entregó cuadros"
                return
            result.update(ok=True, kind=info.kind, uri=info.uri, width=info.width,
                          height=info.height, codec=info.codec, nominal_fps=info.nominal_fps,
                          seconds=time.perf_counter() - t0)
        except Exception as exc:
            result["error"] = str(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        return {"ok": False, "error": f"Sin respuesta en {timeout_s:g} s"}
    return {"ok": result.get("ok", False), **result}


def blank_jpeg(width: int = 640, height: int = 360) -> bytes:
    return cv2.imencode(".jpg", np.zeros((height, width, 3), np.uint8))[1].tobytes()
