"""Captura de eventos de pulpeo de una cámara: búfer en memoria y disparo.

Cada cámara mantiene un búfer circular con los últimos segundos de video (JPEG, a lo más
``fps_max`` cuadros por segundo). La detección informa la probabilidad
de pulpeo de cada cuadro muestreado; cuando supera el umbral de apertura se abre un evento
que incluye los ``pre_s`` segundos previos del búfer y sigue grabando hasta ``post_s`` segundos
después de la última muestra sobre el umbral (o hasta ``max_event_s``).

Tipos de evento:

- ``alarma``: durante el evento hubo muestras sobre el umbral de la alarma con la alarma
  activa (no basta con que siga encendida por el retardo de apagado de un evento anterior);
- ``dudoso``: la probabilidad superó el umbral de casos dudosos, pero no hubo alarma;
- ``manual``: el operador pulsó «Marcar pulpeo» (guarda los ``manual_s`` segundos previos).

En una cámara de archivo, el video se repite: los eventos automáticos se guardan solo en la
primera pasada (las siguientes los duplicarían). La pasada viene en ``Frame.loop``, porque la
línea de tiempo continúa entre pasadas. La marca manual sigue disponible.

Todo el tiempo se mide con ``Frame.t_ref`` (el FPS real es variable). Esta clase no
escribe en disco: entrega cada evento cerrado a ``sink`` (``EventStore.submit``).
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

import cv2

from pulpeo.core.frame import Frame
from pulpeo.events.config import EventsConfig

KINDS = ("alarma", "dudoso", "manual")


@dataclass(frozen=True)
class BufferedFrame:
    """Cuadro guardado en el búfer: su JPEG y sus marcas de tiempo (como en ``.frames.csv``)."""

    t_ref: float
    t_capture: float
    t_wall: datetime
    t_source_ms: float | None
    t_source_raw_ms: float | None
    ts_corrected: bool
    jpeg: bytes
    width: int
    height: int


@dataclass(frozen=True)
class DetSample:
    t_ref: float
    p: float | None  # probabilidad calibrada de pulpeo (None mientras se llena la ventana)
    alarm: bool


@dataclass
class CapturedEvent:
    camera_id: str
    source_kind: str
    t_start: float  # t_ref pedido para el inicio (t_disparo - pre_s)
    t_trigger: float  # primera muestra sobre el umbral, o la marca manual
    frames: list[BufferedFrame] = field(default_factory=list)
    samples: list[DetSample] = field(default_factory=list)
    end_due: float = 0.0  # t_ref al que se cierra si no hay más muestras sobre el umbral
    alarm: bool = False
    manual_t: float | None = None
    truncated: bool = False
    model: str | None = None
    on_threshold: float | None = None
    off_threshold: float | None = None
    uncertain_threshold: float | None = None
    sample_fps: float | None = None
    pre_s: float = 0.0
    post_s: float = 0.0

    @property
    def kind(self) -> str:
        if self.manual_t is not None:
            return "manual"
        return "alarma" if self.alarm else "dudoso"


class EventCapture:
    """Búfer y disparo de eventos de una cámara. Seguro entre hilos (lectura y detección)."""

    def __init__(self, camera_id: str, get_cfg: Callable[[], EventsConfig],
                 sink: Callable[[CapturedEvent], None], source_kind: str = "rtsp") -> None:
        self.camera_id = camera_id
        self.get_cfg = get_cfg
        self.sink = sink
        self.source_kind = source_kind
        self._lock = threading.Lock()
        self._frames: deque[BufferedFrame] = deque()
        self._samples: deque[DetSample] = deque()
        self._event: CapturedEvent | None = None
        self._last_t: float | None = None
        self._last_kept: float | None = None
        self.model: str | None = None
        self.on_threshold: float | None = None
        self.off_threshold: float | None = None
        self.sample_fps: float | None = None
        self.saved = 0
        self.discarded = 0
        self._looped = False  # cámara de archivo: el video ya se recorrió una vez

    # -- configuración ----------------------------------------------------------------------
    def set_model(self, name: str, on_threshold: float, off_threshold: float,
                  sample_fps: float) -> None:
        self.model, self.on_threshold = name, on_threshold
        self.off_threshold, self.sample_fps = off_threshold, sample_fps

    def allowed(self, cfg: EventsConfig | None = None) -> tuple[bool, str]:
        """Si esta cámara puede guardar eventos, y si no, por qué."""
        cfg = cfg or self.get_cfg()
        if not cfg.enabled:
            return False, "registro de eventos desactivado"
        if self.source_kind == "file" and not cfg.include_file_sources:
            return False, "cámara de archivo (se puede activar en la configuración de eventos)"
        return True, ""

    # -- entrada: cuadros (hilo de lectura) --------------------------------------------------
    def add_frame(self, frame: Frame) -> None:
        cfg = self.get_cfg()
        ok, _ = self.allowed(cfg)
        if not ok:
            with self._lock:
                self._reset()
            return
        t = frame.t_ref
        with self._lock:
            if self._last_t is not None and t < self._last_t:
                self._reset()  # el tiempo retrocedió (el archivo volvió a empezar)
                self._looped = True
            if frame.loop > 0 and not self._looped:
                # Primera vuelta del archivo (la línea de tiempo sigue): el evento abierto es de
                # la primera pasada y se cierra con lo que tiene; luego se vacía el búfer, para
                # no mezclar el final del video con su comienzo.
                if self._event is not None:
                    self._event.truncated = True
                    self._finish()
                self._reset()
                self._looped = True
            self._last_t = t
            keep = cfg.fps_max <= 0 or self._last_kept is None \
                or t - self._last_kept >= 0.85 / cfg.fps_max
        if keep:
            jpeg = frame.jpeg
            if jpeg is None:  # fuente sin JPEG original (RTSP H.264, archivos): se codifica
                ok_enc, buf = cv2.imencode(".jpg", frame.image,
                                           [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
                jpeg = buf.tobytes() if ok_enc else None
            if jpeg is not None:
                bf = BufferedFrame(t, frame.t_capture, frame.t_wall, frame.t_source_ms,
                                   frame.t_source_raw_ms, frame.ts_corrected, jpeg,
                                   frame.width, frame.height)
                with self._lock:
                    if self._last_t != t:  # se reinició mientras se codificaba
                        return
                    self._last_kept = t
                    self._frames.append(bf)
                    while self._frames and t - self._frames[0].t_ref > cfg.buffer_s:
                        self._frames.popleft()
                    if self._event is not None:
                        self._event.frames.append(bf)
        with self._lock:
            self._maybe_close(t, cfg)

    # -- entrada: detección (hilo de detección) ----------------------------------------------
    def add_detection(self, t_ref: float, p: float | None, alarm: bool) -> None:
        cfg = self.get_cfg()
        if not self.allowed(cfg)[0]:
            return
        s = DetSample(t_ref, p, alarm)
        # alarma propia del evento: activa y con la probabilidad del evento sobre su umbral
        own_alarm = (alarm and p is not None and self.on_threshold is not None
                     and p >= self.on_threshold)
        with self._lock:
            self._samples.append(s)
            while self._samples and t_ref - self._samples[0].t_ref > cfg.buffer_s:
                self._samples.popleft()
            ev = self._event
            if ev is not None:
                ev.samples.append(s)
                ev.alarm = ev.alarm or own_alarm
            thr = self._open_threshold(cfg)
            if thr is None or p is None or p < thr:
                return
            if ev is None:
                if self._looped and self.source_kind == "file":
                    return  # segunda pasada del video: el evento ya se guardó
                ev = self._open(t_ref, t_ref - cfg.pre_s, cfg)
                ev.alarm = own_alarm
            ev.end_due = max(ev.end_due, t_ref + cfg.post_s)

    def mark(self) -> float:
        """Botón «Marcar pulpeo»: guarda los ``manual_s`` segundos previos y ``post_s`` después.

        Devuelve el ``t_ref`` de la marca. ``ValueError`` si no hay video en el búfer.
        """
        cfg = self.get_cfg()
        ok, why = self.allowed(cfg)
        if not ok:
            raise ValueError(f"No se guardan eventos de esta cámara: {why}")
        with self._lock:
            if not self._frames or self._last_t is None:
                raise ValueError("Aún no hay video en el búfer de la cámara")
            t = self._last_t
            ev = self._event
            if ev is None:
                ev = self._open(t, t - cfg.manual_s, cfg)
            ev.manual_t = t
            ev.end_due = max(ev.end_due, t + cfg.post_s)
            return t

    # -- estado -----------------------------------------------------------------------------
    def status(self) -> dict:
        ok, why = self.allowed()
        with self._lock:
            ev = self._event
            return {"enabled": ok, "reason": why, "recording": ev is not None,
                    "repeat": self._looped and self.source_kind == "file",
                    "kind": None if ev is None else ev.kind,
                    "buffer_s": round(self._frames[-1].t_ref - self._frames[0].t_ref, 1)
                    if len(self._frames) > 1 else 0.0,
                    "saved": self.saved, "discarded": self.discarded}

    def flush(self) -> None:
        """Al detener la cámara: entrega el evento abierto tal como está."""
        with self._lock:
            if self._event is not None:
                self._event.truncated = True
                self._finish()

    # -- interno ----------------------------------------------------------------------------
    def _open_threshold(self, cfg: EventsConfig) -> float | None:
        if self.on_threshold is None:
            return None
        if cfg.save_uncertain:
            return min(cfg.uncertain_threshold, self.on_threshold)
        return self.on_threshold

    def _open(self, t_trigger: float, t_start: float, cfg: EventsConfig) -> CapturedEvent:
        ev = CapturedEvent(
            camera_id=self.camera_id, source_kind=self.source_kind, t_start=t_start,
            t_trigger=t_trigger,
            frames=[f for f in self._frames if f.t_ref >= t_start],
            samples=[s for s in self._samples if s.t_ref >= t_start],
            model=self.model, on_threshold=self.on_threshold, off_threshold=self.off_threshold,
            uncertain_threshold=cfg.uncertain_threshold if cfg.save_uncertain else None,
            sample_fps=self.sample_fps, pre_s=cfg.pre_s, post_s=cfg.post_s,
        )
        self._event = ev
        return ev

    def _maybe_close(self, t: float, cfg: EventsConfig) -> None:
        ev = self._event
        if ev is None:
            return
        first = ev.frames[0].t_ref if ev.frames else ev.t_start
        if t - first >= cfg.max_event_s:
            ev.truncated = True
            self._finish()
        elif t >= ev.end_due:
            self._finish()

    def _finish(self) -> None:
        ev, self._event = self._event, None
        cfg = self.get_cfg()
        if ev is None or len(ev.frames) < 2:
            return
        if ev.kind == "dudoso" and not cfg.save_uncertain:
            # Sin casos dudosos solo se guardan los eventos con alarma (p. ej., un pico
            # sobre el umbral más corto que el retardo de activación).
            self.discarded += 1
            return
        self.saved += 1
        self.sink(ev)

    def _reset(self) -> None:
        self._frames.clear()
        self._samples.clear()
        self._event = None
        self._last_t = None
        self._last_kept = None
