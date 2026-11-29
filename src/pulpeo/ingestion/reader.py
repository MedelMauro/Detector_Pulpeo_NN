"""Lectura de una fuente en un hilo dedicado, con cola acotada.

Cada cámara tiene su propio ``ThreadedReader``. Así, una cámara lenta o caída no frena a las
demás, y varias cámaras se leen en paralelo: OpenCV libera el GIL mientras decodifica.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Literal

from pulpeo.core.frame import Frame
from pulpeo.ingestion.base import SourceError, SourceState, VideoSource
from pulpeo.ingestion.rate import FpsMeter

QueuePolicy = Literal["auto", "drop_oldest", "block"]


@dataclass(frozen=True, slots=True)
class SourceHealth:
    """Instantánea de la salud de una fuente."""

    camera_id: str
    state: SourceState
    fps_in: float | None  # FPS medido en ventana deslizante (tiempo de la fuente)
    degraded: bool  # FPS bajo min_valid, sin cuadros recientes o reconectando
    frames_read: int
    frames_dropped: int  # descartados por la cola (política drop_oldest)
    ts_corrected: int  # cuadros con marca de tiempo corregida
    reconnections: int
    last_frame_age_s: float | None  # tiempo desde el último cuadro recibido
    latency_ms: float | None  # media móvil de (entrega al consumidor − t_capture)
    last_error: str | None


class ThreadedReader:
    """Lee una ``VideoSource`` en segundo plano y entrega cuadros por una cola acotada.

    - ``policy="drop_oldest"``: si la cola está llena se descarta el cuadro más antiguo
      (fuentes en vivo: latencia acotada). ``"block"``: el lector espera (archivos: no se
      pierde ningún cuadro). ``"auto"``: ``block`` para archivos y ``drop_oldest`` en vivo.
    - ``reconnect``: ante un error, reintenta con espera exponencial (``backoff_s``).
      Por defecto solo en fuentes en vivo.
    """

    def __init__(
        self,
        source: VideoSource,
        *,
        policy: QueuePolicy = "auto",
        queue_size: int = 2,
        min_valid_fps: float = 2.0,
        stale_timeout_s: float = 5.0,
        reconnect: bool | None = None,
        backoff_s: tuple[float, float] = (1.0, 30.0),
        fps_window_s: float = 5.0,
    ) -> None:
        self.source = source
        self.camera_id = source.camera_id
        self._policy_req = policy
        self._policy: Literal["drop_oldest", "block"] = "drop_oldest"
        self._queue: deque[Frame] = deque()
        self._queue_size = max(1, queue_size)
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._min_valid_fps = min_valid_fps
        self._stale_timeout_s = stale_timeout_s
        self._reconnect_req = reconnect
        self._backoff = backoff_s
        self._meter = FpsMeter(window_s=fps_window_s)

        self._state = SourceState.STOPPED
        self._finished = False
        self._frames_read = 0
        self._frames_dropped = 0
        self._ts_corrected = 0
        self._reconnections = 0
        self._last_frame_mono: float | None = None
        self._latency_ms: float | None = None
        self._last_error: str | None = None

    # -- ciclo de vida -------------------------------------------------------------------
    def start(self) -> ThreadedReader:
        if self._thread is not None:
            raise RuntimeError("El lector ya fue iniciado")
        self._thread = threading.Thread(
            target=self._run, name=f"reader-{self.camera_id}", daemon=True
        )
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)

    def __enter__(self) -> ThreadedReader:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def finished(self) -> bool:
        """``True`` cuando la fuente terminó (fin de archivo) y la cola quedó vacía."""
        with self._cond:
            return self._finished and not self._queue

    # -- consumo -------------------------------------------------------------------------
    def get(self, timeout: float | None = None) -> Frame | None:
        """Entrega el siguiente cuadro de la cola; ``None`` si no hay uno dentro de ``timeout``."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while not self._queue:
                if self._finished or self._stop.is_set():
                    return None
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)
            frame = self._queue.popleft()
            self._cond.notify_all()
        lat = (time.monotonic() - frame.t_capture) * 1000.0
        self._latency_ms = lat if self._latency_ms is None else 0.9 * self._latency_ms + 0.1 * lat
        return frame

    def get_latest(self) -> Frame | None:
        """Entrega el cuadro más reciente y descarta los anteriores (sin esperar)."""
        with self._cond:
            if not self._queue:
                return None
            frame = self._queue.pop()
            self._frames_dropped += len(self._queue)
            self._queue.clear()
            self._cond.notify_all()
        lat = (time.monotonic() - frame.t_capture) * 1000.0
        self._latency_ms = lat if self._latency_ms is None else 0.9 * self._latency_ms + 0.1 * lat
        return frame

    @property
    def health(self) -> SourceHealth:
        now = time.monotonic()
        age = None if self._last_frame_mono is None else now - self._last_frame_mono
        fps = self._meter.fps
        state = self._state
        degraded = (
            state in (SourceState.CONNECTING, SourceState.RECONNECTING)
            or (age is not None and age > self._stale_timeout_s and state is SourceState.STREAMING)
            or (fps is not None and fps < self._min_valid_fps)
        )
        return SourceHealth(
            camera_id=self.camera_id,
            state=state,
            fps_in=fps,
            degraded=degraded,
            frames_read=self._frames_read,
            frames_dropped=self._frames_dropped,
            ts_corrected=self._ts_corrected,
            reconnections=self._reconnections,
            last_frame_age_s=age,
            latency_ms=self._latency_ms,
            last_error=self._last_error,
        )

    # -- hilo lector ---------------------------------------------------------------------
    def _run(self) -> None:
        delay = self._backoff[0]
        first = True
        while not self._stop.is_set():
            self._state = SourceState.CONNECTING if first else SourceState.RECONNECTING
            try:
                self.source.open()
            except SourceError as exc:
                self._last_error = str(exc)
                if not self._should_reconnect():
                    break
                self._wait_backoff(delay)
                delay = min(delay * 2, self._backoff[1])
                first = False
                continue

            if self._policy_req == "auto":
                self._policy = "block" if self.source.kind == "file" else "drop_oldest"
            else:
                self._policy = self._policy_req
            if not first:
                self._reconnections += 1
            self._state = SourceState.STREAMING
            delay = self._backoff[0]
            first = False

            ended = self._read_loop()
            self.source.close()
            if ended or self._stop.is_set() or not self._should_reconnect():
                break
            self._wait_backoff(delay)
            delay = min(delay * 2, self._backoff[1])

        self._state = SourceState.STOPPED if self._stop.is_set() else SourceState.ENDED
        with self._cond:
            self._finished = True
            self._cond.notify_all()

    def _read_loop(self) -> bool:
        """Lee hasta el fin, un error o una detención. Devuelve ``True`` si la fuente terminó."""
        while not self._stop.is_set():
            try:
                frame = self.source.read()
            except Exception as exc:  # errores de la biblioteca de video
                self._last_error = f"{type(exc).__name__}: {exc}"
                return False
            if frame is None:
                if self.source.state is SourceState.ENDED:
                    return True
                self._last_error = "La fuente dejó de entregar cuadros"
                return False

            stale = (
                self._last_frame_mono is not None
                and time.monotonic() - self._last_frame_mono > self._stale_timeout_s
            )
            self._last_frame_mono = time.monotonic()
            self._frames_read += 1
            self._ts_corrected += frame.ts_corrected
            self._meter.tick(frame.t_ref)
            if stale:
                self._last_error = "Cuadro recibido tras superar stale_timeout_s"
            self._put(frame)
        return False

    def _put(self, frame: Frame) -> None:
        with self._cond:
            if self._policy == "block":
                while len(self._queue) >= self._queue_size and not self._stop.is_set():
                    self._cond.wait(0.1)
            elif len(self._queue) >= self._queue_size:
                self._queue.popleft()
                self._frames_dropped += 1
            self._queue.append(frame)
            self._cond.notify_all()

    def _should_reconnect(self) -> bool:
        if self._reconnect_req is not None:
            return self._reconnect_req
        return self.source.kind != "file"

    def _wait_backoff(self, delay: float) -> None:
        self._state = SourceState.RECONNECTING
        self._stop.wait(delay)
