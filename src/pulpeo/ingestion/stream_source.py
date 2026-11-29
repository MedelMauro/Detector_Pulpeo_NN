"""Fuentes en vivo leídas con OpenCV/FFmpeg: RTSP y MJPEG."""

from __future__ import annotations

import math
import os
import threading
import time
from datetime import UTC, datetime
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

import cv2

from pulpeo.core.frame import Frame
from pulpeo.ingestion.base import SourceError, SourceInfo, SourceState
from pulpeo.ingestion.timestamps import TimestampSanitizer

_ENV_LOCK = threading.Lock()


def redact_uri(uri: str) -> str:
    """Quita usuario y contraseña de una URI, para registros y pantallas."""
    parts = urlsplit(uri)
    if parts.username or parts.password:
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        parts = parts._replace(netloc=host)
    return urlunsplit(parts)


def fourcc_to_str(value: float) -> str | None:
    code = int(value)
    if code <= 0:
        return None
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip() or None


class StreamSource:
    """Stream en vivo (RTSP o MJPEG por HTTP) leído con ``cv2.VideoCapture`` + FFmpeg.

    - RTSP se fuerza a TCP: sin pérdida de paquetes en redes congestionadas.
    - ``open_timeout_s`` / ``read_timeout_s`` evitan bloqueos indefinidos; si la lectura
      vence, ``read()`` devuelve ``None`` y ``ThreadedReader`` reconecta (stream congelado).
    - Marca de tiempo (``timestamps``):
        * ``"pts"`` (por defecto en RTSP): la marca RTP del stream, puesta por la cámara al
          capturar, saneada con :class:`TimestampSanitizer` y anclada al reloj monotónico en
          el primer cuadro de cada conexión. Es inmune a la ráfaga de conexión, en la que
          FFmpeg entrega de golpe los cuadros acumulados.
        * ``"arrival"``: la hora de llegada (``t_capture``); ``t_source_ms`` queda en ``None``.
          Es la única opción para MJPEG, que no trae marcas propias.
    """

    def __init__(
        self,
        uri: str,
        camera_id: str | None = None,
        *,
        kind: str | None = None,
        open_timeout_s: float = 10.0,
        read_timeout_s: float = 5.0,
        timestamps: Literal["pts", "arrival"] | None = None,
    ) -> None:
        self.uri = uri
        self.kind = kind or ("rtsp" if uri.lower().startswith("rtsp://") else "mjpeg")
        self.camera_id = camera_id or (urlsplit(uri).path.rsplit("/", 1)[-1] or "camara")
        self._open_timeout_ms = int(open_timeout_s * 1000)
        self._read_timeout_ms = int(read_timeout_s * 1000)
        self._cap: cv2.VideoCapture | None = None
        self._info: SourceInfo | None = None
        self._state = SourceState.STOPPED
        self._seq = 0
        self.timestamps = timestamps or ("pts" if self.kind == "rtsp" else "arrival")
        self._sanitizer: TimestampSanitizer | None = None
        self._anchor_ms: float | None = None

    def open(self) -> None:
        self.close()
        self._state = SourceState.CONNECTING
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self._open_timeout_ms,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, self._read_timeout_ms,
        ]
        # Las opciones de FFmpeg se pasan por variable de entorno; se protege con un lock
        # porque varias cámaras pueden abrirse a la vez desde distintos hilos.
        with _ENV_LOCK:
            previous = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            if self.kind == "rtsp":
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            try:
                cap = cv2.VideoCapture(self.uri, cv2.CAP_FFMPEG, params)
            finally:
                if previous is None:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                else:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = previous
        if not cap.isOpened():
            cap.release()
            self._state = SourceState.STOPPED
            raise SourceError(f"No se pudo abrir {self.kind}: {redact_uri(self.uri)}")
        self._cap = cap
        self._info = SourceInfo(
            kind=self.kind,
            uri=redact_uri(self.uri),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            nominal_fps=cap.get(cv2.CAP_PROP_FPS) or None,
            codec=fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)),
        )
        # Cada conexión tiene su propia línea de tiempo RTP: se sanea y se ancla de nuevo.
        self._sanitizer = TimestampSanitizer(self._info.nominal_fps, max_gap_ms=10_000.0)
        self._anchor_ms = None
        self._state = SourceState.STREAMING

    def read(self) -> Frame | None:
        if self._cap is None or self._state is not SourceState.STREAMING:
            return None
        ok, image = self._cap.read()
        if not ok or image is None:
            return None  # corte, fin del stream o timeout de lectura → reconexión
        t_capture = time.monotonic()
        t_source = raw = None
        corrected = False
        if self.timestamps == "pts":
            raw = self._cap.get(cv2.CAP_PROP_POS_MSEC)
            if raw is not None and math.isfinite(raw):
                t_pts, corrected = self._sanitizer.update(raw)
                if self._anchor_ms is None:
                    self._anchor_ms = t_capture * 1000.0 - t_pts
                t_source = self._anchor_ms + t_pts
            else:
                raw = None
        frame = Frame(
            camera_id=self.camera_id,
            seq=self._seq,
            t_capture=t_capture,
            t_wall=datetime.now(UTC),
            image=image,
            t_source_ms=t_source,
            t_source_raw_ms=raw,
            ts_corrected=corrected,
        )
        self._seq += 1
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._state = SourceState.STOPPED

    @property
    def info(self) -> SourceInfo:
        if self._info is None:
            raise SourceError("La fuente no está abierta")
        return self._info

    @property
    def state(self) -> SourceState:
        return self._state
