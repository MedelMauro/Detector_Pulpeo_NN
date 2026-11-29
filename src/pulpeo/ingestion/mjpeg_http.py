"""Lector MJPEG propio sobre HTTP (``multipart/x-mixed-replace``).

Alternativa a OpenCV/FFmpeg:
  - mide la hora de llegada justo al completar cada JPEG;
  - conserva los bytes JPEG originales (``last_jpeg``), útil para grabar sin recomprimir;
  - controla la autenticación (Basic, con usuario y contraseña en la URL) y los timeouts.
"""

from __future__ import annotations

import base64
import contextlib
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from typing import BinaryIO
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np

from pulpeo.core.frame import Frame
from pulpeo.ingestion.base import SourceError, SourceInfo, SourceState
from pulpeo.ingestion.stream_source import redact_uri

SOI = b"\xff\xd8"
EOI = b"\xff\xd9"
MAX_PART_BYTES = 20 * 1024 * 1024  # protección ante un stream malformado


class MultipartJpegReader:
    """Extrae JPEG sucesivos de un cuerpo ``multipart/x-mixed-replace``.

    Mantiene un *buffer* propio, de modo que los bytes leídos de más (inicio de la parte
    siguiente) no se pierden. Usa ``Content-Length`` cuando la parte lo declara; si no,
    delimita la imagen por sus marcadores de inicio (``FFD8``) y fin (``FFD9``).
    """

    def __init__(self, stream: BinaryIO, chunk_size: int = 65536) -> None:
        self._s = stream
        self._buf = bytearray()
        self._chunk = chunk_size

    def _fill(self) -> bool:
        read = getattr(self._s, "read1", self._s.read)
        data = read(self._chunk)
        if not data:
            return False
        self._buf += data
        return True

    def _readline(self) -> bytes | None:
        while True:
            i = self._buf.find(b"\n")
            if i >= 0:
                line = bytes(self._buf[: i + 1])
                del self._buf[: i + 1]
                return line
            if len(self._buf) > MAX_PART_BYTES or not self._fill():
                return None

    def _take(self, n: int) -> bytes | None:
        while len(self._buf) < n:
            if not self._fill():
                return None
        data = bytes(self._buf[:n])
        del self._buf[:n]
        return data

    def next_jpeg(self) -> bytes | None:
        """Devuelve el siguiente JPEG, o ``None`` si el stream terminó."""
        while True:
            headers = self._read_part_headers()
            if headers is None:
                return None
            length = headers.get("content-length", "")
            if length.isdigit() and 0 < int(length) <= MAX_PART_BYTES:
                data = self._take(int(length))
                if data is None:
                    return None
                if data.startswith(SOI):
                    return data
                continue  # parte que no es JPEG: se ignora
            data = self._take_until_eoi()
            if data is not None or not self._buf:
                return data

    def _read_part_headers(self) -> dict[str, str] | None:
        while True:  # avanzar hasta la línea de frontera (--boundary)
            line = self._readline()
            if line is None:
                return None
            if line.startswith(b"--"):
                break
        headers: dict[str, str] = {}
        while True:
            line = self._readline()
            if line is None:
                return None
            line = line.strip()
            if not line:
                return headers
            key, _, value = line.decode("latin-1").partition(":")
            headers[key.strip().lower()] = value.strip()

    def _take_until_eoi(self) -> bytes | None:
        while True:
            start = self._buf.find(SOI)
            end = self._buf.find(EOI, start + 2) if start >= 0 else -1
            if end >= 0:
                data = bytes(self._buf[start : end + 2])
                del self._buf[: end + 2]
                return data
            if len(self._buf) > MAX_PART_BYTES or not self._fill():
                return None


class MjpegHttpSource:
    """Stream MJPEG por HTTP leído con un parser propio (sin FFmpeg).

    ``timeout_s`` se aplica tanto a la conexión como a cada lectura del socket: si el
    stream se congela, la lectura vence, ``read()`` devuelve ``None`` y ``ThreadedReader``
    reconecta.
    """

    kind = "mjpeg"

    def __init__(self, url: str, camera_id: str | None = None, *, timeout_s: float = 5.0) -> None:
        self.url = url
        self.camera_id = camera_id or (
            urlsplit(url).path.rsplit("/", 1)[-1].split(".")[0] or "camara"
        )
        self._timeout_s = timeout_s
        self._resp = None
        self._reader: MultipartJpegReader | None = None
        self._pending: tuple[np.ndarray, float, bytes] | None = None
        self._info: SourceInfo | None = None
        self._state = SourceState.STOPPED
        self._seq = 0
        self.last_jpeg: bytes | None = None
        self.content_type = ""

    def _request(self) -> urllib.request.Request:
        parts = urlsplit(self.url)
        req = urllib.request.Request(redact_uri(self.url), headers={"User-Agent": "pulpeo"})
        if parts.username:
            token = f"{unquote(parts.username)}:{unquote(parts.password or '')}"
            req.add_header("Authorization",
                           "Basic " + base64.b64encode(token.encode()).decode("ascii"))
        return req

    def open(self) -> None:
        self.close()
        self._state = SourceState.CONNECTING
        try:
            resp = urllib.request.urlopen(self._request(), timeout=self._timeout_s)
        except (urllib.error.URLError, OSError) as exc:
            self._state = SourceState.STOPPED
            raise SourceError(f"No se pudo abrir MJPEG {redact_uri(self.url)}: {exc}") from exc
        # No se exige "multipart/x-mixed-replace" en Content-Type: algunos equipos declaran
        # otro tipo (p. ej. application/octet-stream). Si el cuerpo no trae imágenes, falla
        # más abajo con "no entregó ninguna imagen".
        self.content_type = resp.headers.get("Content-Type", "")
        self._resp = resp
        self._reader = MultipartJpegReader(resp)

        first = self._next_image()
        if first is None:
            self.close()
            raise SourceError("El stream MJPEG no entregó ninguna imagen")
        self._pending = first
        image = first[0]
        self._info = SourceInfo(
            kind="mjpeg", uri=redact_uri(self.url), width=image.shape[1],
            height=image.shape[0], nominal_fps=None, codec="MJPG",
        )
        self._state = SourceState.STREAMING

    def _next_image(self) -> tuple[np.ndarray, float, bytes] | None:
        assert self._reader is not None
        while True:
            try:
                data = self._reader.next_jpeg()
            except OSError:  # incluye TimeoutError: stream congelado o cortado
                return None
            if data is None:
                return None
            t_arrival = time.monotonic()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                self.last_jpeg = data
                return image, t_arrival, data
            # JPEG dañado: se descarta y se sigue con el próximo

    def read(self) -> Frame | None:
        if self._state is not SourceState.STREAMING:
            return None
        if self._pending is not None:
            item, self._pending = self._pending, None
        else:
            item = self._next_image()
        if item is None:
            return None  # corte o timeout → ThreadedReader reconecta
        image, t_arrival, data = item
        frame = Frame(self.camera_id, self._seq, t_arrival, datetime.now(UTC), image, jpeg=data)
        self._seq += 1
        return frame

    def close(self) -> None:
        if self._resp is not None:
            with contextlib.suppress(OSError):
                self._resp.close()
        self._resp = None
        self._reader = None
        self._pending = None
        self._state = SourceState.STOPPED

    @property
    def info(self) -> SourceInfo:
        if self._info is None:
            raise SourceError("La fuente no está abierta")
        return self._info

    @property
    def state(self) -> SourceState:
        return self._state
