"""Fuente de video desde archivo (MP4, AVI, MKV...)."""

from __future__ import annotations

import csv
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Literal

import cv2
import numpy as np

from pulpeo.core.frame import Frame
from pulpeo.ingestion.base import SourceError, SourceInfo, SourceState
from pulpeo.ingestion.recorder import sidecar_paths
from pulpeo.ingestion.timestamps import TimestampSanitizer

Pacing = Literal["asfast", "realtime"]
TimestampMode = Literal["sanitized", "raw", "nominal"]


def _fourcc_to_str(value: float) -> str | None:
    code = int(value)
    if code <= 0:
        return None
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip() or None


class _JpegSequenceCapture:
    """Lee un ``.mjpeg`` grabado por ``ClipRecorder`` usando las posiciones del CSV.

    Decodifica con ``cv2.imdecode``, igual que el lector MJPEG en vivo, para que las imágenes
    reproducidas sean idénticas a las analizadas en operación (FFmpeg decodifica el mismo
    JPEG con pequeñas diferencias). Imita la parte de la interfaz de
    ``cv2.VideoCapture`` que usa ``FileSource``.
    """

    def __init__(self, path: Path, spans: list[tuple[int, int]]) -> None:
        self._fh = open(path, "rb")  # noqa: SIM115 (se cierra en release)
        self._spans = spans
        self._i = 0
        first = self._decode(*spans[0])
        self._h, self._w = first.shape[:2]

    def _decode(self, offset: int, length: int) -> np.ndarray | None:
        self._fh.seek(offset)
        data = self._fh.read(length)
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    def isOpened(self) -> bool:  # noqa: N802 (interfaz de OpenCV)
        return not self._fh.closed

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._i >= len(self._spans):
            return False, None
        img = self._decode(*self._spans[self._i])
        self._i += 1
        return img is not None, img

    def get(self, prop: int) -> float:
        return {
            cv2.CAP_PROP_FRAME_WIDTH: self._w,
            cv2.CAP_PROP_FRAME_HEIGHT: self._h,
            cv2.CAP_PROP_FRAME_COUNT: len(self._spans),
            cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*"MJPG"),
        }.get(prop, 0.0)

    def release(self) -> None:
        self._fh.close()


class FileSource:
    """Lee un archivo de video con OpenCV/FFmpeg.

    - ``pacing="asfast"``: entrega los cuadros tan rápido como se pidan (evaluación).
      ``pacing="realtime"``: respeta la línea de tiempo del video (simula una cámara).
    - ``loop=True``: al terminar, vuelve al inicio y continúa la línea de tiempo.
    - ``timestamp_mode``: ``"sanitized"`` (por defecto) corrige PTS anómalos con
      :class:`TimestampSanitizer`; ``"raw"`` usa el PTS del contenedor tal cual;
      ``"nominal"`` usa ``seq / FPS nominal`` (``nominal_fps`` o, si no se indica, el del
      contenedor).
    - ``use_sidecar=True``: si junto al video existe ``<nombre>.frames.csv`` (clips grabados
      con ``ClipRecorder``), las marcas de tiempo se toman de ahí (``t_rel_s``), que son las
      reales de captura. En ese caso ``timestamp_mode`` no se usa.
    """

    kind = "file"

    def __init__(
        self,
        path: str | Path,
        camera_id: str | None = None,
        *,
        pacing: Pacing = "asfast",
        loop: bool = False,
        timestamp_mode: TimestampMode = "sanitized",
        max_gap_ms: float | None = 1000.0,
        max_gap_factor: float | None = None,
        nominal_fps: float | None = None,
        use_sidecar: bool = True,
    ) -> None:
        self.path = Path(path)
        self.camera_id = camera_id or self._camera_from_meta() or self.path.stem
        self.pacing = pacing
        self.loop = loop
        self.timestamp_mode = timestamp_mode
        self._max_gap_ms = max_gap_ms
        self._max_gap_factor = max_gap_factor
        self._nominal_fps = nominal_fps
        self._cap: cv2.VideoCapture | None = None
        self._info: SourceInfo | None = None
        self._state = SourceState.STOPPED
        self._sanitizer: TimestampSanitizer | None = None
        self._seq = 0
        self._loops = 0
        self._pace_origin: tuple[float, float] | None = None  # (t_media_ms, monotonic_s)
        self._use_sidecar = use_sidecar
        self._sidecar: list[float] | None = None  # t_rel en ms, por cuadro
        self._spans: list[tuple[int, int]] | None = None  # (posición, largo) de cada JPEG
        self._sidecar_dt_ms = 0.0
        self._index = 0  # cuadro dentro de la pasada actual del archivo
        self._loop_offset_ms = 0.0
        self._last_t_ms: float | None = None

    # -- ciclo de vida -------------------------------------------------------------------
    def open(self) -> None:
        if not self.path.is_file():
            raise SourceError(f"No existe el archivo de video: {self.path}")
        self._state = SourceState.CONNECTING
        self._sidecar = self._load_sidecar() if self._use_sidecar else None
        self._cap = self._open_capture()
        cap = self._cap
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._info = SourceInfo(
            kind="file",
            uri=str(self.path),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            nominal_fps=fps,
            frame_count=count if count > 0 else None,
            codec=_fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)),
        )
        self._sanitizer = TimestampSanitizer(
            fps, max_gap_ms=self._max_gap_ms, max_gap_factor=self._max_gap_factor
        )
        self._seq = 0
        self._loops = 0
        self._index = 0
        self._loop_offset_ms = 0.0
        self._last_t_ms = None
        self._pace_origin = None
        self._state = SourceState.STREAMING

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._state is not SourceState.ENDED:
            self._state = SourceState.STOPPED

    def __enter__(self) -> FileSource:
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- propiedades ---------------------------------------------------------------------
    @property
    def info(self) -> SourceInfo:
        if self._info is None:
            raise SourceError("La fuente no está abierta")
        return self._info

    @property
    def state(self) -> SourceState:
        return self._state

    @property
    def corrected_timestamps(self) -> int:
        return self._sanitizer.corrected_count if self._sanitizer else 0

    @property
    def loops(self) -> int:
        return self._loops

    @property
    def timestamp_source(self) -> str:
        """Origen de las marcas de tiempo: ``"sidecar"`` o el ``timestamp_mode``."""
        return "sidecar" if self._sidecar is not None else self.timestamp_mode

    # -- lectura -------------------------------------------------------------------------
    def read(self) -> Frame | None:
        if self._cap is None or self._state is not SourceState.STREAMING:
            return None

        ok, image = self._cap.read()
        if not ok:
            if not self.loop or self._seq == 0:
                self._state = SourceState.ENDED
                return None
            self._cap.release()
            self._cap = self._open_capture()
            self._loops += 1
            assert self._sanitizer is not None
            self._sanitizer.restart()
            self._index = 0
            if self._sidecar is not None and self._last_t_ms is not None:
                self._loop_offset_ms = self._last_t_ms + self._sidecar_dt_ms
            ok, image = self._cap.read()
            if not ok:
                self._state = SourceState.ENDED
                return None

        raw_ms = self._cap.get(cv2.CAP_PROP_POS_MSEC)
        t_media_ms, corrected = self._media_time(raw_ms)
        if self.pacing == "realtime":
            self._wait_until(t_media_ms)

        frame = Frame(
            camera_id=self.camera_id,
            seq=self._seq,
            t_capture=time.monotonic(),
            t_wall=datetime.now(UTC),
            image=image,
            t_source_ms=t_media_ms,
            t_source_raw_ms=raw_ms,
            ts_corrected=corrected,
            loop=self._loops,
        )
        self._seq += 1
        self._index += 1
        self._last_t_ms = t_media_ms
        return frame

    def __iter__(self):
        while (frame := self.read()) is not None:
            yield frame

    # -- auxiliares ----------------------------------------------------------------------
    def _open_capture(self) -> cv2.VideoCapture | _JpegSequenceCapture:
        if self._spans:
            return _JpegSequenceCapture(self.path, self._spans)
        cap = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            self._state = SourceState.STOPPED
            raise SourceError(f"OpenCV/FFmpeg no pudo abrir el archivo: {self.path}")
        return cap

    def _camera_from_meta(self) -> str | None:
        _, meta_path = sidecar_paths(self.path)
        if not meta_path.is_file():
            return None
        try:
            return json.loads(meta_path.read_text(encoding="utf-8")).get("camera_id")
        except (OSError, ValueError):
            return None

    def _load_sidecar(self) -> list[float] | None:
        csv_path, _ = sidecar_paths(self.path)
        if not csv_path.is_file():
            return None
        with open(csv_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        times = [float(row["t_rel_s"]) * 1000.0 for row in rows]
        if not times:
            return None
        if self.path.suffix.lower() in (".mjpeg", ".mjpg") and all(
            row.get("jpeg_offset") for row in rows
        ):
            self._spans = [(int(r["jpeg_offset"]), int(r["jpeg_bytes"])) for r in rows]
        else:
            self._spans = None
        diffs = [b - a for a, b in zip(times, times[1:], strict=False) if b > a]
        self._sidecar_dt_ms = median(diffs) if diffs else 100.0
        return times

    def _media_time(self, raw_ms: float) -> tuple[float, bool]:
        assert self._sanitizer is not None and self._info is not None
        if self._sidecar is not None:
            if self._index < len(self._sidecar):
                return self._sidecar[self._index] + self._loop_offset_ms, False
            # el video tiene más cuadros que filas el CSV: se extrapola y se marca
            base = self._last_t_ms if self._last_t_ms is not None else 0.0
            return base + self._sidecar_dt_ms, True
        if self.timestamp_mode == "sanitized":
            return self._sanitizer.update(raw_ms)
        if self.timestamp_mode == "raw":
            return raw_ms, False
        fps = self._nominal_fps or self._info.nominal_fps or 30.0
        return self._seq * 1000.0 / fps, False

    def _wait_until(self, t_media_ms: float) -> None:
        now = time.monotonic()
        if self._pace_origin is None:
            self._pace_origin = (t_media_ms, now)
            return
        t0_media, t0_mono = self._pace_origin
        delay = t0_mono + (t_media_ms - t0_media) / 1000.0 - now
        if delay > 0:
            time.sleep(delay)
