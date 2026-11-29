"""Construcción de la fuente adecuada a partir de una URI o de la configuración de una cámara."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pulpeo.core.config import CameraConfig, expand_env
from pulpeo.ingestion.base import VideoSource
from pulpeo.ingestion.file_source import FileSource
from pulpeo.ingestion.mjpeg_http import MjpegHttpSource
from pulpeo.ingestion.stream_source import StreamSource

FILE_OPTIONS = {"pacing", "loop", "timestamp_mode", "max_gap_ms", "max_gap_factor",
                "nominal_fps"}


def source_kind(uri: str) -> str:
    lower = uri.lower()
    if lower.startswith("rtsp://"):
        return "rtsp"
    if lower.startswith(("http://", "https://")):
        return "mjpeg"
    return "file"


def create_source(
    uri: str,
    camera_id: str | None = None,
    *,
    mjpeg_backend: Literal["http", "opencv"] = "http",
    open_timeout_s: float = 10.0,
    read_timeout_s: float = 5.0,
    **file_options,
) -> VideoSource:
    """Crea la fuente según la URI: ruta de archivo, ``rtsp://`` o ``http(s)://`` (MJPEG).

    Las opciones de archivo (``pacing``, ``loop``, marcas de tiempo) se ignoran en vivo.
    """
    kind = source_kind(uri)
    if kind == "file":
        return FileSource(Path(uri), camera_id, **file_options)
    if kind == "mjpeg" and mjpeg_backend == "http":
        return MjpegHttpSource(uri, camera_id, timeout_s=read_timeout_s)
    return StreamSource(uri, camera_id, kind=kind, open_timeout_s=open_timeout_s,
                        read_timeout_s=read_timeout_s)


def create_source_from_config(cfg: CameraConfig, **overrides) -> VideoSource:
    """Crea la fuente descrita en el YAML de una cámara.

    ``overrides`` reemplaza opciones puntuales (por ejemplo, ``pacing="asfast"`` al diagnosticar).
    """
    src = cfg.source
    ts = src.timestamps
    options = dict(
        pacing=src.pacing,
        loop=src.loop,
        timestamp_mode=ts.mode,
        max_gap_ms=ts.max_gap_ms,
        max_gap_factor=ts.max_gap_factor,
        nominal_fps=ts.nominal_fps,
    )
    options.update(overrides)
    if src.type != "file":
        options = {k: v for k, v in options.items() if k not in FILE_OPTIONS}
    return create_source(
        expand_env(src.uri), cfg.camera_id, mjpeg_backend=src.mjpeg_backend,
        open_timeout_s=src.open_timeout_s, read_timeout_s=src.stale_timeout_s, **options,
    )
