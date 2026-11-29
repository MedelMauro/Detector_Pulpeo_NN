"""Puerto común de las fuentes de video."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pulpeo.core.frame import Frame


class SourceState(StrEnum):
    """Estados de una fuente."""

    CONNECTING = "CONECTANDO"
    STREAMING = "TRANSMITIENDO"
    RECONNECTING = "RECONECTANDO"
    ENDED = "FINALIZADO"
    STOPPED = "DETENIDO"


class SourceError(RuntimeError):
    """La fuente no se pudo abrir o leer."""


@dataclass(frozen=True, slots=True)
class SourceInfo:
    kind: str  # "file" | "rtsp" | "mjpeg"
    uri: str  # sin credenciales
    width: int
    height: int
    nominal_fps: float | None
    frame_count: int | None = None
    codec: str | None = None


@runtime_checkable
class VideoSource(Protocol):
    camera_id: str
    kind: str  # "file" | "rtsp" | "mjpeg"; disponible antes de open()

    def open(self) -> None: ...

    def read(self) -> Frame | None:
        """Entrega el siguiente cuadro, o ``None`` si la fuente terminó."""
        ...

    def close(self) -> None: ...

    @property
    def info(self) -> SourceInfo: ...

    @property
    def state(self) -> SourceState: ...
