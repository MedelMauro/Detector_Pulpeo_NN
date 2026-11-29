"""Grabación de clips para el conjunto de datos.

Cada clip se guarda como tres archivos con el mismo nombre base:

- ``<base>.mjpeg``: los JPEG originales concatenados, sin recomprimir (fuentes MJPEG),
  o ``<base>.mp4``: video recodificado (fuentes sin JPEG original, p. ej. RTSP H.264).
- ``<base>.frames.csv``: una fila por cuadro con sus marcas de tiempo reales y, en ``mjpeg``,
  la posición y el largo de cada JPEG dentro del archivo.
- ``<base>.meta.json``: cámara, fuente, formato, resolución, duración, FPS medido, etc.

El ``.frames.csv`` es la referencia temporal del clip: al reproducirlo, ``FileSource`` usa
esas marcas en lugar de los PTS del contenedor (que pueden venir defectuosos).
"""

from __future__ import annotations

import csv
import json
from collections import deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import cv2

from pulpeo import __version__
from pulpeo.core.frame import Frame
from pulpeo.ingestion.base import SourceInfo

ClipFormat = Literal["auto", "mjpeg", "mp4"]
CSV_COLUMNS = [
    "seq", "t_rel_s", "t_capture_s", "t_wall_utc", "t_source_ms", "t_source_raw_ms",
    "ts_corrected", "jpeg_offset", "jpeg_bytes",
]


def sidecar_paths(video: Path) -> tuple[Path, Path]:
    """Rutas del ``.frames.csv`` y del ``.meta.json`` asociados a un video."""
    base = video.with_suffix("")
    return base.with_name(base.name + ".frames.csv"), base.with_name(base.name + ".meta.json")


@dataclass(frozen=True)
class ClipInfo:
    camera_id: str
    video: str
    frames_csv: str
    meta_json: str
    format: str
    frames: int
    duration_s: float
    fps_measured: float | None
    width: int
    height: int
    bytes: int


class ClipRecorder:
    """Graba un clip cuadro a cuadro.

    ``fmt="auto"`` elige ``mjpeg`` si el primer cuadro trae su JPEG original y ``mp4`` si no.
    El nombre del clip usa la hora UTC de inicio: ``<cámara>_<AAAAMMDDThhmmssZ>``, dentro de
    ``<out_dir>/<cámara>/<AAAA-MM-DD>/``.
    """

    def __init__(
        self,
        out_dir: str | Path,
        camera_id: str,
        *,
        fmt: ClipFormat = "auto",
        source_info: SourceInfo | None = None,
        mp4_fps: float = 10.0,
        extra_meta: dict | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.camera_id = camera_id
        self.fmt = fmt
        self.source_info = source_info
        self.mp4_fps = mp4_fps
        self.extra_meta = extra_meta or {}
        self._video_path: Path | None = None
        self._mjpeg = None
        self._writer: cv2.VideoWriter | None = None
        self._csv_file = None
        self._csv: csv.writer | None = None
        self._t0: float | None = None
        self._t_last: float | None = None
        self._start_wall: datetime | None = None
        self._size: tuple[int, int] | None = None
        self._frames = 0
        self._chosen: str | None = None
        self.info: ClipInfo | None = None

    # -- escritura -----------------------------------------------------------------------
    def write(self, frame: Frame) -> None:
        if self._chosen is None:
            self._start(frame)
        h, w = frame.image.shape[:2]
        if (w, h) != self._size:
            raise ValueError(f"Cambio de resolución durante la grabación: {(w, h)} != {self._size}")
        offset = length = ""
        if self._chosen == "mjpeg":
            if frame.jpeg is None:
                raise ValueError("Formato mjpeg: el cuadro no trae su JPEG original")
            offset, length = self._mjpeg.tell(), len(frame.jpeg)
            self._mjpeg.write(frame.jpeg)
        else:
            self._writer.write(frame.image)

        t_rel = frame.t_ref - self._t0
        self._csv.writerow([
            self._frames, f"{t_rel:.6f}", f"{frame.t_capture:.6f}",
            frame.t_wall.isoformat(timespec="milliseconds"),
            "" if frame.t_source_ms is None else f"{frame.t_source_ms:.3f}",
            "" if frame.t_source_raw_ms is None else f"{frame.t_source_raw_ms:.3f}",
            int(frame.ts_corrected), offset, length,
        ])
        self._t_last = frame.t_ref
        self._frames += 1

    def _start(self, frame: Frame) -> None:
        self._chosen = ("mjpeg" if frame.jpeg is not None else "mp4") if self.fmt == "auto" \
            else self.fmt
        self._start_wall = frame.t_wall
        stamp = frame.t_wall.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
        day = frame.t_wall.astimezone(UTC).strftime("%Y-%m-%d")
        folder = self.out_dir / self.camera_id / day
        folder.mkdir(parents=True, exist_ok=True)
        ext = ".mjpeg" if self._chosen == "mjpeg" else ".mp4"
        self._video_path = folder / f"{self.camera_id}_{stamp}{ext}"
        h, w = frame.image.shape[:2]
        self._size = (w, h)
        if self._chosen == "mjpeg":
            self._mjpeg = open(self._video_path, "wb")  # noqa: SIM115 (se cierra en close)
        else:
            # El FPS del contenedor es solo nominal: el tiempo real está en .frames.csv.
            self._writer = cv2.VideoWriter(
                str(self._video_path), cv2.VideoWriter_fourcc(*"mp4v"), self.mp4_fps, (w, h)
            )
            if not self._writer.isOpened():
                raise OSError(f"No se pudo crear {self._video_path}")
        csv_path, _ = sidecar_paths(self._video_path)
        self._csv_file = open(csv_path, "w", newline="", encoding="utf-8")  # noqa: SIM115
        self._csv = csv.writer(self._csv_file)
        self._csv.writerow(CSV_COLUMNS)
        self._t0 = frame.t_ref

    # -- cierre --------------------------------------------------------------------------
    def close(self) -> ClipInfo | None:
        if self._chosen is None:
            return None  # no se recibió ningún cuadro
        if self._mjpeg is not None:
            self._mjpeg.close()
        if self._writer is not None:
            self._writer.release()
        self._csv_file.close()

        duration = (self._t_last - self._t0) if self._frames > 1 else 0.0
        fps = (self._frames - 1) / duration if duration > 0 else None
        csv_path, meta_path = sidecar_paths(self._video_path)
        w, h = self._size
        self.info = ClipInfo(
            camera_id=self.camera_id, video=str(self._video_path), frames_csv=str(csv_path),
            meta_json=str(meta_path), format=self._chosen, frames=self._frames,
            duration_s=duration, fps_measured=fps, width=w, height=h,
            bytes=self._video_path.stat().st_size,
        )
        meta = {
            **asdict(self.info),
            "inicio_utc": self._start_wall.isoformat(timespec="milliseconds"),
            "fuente": asdict(self.source_info) if self.source_info else None,
            "recomprimido": self._chosen == "mp4",
            "fps_contenedor_nominal": self.mp4_fps if self._chosen == "mp4" else None,
            "referencia_temporal": "frames.csv (t_rel_s)",
            "pulpeo_version": __version__,
            **self.extra_meta,
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.info

    def __enter__(self) -> ClipRecorder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class FrameRingBuffer:
    """Guarda los cuadros de los últimos ``seconds`` segundos (según ``t_ref``).

    Base de la grabación por evento (E7/E9): al activarse una alarma se vuelcan los
    segundos previos al grabador y luego se siguen grabando los posteriores.
    """

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self._frames: deque[Frame] = deque()

    def append(self, frame: Frame) -> None:
        self._frames.append(frame)
        while self._frames and frame.t_ref - self._frames[0].t_ref > self.seconds:
            self._frames.popleft()

    def __len__(self) -> int:
        return len(self._frames)

    def drain(self) -> list[Frame]:
        """Entrega los cuadros guardados (del más antiguo al más reciente) y vacía el buffer."""
        frames = list(self._frames)
        self._frames.clear()
        return frames
