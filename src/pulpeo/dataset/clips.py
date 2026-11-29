"""Índice de un clip para etiquetarlo: tiempos reales, cuadros reducidos y miniaturas.

Para etiquetar hace falta saltar a cualquier cuadro y ver una tira de miniaturas de todo el
clip. Buscar un cuadro dentro de un MP4 por su número no es exacto (y en clips con PTS
defectuosos, como L9_C1, puede caer en otro cuadro), así que el clip se recorre una vez y
se guarda en caché:

- ``times``: el tiempo de cada cuadro desde el inicio del clip, calculado igual que en la
  extracción del conjunto de datos (:func:`open_clip`). Así, un intervalo marcado en la vista
  de etiquetado selecciona exactamente los mismos cuadros al extraer;
- ``proxy.mjpeg``: cada cuadro reducido a ``proxy_width`` px en JPEG, con sus posiciones en el
  archivo: ir al cuadro *i* es leer unos bytes, sin decodificar video;
- ``thumbs.mjpeg``: una miniatura cada ``thumb_step_s`` segundos, para la tira.

La caché se identifica por el contenido del archivo (tamaño, fecha de modificación y huella
del primer MB), no por su ruta: al renombrar el clip etiquetado no hay que volver a indexarlo.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import cv2

from pulpeo.detection.temporal import TimeSampler
from pulpeo.ingestion.factory import create_source

INDEX_VERSION = 1
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv", ".mov", ".mjpeg", ".mjpg")
THUMB_WIDTH = 160


def open_clip(clip: Path, camera_id: str | None = None):
    """Fuente de un clip con las marcas de tiempo que usan la extracción y el etiquetado.

    ``.frames.csv`` si existe (tiempo real de captura); si no, el PTS saneado.
    """
    return create_source(str(clip), camera_id, pacing="asfast", loop=False,
                         timestamp_mode="sanitized")


def content_key(clip: Path) -> str:
    """Huella del contenido: no cambia al mover o renombrar el archivo en el mismo disco."""
    st = clip.stat()
    h = hashlib.sha1()
    with open(clip, "rb") as fh:
        h.update(fh.read(1 << 20))
    h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:20]


@dataclass
class ClipIndex:
    folder: Path
    times: list[float]  # [s] desde el primer cuadro
    width: int
    height: int
    proxy_size: tuple[int, int]
    offsets: list[tuple[int, int]]  # (posición, largo) de cada cuadro en proxy.mjpeg
    thumb_step_s: float
    thumb_times: list[float]
    thumb_offsets: list[tuple[int, int]]
    key: str

    @property
    def duration_s(self) -> float:
        """Duración: último instante más un período típico (el último cuadro también dura)."""
        if not self.times:
            return 0.0
        diffs = [b - a for a, b in zip(self.times, self.times[1:], strict=False) if b > a]
        return self.times[-1] + (median(diffs) if diffs else 0.1)

    def frame_jpeg(self, i: int) -> bytes:
        return _read(self.folder / "proxy.mjpeg", self.offsets[i])

    def thumb_jpeg(self, k: int) -> bytes:
        return _read(self.folder / "thumbs.mjpeg", self.thumb_offsets[k])

    def summary(self) -> dict:
        diffs = [b - a for a, b in zip(self.times, self.times[1:], strict=False) if b > a]
        return {
            "key": self.key,
            "frames": len(self.times),
            "times": [round(t, 4) for t in self.times],
            "duration_s": round(self.duration_s, 4),
            "width": self.width,
            "height": self.height,
            "proxy_size": list(self.proxy_size),
            "fps_median": round(1 / median(diffs), 2) if diffs else None,
            "thumb_step_s": self.thumb_step_s,
            "thumb_times": [round(t, 3) for t in self.thumb_times],
        }

    @classmethod
    def load(cls, folder: Path) -> ClipIndex | None:
        path = folder / "index.json"
        if not path.is_file():
            return None
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("version") != INDEX_VERSION:
            return None
        return cls(folder, d["times"], d["width"], d["height"], tuple(d["proxy_size"]),
                   [tuple(o) for o in d["offsets"]], d["thumb_step_s"], d["thumb_times"],
                   [tuple(o) for o in d["thumb_offsets"]], d["key"])


def _read(path: Path, span: tuple[int, int]) -> bytes:
    with open(path, "rb") as fh:
        fh.seek(span[0])
        return fh.read(span[1])


def _resize(img, width: int):
    h, w = img.shape[:2]
    if w <= width:
        return img
    return cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def build_index(clip: Path, folder: Path, key: str, proxy_width: int = 960,
                thumb_step_s: float = 1.0, quality: int = 75,
                progress: Callable[[float], None] | None = None,
                cancelled: Callable[[], bool] | None = None) -> ClipIndex:
    """Recorre el clip una vez y escribe la caché en ``folder`` (de forma atómica)."""
    tmp = folder.with_name(folder.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    source = open_clip(clip)
    source.open()
    total = source.info.frame_count or 0
    times: list[float] = []
    offsets: list[tuple[int, int]] = []
    thumb_times: list[float] = []
    thumb_offsets: list[tuple[int, int]] = []
    sampler = TimeSampler(1.0 / thumb_step_s)
    t0 = None
    proxy_size = (0, 0)
    width = height = 0
    params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    try:
        with open(tmp / "proxy.mjpeg", "wb") as fp, open(tmp / "thumbs.mjpeg", "wb") as ft:
            while (frame := source.read()) is not None:
                if cancelled and cancelled():
                    raise InterruptedError("Indexación cancelada")
                if t0 is None:
                    t0 = frame.t_ref
                    width, height = frame.width, frame.height
                t = frame.t_ref - t0
                small = _resize(frame.image, proxy_width)
                proxy_size = (small.shape[1], small.shape[0])
                data = cv2.imencode(".jpg", small, params)[1].tobytes()
                offsets.append((fp.tell(), len(data)))
                fp.write(data)
                times.append(t)
                if sampler.accept(frame.t_ref):
                    th = cv2.imencode(".jpg", _resize(small, THUMB_WIDTH),
                                      [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
                    thumb_offsets.append((ft.tell(), len(th)))
                    ft.write(th)
                    thumb_times.append(t)
                if progress and total and len(times) % 25 == 0:
                    progress(min(len(times) / total, 0.99))
    except BaseException:
        source.close()
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    source.close()
    if not times:
        shutil.rmtree(tmp, ignore_errors=True)
        raise ValueError(f"No se pudo leer ningún cuadro de {clip.name}")
    index = {
        "version": INDEX_VERSION, "key": key, "clip": clip.name, "times": times,
        "width": width, "height": height, "proxy_size": list(proxy_size), "offsets": offsets,
        "thumb_step_s": thumb_step_s, "thumb_times": thumb_times,
        "thumb_offsets": thumb_offsets,
    }
    (tmp / "index.json").write_text(json.dumps(index), encoding="utf-8")
    if folder.exists():
        shutil.rmtree(folder)
    tmp.rename(folder)
    if progress:
        progress(1.0)
    loaded = ClipIndex.load(folder)
    assert loaded is not None
    return loaded


def nearest_index(times: list[float], t: float) -> int:
    """Índice del último cuadro con tiempo ≤ ``t`` (búsqueda binaria)."""
    lo, hi = 0, len(times) - 1
    if t <= times[0]:
        return 0
    while lo < hi:
        mid = math.ceil((lo + hi) / 2)
        if times[mid] <= t:
            lo = mid
        else:
            hi = mid - 1
    return lo
