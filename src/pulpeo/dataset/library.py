"""Biblioteca de clips para la vista de etiquetado.

- Lista los videos de ``clips_dir`` y marca como etiquetados los que tienen intervalos.
- Indexa cada clip en un hilo de fondo, uno a la vez (:mod:`.clips`).
- Lee y guarda las etiquetas de un clip en un archivo con el mismo nombre del video y
  extensión ``.etiquetas.csv``, en la misma carpeta (``clip.mp4`` → ``clip.etiquetas.csv``).
  No hace falta elegir una cámara.
- Al guardar etiquetas de un video pendiente (raíz de ``data/``), el video y sus archivos
  asociados pasan a ``data/etiquetados/``; si se borran todas sus etiquetas, vuelve a la raíz.
  Los eventos (``data/eventos``) y los videos
  ya repartidos (``data/particiones``) no se mueven, ni los que una cámara de archivo usa
  como fuente.
- Cada clip informa su grupo (``pendiente``, ``etiquetado`` o ``evento``) para el selector del
  panel izquierdo.
- Antes de reemplazar un CSV de etiquetas se guarda una copia en ``<clips_dir>/_historial/``.
"""

from __future__ import annotations

import logging
import queue
import shutil
import threading
from collections import OrderedDict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pulpeo.core.settings import LabelingConfig
from pulpeo.dataset.clips import VIDEO_EXTENSIONS, ClipIndex, build_index, content_key
from pulpeo.dataset.extract import clip_info
from pulpeo.dataset.labels import (
    HISTORY_DIR,
    LABELS_SUFFIX,
    excluded,
    labels_path_for,
    read_labels,
    validate,
    write_clip_labels,
)
from pulpeo.dataset.layout import (
    LABELED_DIR,
    file_sources,
    location,
    move_video,
    partition_of_folder,
)
from pulpeo.dataset.naming import condition_tag
from pulpeo.detection.classes import family

log = logging.getLogger(__name__)


class ClipLibrary:
    def __init__(self, cfg: LabelingConfig, root: str | Path | None = None,
                 cameras_dir: str | Path | None = None,
                 in_use: Callable[[], set[Path]] | None = None) -> None:
        root = Path(root) if root is not None else Path.cwd()
        self.cfg = cfg
        # Videos que una cámara de archivo reproduce: no se mueven (en Windows estarían
        # bloqueados y, además, la cámara perdería su fuente).
        self._in_use = in_use or ((lambda: file_sources(Path(cameras_dir)))
                                  if cameras_dir is not None else (lambda: set()))
        self.clips_dir = (root / cfg.clips_dir).resolve()
        self.cache_dir = (root / cfg.cache_dir).resolve()
        self.history_dir = self.clips_dir / HISTORY_DIR
        self._keys: dict[tuple[str, int, int], str] = {}
        self._jobs: dict[str, dict] = {}
        self._indexes: OrderedDict[str, ClipIndex] = OrderedDict()
        self._queue: queue.Queue[tuple[str, Path]] = queue.Queue()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None

    # -- rutas ---------------------------------------------------------------------------
    def clip_id(self, path: Path) -> str:
        return path.resolve().relative_to(self.clips_dir).as_posix()

    def resolve(self, clip_id: str) -> Path:
        """Ruta de un clip por su identificador; ``KeyError`` si no es un clip de la carpeta."""
        path = (self.clips_dir / clip_id).resolve()
        if not path.is_relative_to(self.clips_dir) or path.is_relative_to(self.cache_dir) \
                or path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
            raise KeyError(clip_id)
        return path

    def key(self, path: Path) -> str:
        st = path.stat()
        memo = (str(path.resolve()), st.st_size, st.st_mtime_ns)
        with self._lock:
            if memo not in self._keys:
                self._keys[memo] = content_key(path)
            return self._keys[memo]

    def _skip(self, path: Path) -> bool:
        return path.is_relative_to(self.cache_dir) or \
            excluded(path.relative_to(self.clips_dir).parts)

    # -- listado -------------------------------------------------------------------------
    def list_clips(self) -> list[dict]:
        if not self.clips_dir.is_dir():
            return []
        videos = sorted(p for p in self.clips_dir.rglob("*")
                        if p.suffix.lower() in VIDEO_EXTENSIONS and p.is_file()
                        and not self._skip(p))
        return [self._describe(p) for p in videos]

    def _describe(self, p: Path) -> dict:
        csv_path = labels_path_for(p)
        labels: list[str] = []
        if csv_path.is_file():
            labels = [iv.label for iv in read_labels(csv_path).intervals]
        info = clip_info(p)
        key = self.key(p)
        loc = location(p, self.clips_dir)
        group = "evento" if loc == "evento" else "etiquetado" if labels else "pendiente"
        return {
            "id": self.clip_id(p),
            "name": p.name,
            "folder": p.parent.relative_to(self.clips_dir).as_posix(),
            "size_mb": round(p.stat().st_size / 1e6, 1),
            "labeled": bool(labels),
            "labels_file": csv_path.name if csv_path.is_file() else None,
            "camera_id": info.camera_id or info.name_camera,
            "start": None if info.start is None else info.start.isoformat(timespec="seconds"),
            "intervals": len(labels),
            "tag": condition_tag(labels) if labels else None,
            "key": key,
            "status": self.status(p, key),
            "group": group,
            "location": loc,
            "partition": partition_of_folder(p, self.clips_dir),
        }

    # -- índice --------------------------------------------------------------------------
    def status(self, path: Path, key: str | None = None) -> dict:
        key = key or self.key(path)
        with self._lock:
            job = self._jobs.get(key)
            if job and job["state"] != "listo":
                return dict(job)
            if key in self._indexes or (self.cache_dir / key / "index.json").is_file():
                return {"state": "listo", "progress": 1.0, "message": ""}
        return {"state": "sin_indice", "progress": 0.0, "message": ""}

    def request_index(self, path: Path) -> dict:
        key = self.key(path)
        st = self.status(path, key)
        if st["state"] in ("listo", "en_cola", "procesando"):
            return st
        with self._lock:
            self._jobs[key] = {"state": "en_cola", "progress": 0.0, "message": ""}
            self._queue.put((key, path))
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run, daemon=True,
                                                name="indexacion-clips")
                self._worker.start()
        return self.status(path, key)

    def get_index(self, path: Path) -> ClipIndex | None:
        key = self.key(path)
        with self._lock:
            if key in self._indexes:
                self._indexes.move_to_end(key)
                return self._indexes[key]
        idx = ClipIndex.load(self.cache_dir / key)
        if idx is not None:
            with self._lock:
                self._indexes[key] = idx
                while len(self._indexes) > 6:
                    self._indexes.popitem(last=False)
        return idx

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                key, path = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            job = self._jobs[key]
            job.update(state="procesando", progress=0.0)
            try:
                idx = build_index(path, self.cache_dir / key, key, self.cfg.proxy_width,
                                  self.cfg.thumb_step_s,
                                  progress=lambda p, j=job: j.__setitem__("progress", p),
                                  cancelled=self._stop.is_set)
                with self._lock:
                    self._indexes[key] = idx
                job.update(state="listo", progress=1.0)
            except Exception as exc:  # un clip ilegible no debe detener la cola
                log.warning("No se pudo indexar %s: %s", path.name, exc)
                job.update(state="error", message=str(exc))

    def stop(self) -> None:
        self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout=3)

    # -- etiquetas -----------------------------------------------------------------------
    def labels(self, path: Path) -> dict:
        csv_path = labels_path_for(path)
        rows = []
        if csv_path.is_file():
            target = path.resolve()
            for iv in read_labels(csv_path).intervals:
                if iv.clip == target:
                    rows.append({"inicio": iv.start_s, "fin": iv.end_s, "clase": iv.label,
                                 "etiquetador": iv.labeler, "revisor": iv.reviewer,
                                 "notas": iv.notes})
        return {"clip": self.clip_id(path), "intervals": rows,
                "csv": csv_path.name if csv_path.is_file() else None}

    def save(self, path: Path, intervals: list[dict]) -> dict:
        """Escribe ``<video>.etiquetas.csv`` junto al video (con copia de la versión anterior)."""
        for r in intervals:
            family(r["clase"])  # ValueError si la clase no existe
        csv_path = labels_path_for(path)
        if csv_path.is_file():
            self._backup(path, csv_path)
        # La cámara no se pide: se anota la del .meta.json si el clip la trae (o se deja vacía).
        write_clip_labels(csv_path, path, clip_info(path).camera_id or "", intervals)
        ls = read_labels(csv_path)
        idx = self.get_index(path)
        validate(ls, {path.resolve(): idx.duration_s} if idx else None)
        old_id = self.clip_id(path)
        path, note = self._relocate(path, bool(intervals))
        return {"clip": self.clip_id(path), "previous": old_id,
                "moved": self.clip_id(path) != old_id, "note": note,
                "csv": csv_path.name, "intervals": len(intervals),
                "issues": [str(i) for i in ls.issues]}

    def _relocate(self, path: Path, labeled: bool) -> tuple[Path, str | None]:
        """Pendiente etiquetado → ``etiquetados/``; etiquetado sin etiquetas → raíz."""
        loc = location(path, self.clips_dir)
        if labeled and loc == "raiz":
            dest = self.clips_dir / LABELED_DIR
        elif not labeled and loc == "etiquetados":
            dest = self.clips_dir
        else:
            return path, None
        if path.resolve() in self._in_use():
            return path, ("El video no se movió a etiquetados: lo usa una cámara de archivo "
                          "como fuente.")
        try:
            return move_video(path, dest), None
        except OSError as exc:
            log.warning("No se pudo mover %s: %s", path.name, exc)
            return path, f"El video no se movió ({exc}); las etiquetas sí se guardaron."

    def _backup(self, video: Path, csv_file: Path) -> None:
        """Copia el CSV anterior a ``_historial/``, conservando la carpeta relativa del video."""
        rel = video.parent.relative_to(self.clips_dir)
        dest = self.history_dir / rel
        dest.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        shutil.copy2(csv_file, dest / f"{csv_file.name.removesuffix(LABELS_SUFFIX)}_{stamp}"
                                      f"{LABELS_SUFFIX}")
