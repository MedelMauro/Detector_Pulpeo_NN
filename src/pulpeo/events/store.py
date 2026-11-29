"""Almacén de eventos de pulpeo: escritura, límite de espacio y revisión.

Cada evento se guarda como un clip más del conjunto de datos, con el mismo formato que
``pulpeo record``, dentro de ``<dir>/<cámara>/<AAAA-MM-DD>/``:

- ``<base>.mjpeg``: los JPEG de cada cuadro, concatenados;
- ``<base>.frames.csv``: la estampa de tiempo de cada cuadro (``t_rel_s``) y su posición;
- ``<base>.meta.json``: cámara, hora de inicio, tipo de evento, modelo, umbrales, la curva
  de probabilidad del modelo, la propuesta de etiquetas y la revisión;
- ``<base>.propuesta.csv``: las etiquetas que propone el modelo (mismo formato que las etiquetas);
- ``<base>.jpg``: miniatura del cuadro con mayor probabilidad de pulpeo;
- ``<base>.etiquetas.csv``: solo al revisarlo. Es lo que lee ``pulpeo dataset extract``,
  así que los eventos pendientes nunca entran al entrenamiento.

``<base>`` es ``<cámara>_<AAAAMMDD>_<hhmmss>_<tipo>`` en hora local.

El estado de un evento se deduce de sus etiquetas: sin ``.etiquetas.csv`` está *pendiente*;
con algún tramo de pulpeo, *aceptado*; sin pulpeo, *rechazado* (falsa alarma).
"""

from __future__ import annotations

import csv
import json
import logging
import queue
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from pulpeo import __version__
from pulpeo.dataset.labels import (
    HISTORY_DIR,
    LABELS_SUFFIX,
    labels_path_for,
    read_labels,
    write_clip_labels,
)
from pulpeo.detection.classes import QUALITY_CLASSES, STATE_CLASSES
from pulpeo.events.capture import CapturedEvent
from pulpeo.events.config import EventsConfig, save_events_config
from pulpeo.ingestion.recorder import CSV_COLUMNS, sidecar_paths

log = logging.getLogger(__name__)

VIDEO_EXT = ".mjpeg"
PROPOSAL_SUFFIX = ".propuesta.csv"
THUMB_WIDTH = 320
MIN_FREE_BYTES = 1024**3  # se deja de guardar si al disco le queda menos de 1 GB
STATUSES = ("pendiente", "aceptado", "rechazado")
SIDE_SUFFIXES = (VIDEO_EXT, ".frames.csv", ".meta.json", PROPOSAL_SUFFIX, ".jpg", LABELS_SUFFIX)


@dataclass(frozen=True)
class EventFilter:
    """Filtros del listado (panel lateral): todos opcionales y combinables."""

    status: str | None = None
    camera: str | None = None
    kinds: tuple[str, ...] = field(default_factory=tuple)  # vacío = todos los tipos
    p_min: float | None = None  # probabilidad máxima del evento, entre 0 y 1
    p_max: float | None = None
    since: str | None = None  # día local AAAA-MM-DD, inclusive
    until: str | None = None

    def match(self, item: dict, status: bool = True) -> bool:
        if status and self.status and item["status"] != self.status:
            return False
        if self.camera and item["camera_id"] != self.camera:
            return False
        if self.kinds and item["kind"] not in self.kinds:
            return False
        p = item["p_max"]
        if self.p_min is not None and (p is None or p < self.p_min):
            return False
        if self.p_max is not None and (p is None or p > self.p_max):
            return False
        day = item["day"]
        return not ((self.since and day < self.since) or (self.until and day > self.until))


@dataclass
class _Entry:
    """Resumen de un evento en disco (caché del listado)."""

    id: str
    mtime: float
    meta: dict


def _runs(times: list[float], probs: list[float | None], thr: float, dt: float,
          end: float) -> list[tuple[float, float]]:
    """Tramos donde la probabilidad supera ``thr``: [primera muestra, última + dt]."""
    out: list[list[float]] = []
    for t, p in zip(times, probs, strict=True):
        if p is None or p < thr:
            continue
        if out and t - out[-1][1] <= 1.5 * dt:
            out[-1][1] = t + dt
        else:
            out.append([t, t + dt])
    return [(max(a, 0.0), min(b, end)) for a, b in out if min(b, end) > max(a, 0.0)]


def _fill(pulpeo: list[tuple[float, float]], end: float, base: str = "rebose_normal"
          ) -> list[tuple[float, float, str]]:
    """Cubre todo el clip: los tramos de pulpeo y ``base`` en los huecos."""
    rows, t = [], 0.0
    for a, b in sorted(pulpeo):
        if a > t + 1e-3:
            rows.append((t, a, base))
        rows.append((a, b, "pulpeo"))
        t = b
    if end > t + 1e-3:
        rows.append((t, end, base))
    return rows


class EventStore:
    """Guarda los eventos en un hilo aparte y los administra para el panel."""

    def __init__(self, cfg: EventsConfig, cfg_path: Path | None = None) -> None:
        self._cfg = cfg
        self.cfg_path = cfg_path
        self._lock = threading.RLock()
        self._queue: queue.Queue[CapturedEvent | None] = queue.Queue(maxsize=32)
        self._thread: threading.Thread | None = None
        self._cache: dict[str, _Entry] = {}
        self._size: int | None = None
        self.discarded = 0
        self.deleted = 0
        self.warning: str | None = None
        self.last_saved: str | None = None

    # -- configuración ----------------------------------------------------------------------
    @property
    def cfg(self) -> EventsConfig:
        return self._cfg

    @property
    def root(self) -> Path:
        return Path(self._cfg.dir).resolve()

    def update_config(self, cfg: EventsConfig) -> EventsConfig:
        """Aplica una configuración nueva en caliente (la carpeta no se cambia desde el panel)."""
        cfg = cfg.model_copy(update={"dir": self._cfg.dir})
        if self.cfg_path is not None:
            save_events_config(cfg, self.cfg_path)
        with self._lock:
            self._cfg = cfg
            self.warning = None
        return cfg

    # -- ciclo de vida ----------------------------------------------------------------------
    def start(self) -> EventStore:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True, name="event-writer")
            self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=10)
            self._thread = None

    def submit(self, ev: CapturedEvent) -> None:
        """Encola un evento cerrado (lo llama la captura de cada cámara)."""
        try:
            self._queue.put_nowait(ev)
        except queue.Full:
            self.discarded += 1
            self.warning = "Cola de escritura llena: se descartó un evento (disco lento)"

    def _run(self) -> None:
        while True:
            ev = self._queue.get()
            try:
                if ev is None:
                    return
                self.write(ev)
            except Exception as exc:  # un error de disco no debe detener las cámaras
                log.exception("No se pudo guardar un evento de %s", ev.camera_id)
                self.discarded += 1
                self.warning = f"No se pudo guardar un evento: {exc}"
            finally:
                self._queue.task_done()

    # -- escritura --------------------------------------------------------------------------
    def write(self, ev: CapturedEvent) -> str | None:
        """Escribe el evento (respetando el límite de espacio). Devuelve su id, o None."""
        frames = ev.frames
        need = sum(len(f.jpeg) for f in frames) + 150 * len(frames) + 16 * 1024
        with self._lock:
            if not self._make_room(need):
                self.discarded += 1
                return None
        t0 = frames[0].t_ref
        rel = [f.t_ref - t0 for f in frames]
        dt = float(np.median(np.diff(rel))) if len(rel) > 1 else 0.1
        duration = rel[-1] + dt  # el último cuadro dura hasta el siguiente
        start_local = frames[0].t_wall.astimezone()
        folder = self.root / ev.camera_id / start_local.strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{ev.camera_id}_{start_local:%Y%m%d_%H%M%S}_{ev.kind}"
        base, n = folder / stem, 2
        while base.with_name(base.name + VIDEO_EXT).exists():
            base, n = folder / f"{stem}_{n}", n + 1
        video = base.with_name(base.name + VIDEO_EXT)
        csv_path, meta_path = sidecar_paths(video)

        # video y estampas de tiempo (mismo formato que ClipRecorder: lo lee FileSource)
        with open(video, "wb") as fv, open(csv_path, "w", newline="", encoding="utf-8") as fc:
            w = csv.writer(fc)
            w.writerow(CSV_COLUMNS)
            for i, f in enumerate(frames):
                off = fv.tell()
                fv.write(f.jpeg)
                w.writerow([i, f"{rel[i]:.6f}", f"{f.t_capture:.6f}",
                            f.t_wall.isoformat(timespec="milliseconds"),
                            "" if f.t_source_ms is None else f"{f.t_source_ms:.3f}",
                            "" if f.t_source_raw_ms is None else f"{f.t_source_raw_ms:.3f}",
                            int(f.ts_corrected), off, len(f.jpeg)])

        # curva del modelo y propuesta de etiquetas (en el tiempo del clip)
        samples = [s for s in ev.samples if t0 <= s.t_ref <= frames[-1].t_ref + dt]
        st = [s.t_ref - t0 for s in samples]
        sp = [s.p for s in samples]
        sdt = 1.0 / ev.sample_fps if ev.sample_fps else dt
        proposal = _runs(st, sp, ev.on_threshold, sdt, duration) if ev.on_threshold else []
        basis = "alarma"
        if not proposal and ev.uncertain_threshold is not None:
            proposal = _runs(st, sp, ev.uncertain_threshold, sdt, duration)
            basis = "dudoso"
        valid = [(t, p) for t, p in zip(st, sp, strict=True) if p is not None]
        t_peak, p_peak = max(valid, key=lambda x: x[1]) if valid else (ev.t_trigger - t0, None)
        rows = _fill(proposal, duration)
        meta = {
            "camera_id": ev.camera_id,
            "video": video.name,
            "format": "mjpeg",
            "frames": len(frames),
            "duration_s": round(duration, 3),
            "fps_measured": round((len(frames) - 1) / rel[-1], 2) if rel[-1] > 0 else None,
            "width": frames[0].width, "height": frames[0].height,
            "bytes": video.stat().st_size,
            "inicio_utc": frames[0].t_wall.astimezone(UTC).isoformat(timespec="milliseconds"),
            "fuente_tipo": ev.source_kind,
            "referencia_temporal": "frames.csv (t_rel_s)",
            "pulpeo_version": __version__,
            "evento": {
                "tipo": ev.kind,
                "disparo_s": round(ev.t_trigger - t0, 3),
                "marca_manual_s": None if ev.manual_t is None else round(ev.manual_t - t0, 3),
                "alarma": ev.alarm,
                "truncado": ev.truncated,
                "p_max": None if p_peak is None else round(p_peak, 4),
                "t_p_max_s": round(t_peak, 3),
                "modelo": ev.model,
                "umbrales": {"activacion": ev.on_threshold, "desactivacion": ev.off_threshold,
                             "dudoso": ev.uncertain_threshold},
                "pre_s": ev.pre_s, "post_s": ev.post_s,
            },
            "curva": [[round(t, 3), None if p is None else round(p, 4), int(s.alarm)]
                      for t, p, s in zip(st, sp, samples, strict=True)],
            "propuesta": {"base": basis if proposal else None,
                          "intervalos": [[round(a, 3), round(b, 3), c] for a, b, c in rows]},
            "revision": None,
        }
        meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        write_clip_labels(base.with_name(base.name + PROPOSAL_SUFFIX), video, ev.camera_id, [
            {"inicio": a, "fin": b, "clase": c, "etiquetador": "modelo",
             "notas": f"propuesta ({basis})" if c == "pulpeo" else ""} for a, b, c in rows])
        # miniatura: el cuadro más cercano al pico de probabilidad
        k = int(np.argmin([abs(r - t_peak) for r in rel]))
        img = cv2.imdecode(np.frombuffer(frames[k].jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            h = round(img.shape[0] * THUMB_WIDTH / img.shape[1])
            small = cv2.resize(img, (THUMB_WIDTH, h), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                base.with_name(base.name + ".jpg").write_bytes(buf.tobytes())
        eid = self._id(video)
        with self._lock:
            self._size = None
            self.last_saved = eid
        log.info("Evento guardado: %s (%d cuadros, %.1f s)", eid, len(frames), duration)
        return eid

    # -- espacio ----------------------------------------------------------------------------
    def size_bytes(self) -> int:
        with self._lock:
            if self._size is None:
                root = self.root
                self._size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) \
                    if root.is_dir() else 0
            return self._size

    def _make_room(self, need: int) -> bool:
        cfg = self._cfg
        root = self.root
        root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(root).free
        if free - need < MIN_FREE_BYTES:
            self.warning = (f"Queda poco espacio en el disco ({free / 1024**3:.1f} GB libres): "
                            "no se guardan eventos")
            return False
        if need > cfg.max_bytes:
            self.warning = "El evento es más grande que el espacio máximo configurado"
            return False
        used = self.size_bytes()
        if used + need <= cfg.max_bytes:
            return True
        if cfg.when_full == "detener":
            self.warning = (f"Carpeta de eventos llena ({used / 1024**3:.2f} de "
                            f"{cfg.max_size_gb:g} GB): se dejaron de guardar eventos")
            return False
        for e in sorted(self._entries(), key=lambda e: e.meta.get("inicio_utc", "")):
            if used + need <= cfg.max_bytes:
                break
            if cfg.protect_validated and self.status_of(e.id) != "pendiente":
                continue
            used -= self._delete_files(e.id)
            self.deleted += 1
        self._size = None
        if used + need > cfg.max_bytes:
            self.warning = ("Carpeta de eventos llena y los eventos que quedan ya están "
                            "revisados (protegidos): no se guardan eventos nuevos")
            return False
        return True

    # -- consulta ---------------------------------------------------------------------------
    def _id(self, video: Path) -> str:
        return video.resolve().relative_to(self.root).with_suffix("").as_posix()

    def video_path(self, eid: str) -> Path:
        """Ruta del video de un evento; ``KeyError`` si el id no es un evento de la carpeta."""
        root = self.root
        path = (root / f"{eid}{VIDEO_EXT}").resolve()
        if not path.is_relative_to(root) or HISTORY_DIR in path.relative_to(root).parts \
                or not path.is_file():
            raise KeyError(eid)
        return path

    def _entries(self) -> list[_Entry]:
        root = self.root
        if not root.is_dir():
            return []
        seen: dict[str, _Entry] = {}
        for meta_path in root.rglob("*.meta.json"):
            if HISTORY_DIR in meta_path.relative_to(root).parts:
                continue
            video = meta_path.with_name(meta_path.name.removesuffix(".meta.json") + VIDEO_EXT)
            if not video.is_file():
                continue
            eid = self._id(video)
            mtime = meta_path.stat().st_mtime
            old = self._cache.get(eid)
            if old is None or old.mtime != mtime:
                try:
                    old = _Entry(eid, mtime, json.loads(meta_path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue
            seen[eid] = old
        self._cache = seen
        return list(seen.values())

    def status_of(self, eid: str) -> str:
        csv_path = labels_path_for(self.root / f"{eid}{VIDEO_EXT}")
        if not csv_path.is_file():
            return "pendiente"
        ls = read_labels(csv_path)
        return "aceptado" if any(iv.label == "pulpeo" for iv in ls.intervals) else "rechazado"

    def _item(self, e: _Entry) -> dict:
        m, ev = e.meta, e.meta.get("evento", {})
        rev = m.get("revision") or {}
        parts = e.id.split("/")  # <cámara>/<AAAA-MM-DD>/<base>: el día es local
        day = parts[-2] if len(parts) >= 3 else (m.get("inicio_utc") or "")[:10]
        return {"id": e.id, "camera_id": m.get("camera_id"), "start_utc": m.get("inicio_utc"),
                "day": day,
                "duration_s": m.get("duration_s"), "kind": ev.get("tipo"),
                "p_max": ev.get("p_max"), "alarm": ev.get("alarma"),
                "truncated": ev.get("truncado"), "model": ev.get("modelo"),
                "status": self.status_of(e.id), "reviewer": rev.get("revisor"),
                "bytes": m.get("bytes")}

    def _items(self) -> list[dict]:
        with self._lock:
            return [self._item(e) for e in self._entries()]

    def list(self, status: str | None = None, camera: str | None = None,
             limit: int = 500, flt: EventFilter | None = None,
             sort: Literal["fecha", "puntaje"] = "fecha") -> list[dict]:
        """Eventos que cumplen los filtros: los más recientes (o de mayor puntaje) primero."""
        flt = flt or EventFilter()
        if status or camera:
            flt = EventFilter(**{**flt.__dict__, "status": status or flt.status,
                                 "camera": camera or flt.camera})
        items = [i for i in self._items() if flt.match(i)]
        items.sort(key=lambda i: i["start_utc"] or "", reverse=True)
        if sort == "puntaje":  # estable: a igual puntaje, el más reciente primero
            items.sort(key=lambda i: -1.0 if i["p_max"] is None else i["p_max"], reverse=True)
        return items[:limit]

    def counts(self, flt: EventFilter | None = None) -> dict:
        """Eventos por estado que cumplen los demás filtros (para las pestañas del panel)."""
        flt = flt or EventFilter()
        items = [i for i in self._items() if flt.match(i, status=False)]
        return {**{s: sum(i["status"] == s for i in items) for s in STATUSES},
                "total": len(items)}

    def summary(self) -> dict:
        with self._lock:
            items = [self._item(e) for e in self._entries()]
        counts = {s: sum(i["status"] == s for i in items) for s in STATUSES}
        used, cfg = self.size_bytes(), self._cfg
        pending_bytes = sum(i["bytes"] or 0 for i in items if i["status"] == "pendiente")
        return {"enabled": cfg.enabled, "counts": counts, "total": len(items),
                "cameras": sorted({i["camera_id"] for i in items if i["camera_id"]}),
                "days": sorted({i["day"] for i in items if i["day"]}),
                "pending_bytes": pending_bytes,
                "size_bytes": used, "max_bytes": cfg.max_bytes,
                "full": used >= cfg.max_bytes * 0.98, "when_full": cfg.when_full,
                "discarded": self.discarded, "deleted": self.deleted,
                "warning": self.warning, "last_saved": self.last_saved,
                "pending_writes": self._queue.qsize()}

    def detail(self, eid: str) -> dict:
        video = self.video_path(eid)
        csv_path, meta_path = sidecar_paths(video)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with open(csv_path, newline="", encoding="utf-8") as fh:
            times = [float(r["t_rel_s"]) for r in csv.DictReader(fh)]
        labels_csv = labels_path_for(video)
        labels = [] if not labels_csv.is_file() else [
            [round(iv.start_s, 3), round(iv.end_s, 3), iv.label]
            for iv in read_labels(labels_csv).intervals]
        return {**self._item(_Entry(eid, 0, meta)), "times": times,
                "event": meta.get("evento"), "curve": meta.get("curva", []),
                "proposal": meta.get("propuesta"), "labels": labels,
                "revision": meta.get("revision"), "width": meta.get("width"),
                "height": meta.get("height"), "source_kind": meta.get("fuente_tipo")}

    def frame(self, eid: str, i: int) -> bytes:
        video = self.video_path(eid)
        csv_path, _ = sidecar_paths(video)
        with open(csv_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not 0 <= i < len(rows):
            raise IndexError(i)
        with open(video, "rb") as fh:
            fh.seek(int(rows[i]["jpeg_offset"]))
            return fh.read(int(rows[i]["jpeg_bytes"]))

    def thumb(self, eid: str) -> Path:
        video = self.video_path(eid)
        path = video.with_suffix(".jpg")
        if not path.is_file():
            raise KeyError(eid)
        return path

    # -- revisión ---------------------------------------------------------------------------
    def review(self, eid: str, decision: str, reviewer: str, state: str = "rebose_normal",
               quality: list[str] | None = None) -> dict:
        """Aceptar (hubo pulpeo) o rechazar (falsa alarma) un evento: escribe sus etiquetas.

        - aceptar: los tramos de pulpeo que propuso el modelo; rebose normal en el resto;
        - rechazar: todo el clip con la clase de estado ``state`` (no pulpeo).

        ``quality`` agrega clases de calidad de imagen sobre todo el clip.
        """
        reviewer = reviewer.strip()
        if not reviewer:
            raise ValueError("Escriba sus iniciales (revisor) antes de revisar")
        quality = quality or []
        for q in quality:
            if q not in QUALITY_CLASSES:
                raise ValueError(f"Clase de calidad desconocida: {q}")
        video = self.video_path(eid)
        _, meta_path = sidecar_paths(video)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        end = float(meta["duration_s"])
        kind = meta.get("evento", {}).get("tipo")
        if decision == "aceptar":
            prop = [(a, b) for a, b, c in meta.get("propuesta", {}).get("intervalos", [])
                    if c == "pulpeo"]
            if not prop:
                raise ValueError("El modelo no propuso un tramo de pulpeo en este evento: "
                                 "márquelo con «Ajustar» (vista Etiquetado)")
            rows = _fill(prop, end)
            note = f"evento {kind}: aceptado; bordes propuestos por el modelo"
        elif decision == "rechazar":
            if state not in STATE_CLASSES or state == "pulpeo":
                raise ValueError(f"Clase de estado inválida para un rechazo: {state}")
            rows = [(0.0, end, state)]
            note = f"evento {kind}: rechazado (sin pulpeo)"
        else:
            raise ValueError(f"Decisión desconocida: {decision}")
        rows += [(0.0, end, q) for q in quality]
        csv_path = labels_path_for(video)
        self._backup(video, csv_path)
        write_clip_labels(csv_path, video, meta.get("camera_id") or "", [
            {"inicio": a, "fin": b, "clase": c, "etiquetador": reviewer, "notas": note}
            for a, b, c in rows])
        meta["revision"] = {"decision": decision, "revisor": reviewer,
                            "fecha_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                            "clase": "pulpeo" if decision == "aceptar" else state,
                            "calidad": quality}
        meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        return self._item(_Entry(eid, 0, meta))

    def reopen(self, eid: str) -> dict:
        """Vuelve un evento a *pendiente*: su CSV de etiquetas pasa al historial."""
        video = self.video_path(eid)
        csv_path = labels_path_for(video)
        self._backup(video, csv_path, move=True)
        _, meta_path = sidecar_paths(video)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["revision"] = None
        meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        return self._item(_Entry(eid, 0, meta))

    def delete(self, eid: str) -> int:
        self.video_path(eid)
        with self._lock:
            n = self._delete_files(eid)
            self._size = None
            return n

    def purge(self, scope: Literal["pendientes", "todos"]) -> dict:
        """Borrado masivo: los eventos sin etiquetar (*pendientes*) o todos.

        Con ``todos`` se borran también los revisados (datos de entrenamiento) y el historial de
        sus etiquetas. No se puede deshacer; el panel pide confirmación.
        """
        if scope not in ("pendientes", "todos"):
            raise ValueError(f"Alcance inválido: {scope}")
        with self._lock:
            n = freed = 0
            for e in self._entries():
                if scope == "todos" or self.status_of(e.id) == "pendiente":
                    freed += self._delete_files(e.id)
                    n += 1
            root = self.root
            hist = root / HISTORY_DIR
            if scope == "todos" and hist.is_dir():
                freed += sum(p.stat().st_size for p in hist.rglob("*") if p.is_file())
                shutil.rmtree(hist)
            if root.is_dir():  # carpetas de cámara y de día que quedaron vacías
                for d in sorted((d for d in root.rglob("*") if d.is_dir()),
                                key=lambda d: len(d.parts), reverse=True):
                    if not any(d.iterdir()):
                        d.rmdir()
            self._size = None
            self.warning = None
        log.info("Eventos borrados (%s): %d, %.1f MB", scope, n, freed / 1024**2)
        return {"deleted": n, "bytes": freed}

    def _delete_files(self, eid: str) -> int:
        base = self.root / eid
        freed = 0
        for suf in SIDE_SUFFIXES:
            p = base.with_name(base.name + suf)
            if p.is_file():
                freed += p.stat().st_size
                p.unlink()
        self._cache.pop(eid, None)
        return freed

    def _backup(self, video: Path, csv_path: Path, move: bool = False) -> None:
        if not csv_path.is_file():
            return
        dest = self.root / HISTORY_DIR / video.parent.relative_to(self.root)
        dest.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        stem = f"{csv_path.name.removesuffix(LABELS_SUFFIX)}_{stamp}"
        target, n = dest / f"{stem}{LABELS_SUFFIX}", 2
        while target.exists():  # el reloj de Windows avanza de a ~16 ms
            target, n = dest / f"{stem}_{n}{LABELS_SUFFIX}", n + 1
        if move:
            shutil.move(csv_path, target)
        else:
            shutil.copy2(csv_path, target)


def wait_idle(store: EventStore, timeout: float = 5.0) -> None:
    """Espera a que se escriban los eventos encolados (para pruebas y scripts)."""
    t_end = time.monotonic() + timeout
    while store._queue.unfinished_tasks and time.monotonic() < t_end:
        time.sleep(0.02)
