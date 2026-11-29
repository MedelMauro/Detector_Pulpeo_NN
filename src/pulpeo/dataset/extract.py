"""Extracción de cuadros etiquetados desde los clips.

Para cada clip con intervalos se recorre el video una vez, se muestrean cuadros por tiempo
(``TimeSampler``, igual que en la inferencia) y cada cuadro aceptado se recorta a la ROI de la
cámara (``crop_roi``, igual que en la inferencia) y se guarda con las etiquetas vigentes en su
instante. El resultado es una carpeta autocontenida::

    data/dataset/<nombre>/
      frames/<clip>/<clip>_<t_ms>.jpg   recortes de 224×224
      manifest.csv                      una fila por recorte: archivo, clip, cámara, t, etiquetas
      extract.json                      parámetros, huella del CSV de etiquetas y conteos

Los cuadros sin estado ni calidad (fuera de todo intervalo) y los inciertos no se guardan.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2

from pulpeo.core.config import CalibrationConfig, load_camera_config
from pulpeo.dataset.clips import open_clip
from pulpeo.dataset.labels import Interval, LabelSet, labels_at
from pulpeo.dataset.naming import parse_clip_name
from pulpeo.detection.preprocess import INPUT_SIZE, crop_roi
from pulpeo.detection.temporal import TimeSampler
from pulpeo.ingestion.recorder import sidecar_paths

log = logging.getLogger(__name__)

MANIFEST_COLUMNS = ("archivo", "clip", "camara", "fecha", "hora", "t_s", "estado",
                    "calidad", "linea_etiqueta")


@dataclass(frozen=True, slots=True)
class ClipInfo:
    """Lo que se sabe de un clip sin abrir el video.

    ``start`` es el inicio de la grabación: con zona UTC si viene del ``.meta.json`` (o de un
    nombre ``…T080000Z``); sin zona (hora local del grabador) si viene de un nombre como
    ``C1_20261123_231249_clip001``. ``camera_id`` viene del ``.meta.json``; ``name_camera``,
    del prefijo del nombre.
    """

    start: datetime | None
    camera_id: str | None = None
    name_camera: str | None = None


def clip_info(clip: Path) -> ClipInfo:
    """Inicio y cámara del clip: de su ``.meta.json`` (``pulpeo record``) o de su nombre."""
    start, camera = None, None
    _, meta_path = sidecar_paths(clip)
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            camera = meta.get("camera_id") or None
            start = datetime.fromisoformat(meta["inicio_utc"]).astimezone(UTC)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("%s: .meta.json incompleto (%s)", clip.name, exc)
    by_name = parse_clip_name(clip.with_suffix("").name)
    if start is None and by_name is not None:
        start = by_name.start
    return ClipInfo(start, camera, by_name.camera_id if by_name else None)


def clip_duration(clip: Path) -> float | None:
    """Duración del clip [s]: del ``.frames.csv`` si existe; si no, la del contenedor."""
    csv_path, _ = sidecar_paths(clip)
    if csv_path.is_file():
        last = None
        with open(csv_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                last = row.get("t_rel_s")
        return None if last in (None, "") else float(last)
    cap = cv2.VideoCapture(str(clip))
    try:
        n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    return n / fps if n > 0 and fps > 0 else None


def roi_for(calib: CalibrationConfig | None, size: tuple[int, int]) -> list | None:
    """ROI de la calibración, reescalada si el clip tiene otra resolución (misma proporción)."""
    if calib is None or len(calib.roi_polygon) < 3:
        return None
    if calib.image_size is None or tuple(calib.image_size) == tuple(size):
        return [list(p) for p in calib.roi_polygon]
    cw, ch = calib.image_size
    w, h = size
    if abs(cw / ch - w / h) > 0.01:
        raise ValueError(f"La calibración es de {cw}×{ch} y el clip de {w}×{h}: proporciones "
                         "distintas, recalibre la cámara con la resolución del clip")
    k = w / cw
    return [[x * k, y * k] for x, y in calib.roi_polygon]


def labels_sha256(labels: LabelSet) -> str:
    """Huella de todos los CSV de etiquetas leídos (nombre y contenido, en orden)."""
    h = hashlib.sha256()
    for f in sorted(labels.files):
        h.update(f.name.encode("utf-8"))
        h.update(f.read_bytes())
    return h.hexdigest()


def clip_camera(clip: Path, ivs: list[Interval], default: str | None = None) -> str:
    """Cámara de un clip, para buscar su ROI y agrupar la partición.

    Orden: la del CSV, la del ``.meta.json``, la del prefijo del nombre (``C1_2026…``) y, por
    último, ``default`` (``--camera``). Al etiquetar no se pide la cámara.
    """
    info = clip_info(clip)
    return next((iv.camera_id for iv in ivs if iv.camera_id), None) \
        or info.camera_id or info.name_camera or default or ""


def extract(labels: LabelSet, out_dir: str | Path, cameras_dir: str | Path = "config/cameras",
            sample_fps: float = 2.0, size: int = INPUT_SIZE, guard_s: float = 1.0,
            jpeg_quality: int = 95, default_camera: str | None = None,
            progress: Callable[[str], None] | None = None,
            roi_cameras: dict[str, str] | None = None) -> dict:
    """Extrae los recortes etiquetados de todos los clips de ``labels``; devuelve un resumen.

    ``roi_cameras`` (``{"cam1": "C1"}``) toma la ROI de otra cámara configurada para los clips
    de una cámara sin YAML propio (mismo montaje óptico); la cámara del clip no cambia.
    """
    roi_cameras = roi_cameras or {}
    if labels.errors:
        raise ValueError(f"El archivo de etiquetas tiene {len(labels.errors)} errores: "
                         "corríjalos antes de extraer (pulpeo dataset validate)")
    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    counts: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    clips_meta: dict[str, dict] = {}
    for clip, ivs in sorted(labels.by_clip().items()):
        camera_id = clip_camera(clip, ivs, default_camera)
        cam_yaml = Path(cameras_dir) / f"{roi_cameras.get(camera_id, camera_id)}.yaml"
        calib = load_camera_config(cam_yaml, expand=False).calibration \
            if camera_id and cam_yaml.is_file() else None
        if not camera_id:
            log.warning("%s: cámara desconocida (use --camera): se usa el cuadrado central",
                        clip.name)
        elif calib is None or len(calib.roi_polygon) < 3:
            log.warning("Cámara %s sin ROI calibrada: se usa el cuadrado central", camera_id)
        if progress:
            progress(f"{clip.name} ({camera_id or 'cámara desconocida'}, {len(ivs)} intervalos)")
        clip_rows, roi = _extract_clip(clip, camera_id, ivs, calib, frames_dir, sample_fps,
                                       size, guard_s, jpeg_quality, counts, skipped)
        rows += clip_rows
        # Se guarda la ROI efectivamente usada: el entrenamiento del modelo temporal y la
        # evaluación recorren después el video completo con exactamente el mismo recorte.
        clips_meta[clip.name] = {"ruta": str(clip), "camara": camera_id,
                                 "roi": None if roi is None else [[round(x, 2), round(y, 2)]
                                                                  for x, y in roi]}
    manifest = out_dir / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    summary = {
        "creado_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "etiquetas": str(labels.path),
        "archivos_etiquetas": len(labels.files),
        "etiquetas_sha256": labels_sha256(labels),
        "camaras_dir": str(cameras_dir),
        "roi_de_camara": dict(sorted(roi_cameras.items())),
        "muestreo_fps": sample_fps,
        "tamano_px": size,
        "margen_transicion_s": guard_s,
        "clips": len(labels.by_clip()),
        "recortes": len(rows),
        "por_clase": dict(sorted(counts.items())),
        "descartados": dict(sorted(skipped.items())),
        "clips_detalle": clips_meta,
    }
    (out_dir / "extract.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    return summary


def _extract_clip(clip: Path, camera_id: str, ivs: list[Interval],
                  calib: CalibrationConfig | None, frames_dir: Path, sample_fps: float,
                  size: int, guard_s: float, jpeg_quality: int, counts: Counter,
                  skipped: Counter) -> tuple[list[dict], list | None]:
    info = clip_info(clip)
    source = open_clip(clip, camera_id)  # mismo tiempo que la vista de etiquetado
    sampler = TimeSampler(sample_fps)
    out_clip = frames_dir / clip.stem
    out_clip.mkdir(parents=True, exist_ok=True)
    t_last = max(iv.end_s for iv in ivs)
    rows: list[dict] = []
    roi = None
    t0: float | None = None
    source.open()
    try:
        while True:
            frame = source.read()
            if frame is None:
                break
            if t0 is None:
                t0 = frame.t_ref
                roi = roi_for(calib, (frame.width, frame.height))
            t = frame.t_ref - t0
            if t >= t_last:
                break  # no quedan intervalos por delante
            if not sampler.accept(frame.t_ref):
                continue
            state, quality, uncertain = labels_at(ivs, t, guard_s)
            if uncertain:
                skipped["incierto_o_transicion"] += 1
                continue
            if state is None and not quality:
                skipped["sin_etiqueta"] += 1
                continue
            name = f"{clip.stem}_{round(t * 1000):08d}.jpg"
            crop = crop_roi(frame.image, roi, size)
            cv2.imwrite(str(out_clip / name), crop, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            stamp = None if info.start is None else info.start + timedelta(seconds=t)
            row_iv = next((iv.row for iv in ivs if iv.contains(t)), "")
            rows.append({
                "archivo": f"frames/{clip.stem}/{name}",
                "clip": clip.name,
                "camara": camera_id,
                "fecha": "" if stamp is None else stamp.strftime("%Y-%m-%d"),
                "hora": "" if stamp is None else stamp.strftime("%H:%M:%S.%f")[:-3],
                "t_s": f"{t:.3f}",
                "estado": state or "",
                "calidad": ";".join(quality),
                "linea_etiqueta": row_iv,
            })
            counts[state or "(solo calidad)"] += 1
            for q in quality:
                counts[q] += 1
    finally:
        source.close()
    return rows, roi
