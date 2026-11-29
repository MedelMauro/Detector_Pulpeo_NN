"""Organización de los videos en carpetas dentro de ``data/``.

Cada video vive en una carpeta según su estado, y el registro ``data/particiones.json``
guarda la partición de cada uno:

=================================  ==========================================================
Carpeta                            Contenido
=================================  ==========================================================
``data/`` (raíz)                   Videos sin etiquetar (pendientes): lo que llega del
                                   grabador o se copia a mano.
``data/etiquetados/``              Videos etiquetados que aún no se asignan a una partición.
                                   La vista de etiquetado los mueve aquí al guardar.
``data/particiones/<partición>/``  Videos asignados por ``pulpeo dataset distribute``:
                                   ``entrenamiento``, ``validacion``, ``prueba`` o ``reserva``
                                   (los que se descartan entre particiones vecinas).
``data/eventos/``                  Eventos registrados por el panel. No se mueven:
                                   su partición queda solo en el registro.
=================================  ==========================================================

Un video se mueve siempre junto con sus archivos asociados (``.etiquetas.csv``,
``.frames.csv``, ``.meta.json``). El nombre del archivo identifica al video en el registro y
en los conjuntos extraídos, porque no cambia al moverlo.
"""

from __future__ import annotations

import contextlib
import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger(__name__)

LABELED_DIR = "etiquetados"
PARTITIONS_DIR = "particiones"
EVENTS_DIR = "eventos"
REGISTRY_FILE = "particiones.json"
SPLITS = ("entrenamiento", "validacion", "prueba")
RESERVE = "reserva"
EXCLUDED = "excluido"  # solo eventos: no se usan (fuente de archivo o solapados en el tiempo)
PARTITION_FOLDERS = (*SPLITS, RESERVE)


# -- ubicación ---------------------------------------------------------------------------
def location(path: Path, data_root: Path) -> str:
    """``pendiente`` (raíz), ``etiquetados``, ``evento``, ``particion:<p>`` u ``otra``."""
    try:
        parts = path.resolve().relative_to(data_root.resolve()).parts
    except ValueError:
        return "otra"
    if len(parts) == 1:
        return "raiz"
    if parts[0] == LABELED_DIR:
        return "etiquetados"
    if parts[0] == EVENTS_DIR:
        return "evento"
    if parts[0] == PARTITIONS_DIR and len(parts) >= 3 and parts[1] in PARTITION_FOLDERS:
        return f"particion:{parts[1]}"
    return "otra"


def partition_of_folder(path: Path, data_root: Path) -> str | None:
    loc = location(path, data_root)
    return loc.split(":", 1)[1] if loc.startswith("particion:") else None


def sidecars(video: Path) -> list[Path]:
    """Archivos asociados al video: mismo nombre base y otra extensión (``clip.*``)."""
    stem = video.with_suffix("").name
    return sorted(p for p in video.parent.glob(f"{stem}.*")
                  if p != video and p.is_file() and not p.name.endswith(".tmp"))


def move_video(video: Path, dest_dir: Path) -> Path:
    """Mueve el video y sus archivos asociados a ``dest_dir``; devuelve la ruta nueva.

    No sobrescribe: si en el destino ya existe un archivo con el mismo nombre, falla
    (``FileExistsError``) sin mover nada. Si el video está abierto por otro programa (en
    Windows, una cámara de archivo que lo reproduce), falla con ``PermissionError`` y deja
    todo en su lugar.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    files = [video, *sidecars(video)]
    clash = [f.name for f in files if (dest_dir / f.name).exists()]
    if clash:
        raise FileExistsError(f"ya existe en {dest_dir}: {', '.join(clash)}")
    target = dest_dir / video.name
    video.rename(target)  # primero el video: si está en uso, no se mueve ningún asociado
    for f in files[1:]:
        try:
            f.rename(dest_dir / f.name)
        except OSError as exc:  # muy raro: el asociado queda atrás; se copia
            log.warning("No se pudo mover %s (%s); se copia", f.name, exc)
            shutil.copy2(f, dest_dir / f.name)
    return target


def file_sources(cameras_dir: Path) -> set[Path]:
    """Videos que alguna cámara de archivo usa como fuente (no se deben mover)."""
    from pulpeo.core.config import load_camera_config

    out: set[Path] = set()
    if not cameras_dir.is_dir():
        return out
    for f in sorted(cameras_dir.glob("*.yaml")):
        try:
            cfg = load_camera_config(f, expand=False)
        except Exception:  # un YAML inválido no impide etiquetar
            continue
        if cfg.source.type == "file":
            with contextlib.suppress(OSError):
                out.add(Path(cfg.source.uri).resolve())
    return out


def locate(name: str, data_root: Path, hint: Path | None = None) -> Path | None:
    """Ruta actual de un video por su nombre (por si se movió desde que se extrajo)."""
    if hint is not None and hint.is_file():
        return hint
    reg = load_registry(data_root)
    rel = reg["videos"].get(name, {}).get("ruta")
    if rel and (data_root / rel).is_file():
        return data_root / rel
    for folder in (data_root, data_root / LABELED_DIR,
                   *(data_root / PARTITIONS_DIR / p for p in PARTITION_FOLDERS)):
        if (folder / name).is_file():
            return folder / name
    found = next((p for p in data_root.rglob(name) if p.is_file()), None) \
        if data_root.is_dir() else None
    return found


# -- registro ----------------------------------------------------------------------------
def registry_path(data_root: Path) -> Path:
    return data_root / REGISTRY_FILE


def load_registry(data_root: Path) -> dict:
    path = registry_path(data_root)
    if path.is_file():
        reg = json.loads(path.read_text(encoding="utf-8"))
        reg.setdefault("videos", {})
        reg.setdefault("corridas", [])
        return reg
    return {"version": 1, "videos": {}, "corridas": []}


def save_registry(data_root: Path, reg: dict) -> None:
    path = registry_path(data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
