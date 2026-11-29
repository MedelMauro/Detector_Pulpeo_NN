"""Rasgos por cuadro de cada clip completo, con la CNN entrenada.

El modelo temporal no se entrena con los recortes sueltos de ``frames/``, sino con la
secuencia completa de cada clip, muestreada a la misma frecuencia y recortada con la
misma ROI que en la extracción (``extract.json``). Así las ventanas incluyen las transiciones
y los tramos sin etiqueta, igual que en operación, y la evaluación recorre la misma cadena que
usará la aplicación en vivo (:func:`pulpeo.detection.model.encode_clip`).

Cada clip se guarda en ``<modelo>/rasgos/<backend>/<clip>.npz`` (tiempos, rasgos, logits) con
la huella de la CNN, para no recalcularlo en cada entrenamiento o evaluación.
"""

from __future__ import annotations

import csv
import hashlib
import json
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pulpeo.dataset.labels import Interval, read_labels
from pulpeo.dataset.layout import locate
from pulpeo.detection.model import Encoder, encode_clip


@dataclass
class ClipData:
    name: str
    path: Path
    camera: str
    roi: list | None
    intervals: list[Interval]
    split_times: list[float]  # t de los recortes del manifiesto (para asignar la partición)
    split_names: list[str]

    def split_at(self, t: float) -> str:
        """Partición del recorte del manifiesto más cercano en el tiempo."""
        if not self.split_times:
            return ""
        i = bisect_left(self.split_times, t)
        cands = [j for j in (i - 1, i) if 0 <= j < len(self.split_times)]
        j = min(cands, key=lambda j: abs(self.split_times[j] - t))
        return self.split_names[j]


def load_dataset(dataset_dir: str | Path) -> tuple[dict, list[ClipData]]:
    """Clips del conjunto (con su ROI, etiquetas y partición) a partir de ``extract.json``."""
    dataset_dir = Path(dataset_dir)
    meta = json.loads((dataset_dir / "extract.json").read_text(encoding="utf-8"))
    if "clips_detalle" not in meta:
        raise ValueError("extract.json no tiene el detalle de los clips: vuelva a ejecutar "
                         "pulpeo dataset extract")
    labels = read_labels(meta["etiquetas"])
    by_clip = labels.by_clip()
    rows: dict[str, list[tuple[float, str]]] = {}
    with open(dataset_dir / "manifest.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if not r.get("particion"):
                raise ValueError("El manifiesto no tiene particiones: ejecute pulpeo dataset split")
            rows.setdefault(r["clip"], []).append((float(r["t_s"]), r["particion"]))
    clips = []
    data_root = Path(meta["etiquetas"])
    data_root = data_root if data_root.is_dir() else data_root.parent
    for name, d in sorted(meta["clips_detalle"].items()):
        # El video pudo moverse de carpeta después de extraer: se busca por nombre.
        path = locate(name, data_root, Path(d["ruta"])) or Path(d["ruta"])
        pairs = sorted(rows.get(name, []))
        clips.append(ClipData(name, path, d["camara"], d["roi"],
                              by_clip.get(path.resolve(), by_clip.get(path, [])),
                              [t for t, _ in pairs], [s for _, s in pairs]))
    return meta, clips


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def clip_features(clip: ClipData, encoder: Encoder, sample_fps: float, cache_dir: Path,
                  tag: str, progress=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(tiempos, rasgos, logits) del clip, desde la caché si coincide la CNN y el recorte."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"{Path(clip.name).stem}.npz"
    key = f"{tag}|{sample_fps}|{json.dumps(clip.roi)}"
    if f.is_file():
        z = np.load(f, allow_pickle=False)
        if str(z["key"]) == key:
            return z["times"], z["emb"], z["logits"]
    times, emb, logits = encode_clip(clip.path, clip.roi, encoder, sample_fps, progress=progress)
    np.savez_compressed(f, times=times, emb=emb, logits=logits, key=np.array(key))
    return times, emb, logits
