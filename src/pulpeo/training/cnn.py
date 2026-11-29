"""Ajuste fino de la CNN por cuadro (YOLO nano de clasificación).

- Datos: ``<conjunto>/cls/{train,val}/<clase>/*.jpg`` (``pulpeo dataset split``).
- Desbalance: la clasificación de Ultralytics no admite una pérdida ponderada por clase, así
  que se sobremuestrea: en una copia de ``train`` hecha con enlaces duros (sin ocupar
  espacio) cada clase se repite hasta acercarse a la más numerosa, con un máximo de 10
  repeticiones por imagen. La validación no se toca.
- Selección de la época: Ultralytics guarda la época con mejor exactitud (*top-1*), que con
  menos de 1 % de pulpeo premia contestar siempre «rebose normal». Aquí se reemplaza por el
  Fβ de pulpeo por cuadro en validación (β = 2), que también gobierna la parada
  temprana. Queda en ``results.csv`` como ``metrics/fbeta_pulpeo``.
- Privacidad: se desactiva el envío de estadísticas de uso de Ultralytics (``sync``) y sus
  integraciones automáticas; el registro de experimentos lo hace el proyecto en MLflow local.
- Salida: ``<modelo>/cnn/`` (corrida de Ultralytics: pesos, curvas, matriz de confusión) y
  ``<modelo>/cnn.pt`` (mejor época), más ``modelo.yaml`` con las clases.
"""

from __future__ import annotations

import csv
import os
import shutil
from pathlib import Path

import numpy as np

from pulpeo.detection.model import ModelInfo

PRETRAINED_DIR = Path("models/pretrained")
MAX_REPEAT = 10
MAX_RATIO = 3.0


def configure_ultralytics() -> None:
    """Datos locales: sin estadísticas de uso ni integraciones automáticas."""
    from ultralytics import settings

    off = {k: False for k in ("sync", "hub", "mlflow", "clearml", "comet", "dvc", "neptune",
                              "raytune", "tensorboard", "wandb") if k in settings}
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    settings.update({**off, "weights_dir": str(PRETRAINED_DIR.resolve()),
                     "runs_dir": str(Path("models/runs").resolve())})


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def balanced_copy(cls_dir: Path, out: Path, max_repeat: int = MAX_REPEAT,
                  max_ratio: float = MAX_RATIO) -> dict:
    """``out/train`` equilibrado y ``out/val`` igual al original; devuelve los conteos.

    Primero cada clase se repite hasta acercarse a la más numerosa (máximo ``max_repeat``
    veces). Si aun así una clase supera ``max_ratio`` veces a la menos numerosa, se toma de
    ella una muestra uniforme en el tiempo (cada k-ésimo recorte, en orden de nombre, que
    es el orden temporal) de ese tamaño. Así, con eventos muy poco frecuentes, la CNN no
    aprende a contestar siempre la clase mayoritaria.
    """
    if out.exists():
        shutil.rmtree(out)
    counts = {d.name: len(list(d.glob("*.jpg"))) for d in sorted((cls_dir / "train").iterdir())
              if d.is_dir()}
    counts = {k: v for k, v in counts.items() if v}
    if not counts:
        raise ValueError(f"{cls_dir / 'train'} no tiene imágenes")
    target = max(counts.values())
    reps = {name: max(1, min(round(target / n), max_repeat)) for name, n in counts.items()}
    cap = int(max_ratio * min(n * reps[name] for name, n in counts.items()))
    after = {}
    for name, n in counts.items():
        files = sorted((cls_dir / "train" / name).glob("*.jpg"))
        if n * reps[name] > cap:  # submuestreo uniforme de la clase mayoritaria
            files = [files[int(i * n / cap)] for i in range(cap)]
            reps[name] = 1
        for r in range(reps[name]):
            for f in files:
                _link(f, out / "train" / name / (f.name if r == 0 else f"{f.stem}__r{r}.jpg"))
        after[name] = len(files) * reps[name]
    for d in sorted((cls_dir / "val").glob("*")) if (cls_dir / "val").is_dir() else []:
        for f in d.glob("*.jpg"):
            _link(f, out / "val" / d.name / f.name)
    return {"antes": counts, "despues": after}


def fbeta_trainer(beta: float, positive: str = "pulpeo"):
    """Entrenador de clasificación de Ultralytics cuya *fitness* es el Fβ de ``positive``."""
    from ultralytics.models.yolo.classify import ClassificationTrainer

    from pulpeo.training.metrics import fbeta

    class FBetaTrainer(ClassificationTrainer):
        def validate(self):
            metrics = self.validator(self)
            if metrics is None:
                return None, None
            metrics.pop("fitness", None)
            m = self.validator.confusion_matrix.matrix  # filas: predicho; columnas: real
            names = self.data["names"]
            k = next((i for i, n in names.items() if n == positive), None)
            score = 0.0
            if k is not None:
                tp = float(m[k, k])
                prec = tp / max(float(m[k, :].sum()), 1.0)
                rec = tp / max(float(m[:, k].sum()), 1.0)
                score = fbeta(prec, rec, beta)
            metrics["metrics/fbeta_pulpeo"] = round(score, 5)
            # a igual Fβ, la de mejor exactitud
            fitness = score + 1e-4 * float(metrics.get("metrics/accuracy_top1", 0.0))
            if self.best_fitness is None or self.best_fitness < fitness:
                self.best_fitness = fitness
            return metrics, fitness

    return FBetaTrainer


def train_cnn(dataset_dir: str | Path, model_dir: str | Path, base: str = "yolo11n-cls",
              epochs: int = 30, batch: int = 64, workers: int = 4, seed: int = 0,
              patience: int = 10, device: str | None = None, beta: float = 2.0) -> dict:
    """Entrena la CNN y deja ``cnn.pt`` y ``modelo.yaml`` en ``model_dir``."""
    import torch
    from ultralytics import YOLO

    configure_ultralytics()
    dataset_dir, model_dir = Path(dataset_dir), Path(model_dir)
    cls_dir = dataset_dir / "cls"
    if not (cls_dir / "val").is_dir() or not any((cls_dir / "val").rglob("*.jpg")):
        raise ValueError("La partición de validación está vacía: revise pulpeo dataset split")
    model_dir.mkdir(parents=True, exist_ok=True)
    balance = balanced_copy(cls_dir, model_dir / "cnn_datos")
    device = device or ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(PRETRAINED_DIR / f"{base}.pt"))
    model.train(trainer=fbeta_trainer(beta), data=str(model_dir / "cnn_datos"),
                epochs=epochs, imgsz=224, batch=batch, workers=workers, seed=seed,
                deterministic=True, patience=patience,
                project=str(model_dir.resolve()), name="cnn", exist_ok=True, device=device,
                plots=True, verbose=False, fliplr=0.5, flipud=0.0)
    best = model_dir / "cnn" / "weights" / "best.pt"
    shutil.copy2(best, model_dir / "cnn.pt")
    names = YOLO(str(best)).names
    classes = [names[i] for i in range(len(names))]
    enc = TorchEncoder(model_dir / "cnn.pt", "cpu")
    emb, _ = enc.encode(np.zeros((1, 224, 224, 3), np.uint8))
    info = _load_or_new(model_dir, classes)
    info.cnn_base = base
    info.embed_dim = int(emb.shape[1])
    info.dataset = _dataset_ref(dataset_dir)
    info.training = {**info.training, "cnn": {
        "base": base, "epocas": epochs, "lote": batch, "semilla": seed, "dispositivo": device,
        "seleccion": f"F{beta:g} de pulpeo por cuadro en validación", "balance": balance,
        "metricas_val": _last_metrics(model_dir / "cnn" / "results.csv")}}
    info.save(model_dir)
    return info.training["cnn"]


def _load_or_new(model_dir: Path, classes: list[str]) -> ModelInfo:
    try:
        info = ModelInfo.load(model_dir)
        if info.classes != classes:  # CNN nueva con otras clases: lo anterior ya no vale
            info = ModelInfo(name=model_dir.name, classes=classes)
    except FileNotFoundError:
        info = ModelInfo(name=model_dir.name, classes=classes)
    return info


def _dataset_ref(dataset_dir: Path) -> dict:
    import json

    meta = json.loads((dataset_dir / "extract.json").read_text(encoding="utf-8"))
    return {"carpeta": str(dataset_dir), "etiquetas_sha256": meta.get("etiquetas_sha256"),
            "muestreo_fps": meta.get("muestreo_fps")}


def _last_metrics(results_csv: Path) -> dict:
    if not results_csv.is_file():
        return {}
    with open(results_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    key = "metrics/fbeta_pulpeo" if "metrics/fbeta_pulpeo" in rows[0] else \
        "metrics/accuracy_top1"
    best = max(rows, key=lambda r: float(r.get(key, 0) or 0))
    return {k.strip(): float(v) for k, v in best.items() if v not in ("", None)}


# -- CNN como extractor de rasgos -------------------------------------------------------------
def build_wrapper(pt_path: Path):
    """Módulo PyTorch que devuelve (rasgos de la penúltima capa, logits) de la CNN entrenada."""
    import torch
    from torch import nn
    from ultralytics import YOLO

    cls_model = YOLO(str(pt_path)).model.float().eval()

    class CnnWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = cls_model.model

        def forward(self, x: torch.Tensor):
            y: list = []
            for m in self.layers[:-1]:  # misma lógica que ClassificationModel._predict_once
                if m.f != -1:
                    x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
                x = m(x)
                y.append(x if m.i in cls_model.save else None)
            head = self.layers[-1]  # Classify: conv → pool → flatten → (drop) → linear
            emb = head.pool(head.conv(x)).flatten(1)
            return emb, head.linear(emb)

    return CnnWrapper().eval()


class TorchEncoder:
    """CNN entrenada en PyTorch (desarrollo): misma interfaz que ``OpenVinoEncoder``."""

    def __init__(self, pt_path: Path, device: str | None = None) -> None:
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.module = build_wrapper(Path(pt_path)).to(self.device)

    def encode(self, crops_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch

        from pulpeo.detection.model import to_input

        with torch.inference_mode():
            emb, logits = self.module(torch.from_numpy(to_input(crops_bgr)).to(self.device))
        return emb.float().cpu().numpy(), logits.float().cpu().numpy()
