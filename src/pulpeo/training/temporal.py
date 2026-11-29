"""Modelo temporal sobre ventanas de rasgos.

- Ventanas: para cada cuadro muestreado de un clip se arma la ventana de los últimos
  ``window_s`` segundos con :class:`FeatureWindow` (igual que en vivo). Su etiqueta es el
  estado vigente en el último instante, sin los segundos de transición (``guard_s``) ni los
  tramos inciertos. La partición de la ventana es la del recorte más cercano del manifiesto.
- Modelo: LSTM (Hochreiter y Schmidhuber, 1997) o GRU (Cho et al., 2014) de una capa, o
  convolución 1D, con ``LayerNorm`` a la entrada.
- Pérdida (``loss``): entropía cruzada simple (``ce``), ponderada por la
  inversa de la frecuencia de cada clase (``ponderada``, por defecto), con pesos por el
  *número efectivo* de ejemplos (``cb``; Cui et al., 2019) o *focal* (``focal``; Lin et al.,
  2017), que además resta peso a los ejemplos fáciles.
- Selección: se conserva la época con mejor Fβ de pulpeo en validación (β = 2 por
  defecto; el mejor Fβ sobre la grilla de umbrales, que es el que se obtendrá al elegir el
  umbral), o F1 macro si la validación no tiene pulpeo; a igual valor, la de menor pérdida de
  validación. Parada temprana.
- Calibración: temperatura ajustada en validación (Guo et al., 2017). Si el modelo no
  comete ningún error en validación, el ajuste no está definido (la verosimilitud mejora sin
  límite al bajar T) y se deja T = 1.
- Umbral de alarma: el umbral de activación que maximiza el Fβ de pulpeo por ventana en
  validación (si varios empatan, el del centro del tramo empatado); el de desactivación, 0,3
  por debajo, sin bajar de la mitad del de activación.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pulpeo.dataset.labels import labels_at
from pulpeo.detection.calibration import fit_temperature, softmax
from pulpeo.detection.model import AlarmParams, ModelInfo
from pulpeo.detection.temporal import FeatureWindow
from pulpeo.training.metrics import (
    THRESHOLD_GRID,
    choose_threshold,
    f1_scores,
    off_threshold,
    prf,
)

ARCHS = ("lstm", "gru", "conv1d")
LOSSES = ("ce", "ponderada", "cb", "focal")


@dataclass
class Windows:
    """Ventanas como índices sobre una matriz de rasgos compartida (sin copiar datos).

    Con 5 FPS, cuatro horas de video dan ~70 000 ventanas de 20×1280 valores: unos 7 GB si
    se copiaran. Cada ventana se arma al formar el lote: ``feats[idx[j]]``.
    """

    feats: np.ndarray  # (M, d) rasgos de todos los cuadros muestreados
    idx: np.ndarray  # (N, pasos) índices en feats
    y: np.ndarray  # (N,) índice de clase

    def gather(self, j) -> np.ndarray:
        return self.feats[self.idx[j]]


def window_indices(times, info: ModelInfo) -> tuple[list[int], np.ndarray]:
    """(posición del último cuadro, índices de la ventana) de cada ventana válida de un clip.

    Usa :class:`FeatureWindow` con el índice del cuadro como "rasgo": así la ventana sale
    exactamente igual que en vivo (retención de orden cero, cobertura y huecos).
    """
    fw = FeatureWindow(info.window_s, info.steps)
    ends, rows = [], []
    for i, t in enumerate(times):
        fw.add(float(t), np.array([i], np.float32))
        a = fw.array()
        if a is not None:
            ends.append(i)
            rows.append(a[:, 0].astype(np.int64))
    return ends, (np.stack(rows) if rows else np.zeros((0, info.steps), np.int64))


def build_windows(times, intervals, info: ModelInfo, split_of, guard_s: float,
                  offset: int = 0) -> dict:
    """Ventanas etiquetadas de un clip (índices + ``offset``), agrupadas por partición."""
    ends, rows = window_indices(times, info)
    out: dict[str, tuple[list, list]] = {}
    for i, row in zip(ends, rows, strict=True):
        t = float(times[i])
        state, _, uncertain = labels_at(intervals, t, guard_s)
        if uncertain or state is None or state not in info.classes:
            continue
        idx, ys = out.setdefault(split_of(t), ([], []))
        idx.append(row + offset)
        ys.append(info.classes.index(state))
    return out


def make_model(arch: str, d: int, n_classes: int, hidden: int = 64):
    import torch
    from torch import nn

    class RecurrentHead(nn.Module):
        """LSTM o GRU de una capa; se clasifica con el estado del último paso."""

        def __init__(self, cell) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)
            self.lstm = cell(d, hidden, batch_first=True)  # nombre conservado: pesos de v1
            self.drop = nn.Dropout(0.2)
            self.out = nn.Linear(hidden, n_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, _ = self.lstm(self.norm(x))
            return self.out(self.drop(h[:, -1]))

    class Conv1dHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)
            self.net = nn.Sequential(
                nn.Conv1d(d, hidden, 3, padding=1), nn.ReLU(),
                nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.2),
                nn.Linear(hidden, n_classes))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(self.norm(x).transpose(1, 2))

    if arch == "lstm":
        return RecurrentHead(nn.LSTM)
    if arch == "gru":
        return RecurrentHead(nn.GRU)
    if arch == "conv1d":
        return Conv1dHead()
    raise ValueError(f"Arquitectura desconocida: {arch} ({', '.join(ARCHS)})")


def class_weights(y: np.ndarray, n_classes: int, loss: str) -> np.ndarray | None:
    """Pesos por clase de la pérdida (normalizados para que su media ponderada sea 1)."""
    freq = np.bincount(y, minlength=n_classes).astype(np.float64)
    if loss == "ce":
        return None
    if loss == "cb":  # número efectivo de ejemplos (Cui et al., 2019), beta = 0,999
        b = 0.999
        w = np.where(freq > 0, (1 - b) / (1 - b ** np.maximum(freq, 1)), 0.0)
    else:  # ponderada y focal: inversa de la frecuencia
        w = np.where(freq > 0, 1.0 / np.maximum(freq, 1), 0.0)
    return w * freq.sum() / max(float((w * freq).sum()), 1e-12)


def make_loss(loss: str, weights: np.ndarray | None, device: str, gamma: float = 2.0):
    import torch
    from torch import nn
    from torch.nn import functional as F  # noqa: N812

    wt = None if weights is None else torch.tensor(weights, dtype=torch.float32, device=device)
    if loss in ("ce", "ponderada", "cb"):
        return nn.CrossEntropyLoss(weight=wt)
    if loss != "focal":
        raise ValueError(f"Pérdida desconocida: {loss} ({', '.join(LOSSES)})")

    def focal(logits, y):
        logp = F.log_softmax(logits, dim=1).gather(1, y[:, None])[:, 0]
        term = -((1 - logp.exp()) ** gamma) * logp
        if wt is None:
            return term.mean()
        w = wt[y]
        return (w * term).sum() / w.sum()

    return focal


class TorchTemporal:
    """Modelo temporal en PyTorch (desarrollo): misma interfaz que ``OpenVinoTemporal``."""

    def __init__(self, model_dir: Path, device: str = "cpu") -> None:
        import torch

        ck = torch.load(Path(model_dir) / "temporal.pt", map_location=device, weights_only=True)
        self.meta = {k: ck[k] for k in ("arch", "d", "hidden", "n_classes")}
        self.module = make_model(ck["arch"], ck["d"], ck["n_classes"], ck["hidden"])
        self.module.load_state_dict(ck["state_dict"])
        self.module.eval().to(device)
        self.device = device

    def logits(self, windows: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(windows, np.float32)).to(self.device)
            return self.module(x).float().cpu().numpy()


def fit_temporal(sets: dict[str, Windows], info: ModelInfo, arch: str = "lstm",
                 hidden: int = 64, epochs: int = 40, batch: int = 128, lr: float = 1e-3,
                 patience: int = 8, seed: int = 0, device: str | None = None,
                 loss: str = "ponderada", beta: float = 2.0, log=print):
    """Entrena el modelo temporal y devuelve ``(módulo con la mejor época, informe)``."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    # Reproducibilidad: la convolución de cuDNN elige algoritmos no deterministas por defecto,
    # y la misma semilla daba resultados distintos en la GPU (los valores de la tesis deben
    # salir iguales al repetir el script).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train = sets.get("entrenamiento")
    val = sets.get("validacion")
    if train is None or len(train.y) == 0:
        raise ValueError("No hay ventanas de entrenamiento")
    c = len(info.classes)
    d = train.feats.shape[1]
    w = class_weights(train.y, c, loss)
    model = make_model(arch, d, c, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = make_loss(loss, w, device)
    feats_t = torch.from_numpy(np.ascontiguousarray(train.feats, np.float32)).to(device)
    idx_t = torch.from_numpy(train.idx.astype(np.int64)).to(device)
    yt = torch.from_numpy(train.y.astype(np.int64))
    k = info.pulpeo_index
    has_val = val is not None and len(val.y) > 0
    use_pulpeo = has_val and k is not None and bool(np.any(val.y == k))
    crit = f"F{beta:g} pulpeo" if use_pulpeo else ("F1 macro" if has_val else "pérdida")
    fkey = f"f{beta:g}".replace(".", "_")

    def val_score() -> tuple[float, float]:
        lg = predict(model, val, device)
        with torch.no_grad():
            vloss = float(loss_fn(torch.from_numpy(lg).to(device),
                                  torch.from_numpy(val.y.astype(np.int64)).to(device)))
        if use_pulpeo:  # el mejor Fβ de la grilla de umbrales
            p = softmax(lg)[:, k]
            return max(prf(p, val.y == k, float(t), (beta,))[fkey]
                       for t in THRESHOLD_GRID), vloss
        return float(np.mean(f1_scores(val.y, lg.argmax(1), c))), vloss

    best, best_key, best_state, best_epoch, wait, history = -1.0, None, None, 0, 0, []
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(yt), generator=gen)
        total = 0.0
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            opt.zero_grad()
            lv = loss_fn(model(feats_t[idx_t[j.to(device)]]), yt[j].to(device))
            lv.backward()
            opt.step()
            total += float(lv.detach()) * len(j)
        model.eval()
        score, vloss = val_score() if has_val else (-total, total)
        history.append({"epoca": epoch, "perdida": total / len(yt), "val": score,
                        "perdida_val": vloss})
        log(f"  época {epoch:3d}  pérdida {total / len(yt):.4f}  {crit} val {score:.3f}"
            if has_val else f"  época {epoch:3d}  pérdida {total / len(yt):.4f}")
        key = (round(score, 6), -vloss)
        if best_key is None or key > best_key:
            best, best_key, best_epoch, wait = score, key, epoch, 0
            best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    report = {"arquitectura": arch, "oculta": hidden, "perdida": loss, "beta": beta,
              "semilla": seed, "epocas": len(history), "mejor_epoca": best_epoch,
              "mejor_val": best, "criterio": crit, "dispositivo": device, "d": d,
              "ventanas": {s: int(len(v.y)) for s, v in sets.items()},
              "pesos_clase": None if w is None else dict(
                  zip(info.classes, [round(float(x), 3) for x in w], strict=True)),
              "historial": history}
    return model, report


def calibrate(model, sets: dict[str, Windows], info: ModelInfo, beta: float = 2.0,
              device: str = "cpu", log=print) -> dict:
    """Temperatura y umbrales de la alarma elegidos en validación."""
    from pulpeo.detection.calibration import expected_calibration_error as ece_fn

    val = sets.get("validacion")
    k = info.pulpeo_index
    temperature, alarm, ece, notes = 1.0, AlarmParams(), {}, []
    if val is None or not len(val.y):
        log("  Aviso: sin validación: temperatura 1 y umbrales por defecto")
        return {"temperatura": temperature, "alarma": alarm.model_dump(), "ece_val": ece,
                "notas": ["sin validación"]}
    lg = predict(model, val, device)
    if np.all(lg.argmax(1) == val.y):
        notes.append("validación sin errores: temperatura sin ajustar (T = 1)")
        log("  Aviso: " + notes[-1])
    else:
        temperature = fit_temperature(lg, val.y)
    if k is not None and np.any(val.y == k):
        thr = choose_threshold(softmax(lg, temperature)[:, k], val.y == k, beta)
        alarm = AlarmParams(on_threshold=thr, off_threshold=off_threshold(thr))
    ece = {"antes": ece_fn(softmax(lg), val.y),
           "despues": ece_fn(softmax(lg, temperature), val.y)}
    return {"temperatura": temperature, "alarma": alarm.model_dump(), "ece_val": ece,
            "notas": notes}


def train_temporal(sets: dict[str, Windows], info: ModelInfo, model_dir: Path,
                   arch: str = "lstm", hidden: int = 64, epochs: int = 40, batch: int = 128,
                   lr: float = 1e-3, patience: int = 8, seed: int = 0,
                   device: str | None = None, loss: str = "ponderada", beta: float = 2.0,
                   log=print) -> dict:
    """Entrena, guarda ``temporal.pt`` y calibra (temperatura y umbrales) en validación."""
    import torch

    model, r = fit_temporal(sets, info, arch, hidden, epochs, batch, lr, patience, seed,
                            device, loss, beta, log)
    torch.save({"state_dict": model.state_dict(), "arch": arch, "d": r["d"], "hidden": hidden,
                "n_classes": len(info.classes)}, Path(model_dir) / "temporal.pt")
    return {**r, **calibrate(model, sets, info, beta, r["dispositivo"], log)}


def predict(model, w: Windows, device: str, batch: int = 512) -> np.ndarray:
    import torch

    out = []
    with torch.inference_mode():
        for i in range(0, len(w.y), batch):
            x = torch.from_numpy(w.gather(slice(i, i + batch)).astype(np.float32)).to(device)
            out.append(model(x).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)
