"""Evaluación de un modelo sobre los clips de una partición.

Métricas: F2 y F1 de pulpeo con el umbral de la alarma, PR-AUC y ROC-AUC por
ventana; eventos con alarma, latencia, falsas alarmas por turno y precisión de las
activaciones por evento. Para comparar modelos con intervalos de confianza y pruebas de
hipótesis está ``scripts/exp_e6_comparacion.py``.

Cada clip se recorre completo, a su tiempo real, con la misma cadena que la aplicación en
vivo (muestreo por tiempo → recorte → CNN → ventana → modelo temporal → temperatura →
alarma). Se comparan dos detectores sobre las mismas ventanas:

- modelo temporal (el propuesto);
- línea base: media de la probabilidad de la CNN por cuadro en la misma ventana.

Salidas en ``<modelo>/eval/<partición>/``: ``metrics.json``, ``resumen.md`` (tablas listas
para la tesis) y una figura por clip (probabilidad, etiquetas y alarma en el tiempo).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from pulpeo.dataset.labels import labels_at
from pulpeo.detection.calibration import expected_calibration_error, softmax
from pulpeo.detection.model import ModelBundle, Timeline, run_timeline
from pulpeo.training.features import ClipData, clip_features, file_hash, load_dataset
from pulpeo.training.metrics import (
    average_precision,
    event_metrics,
    per_class,
    pr_curve,
    prf,
    rising_edges,
    roc_auc,
)

CLASS_COLORS = {"rebose_normal": "#22a06b", "pulpeo": "#e5484d", "celda_hundida": "#e8a317",
                "celda_vacia": "#8e6cef", "incierto": "#8b95a7"}


def evaluate(bundle: ModelBundle, dataset_dir: Path, split: str, out_dir: Path,
             guard_s: float = 1.0, tolerance_s: float = 30.0, shift_h: float = 12.0,
             log=print) -> dict:
    meta, clips = load_dataset(dataset_dir)
    info = bundle.info
    k = info.pulpeo_index
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figuras").mkdir(exist_ok=True)
    tag = (f"{bundle.backend}:{file_hash(bundle.path / 'cnn.pt')}"
           if bundle.backend == "torch" else f"{bundle.backend}:"
           f"{file_hash(bundle.path / 'openvino' / 'cnn.bin')}")
    cache = bundle.path / "rasgos" / bundle.backend
    acc = {m: {"y": [], "pred": [], "score": [], "raw": []} for m in ("temporal", "base")}
    events = {m: [] for m in ("temporal", "base")}
    false_alarms = {m: 0 for m in ("temporal", "base")}
    activations = {m: 0 for m in ("temporal", "base")}
    seconds, no_opinion, per_clip = 0.0, 0, []
    selected = [c for c in clips if _clip_in_split(c, split)]
    if not selected:
        raise ValueError(f"No hay clips en la partición «{split}»")
    for clip in selected:
        log(f"  {clip.name}")
        times, emb, logits = clip_features(clip, bundle.encoder, info.sample_fps, cache, tag)
        tl = run_timeline(times, emb, logits, info, bundle.temporal)
        dur = float(times[-1]) if len(times) else 0.0
        mask = np.array([clip.split_at(float(t)) == split for t in times])
        seconds += _covered(times, mask)
        no_opinion += int(np.sum(np.isnan(tl.probs[:, 0]) & mask))
        pulps = [(iv.start_s, iv.end_s) for iv in clip.intervals if iv.label == "pulpeo"
                 and clip.split_at(iv.start_s) == split]
        row = {"clip": clip.name, "duracion_s": round(dur, 1), "pulpeos": len(pulps)}
        for mode, probs, active in (("temporal", tl.probs, tl.alarm),
                                    ("base", tl.base_probs, tl.base_alarm)):
            for i, t in enumerate(times):
                if not mask[i] or np.isnan(probs[i, 0]):
                    continue
                state, _, unc = labels_at(clip.intervals, float(t), guard_s)
                if unc or state is None or state not in info.classes:
                    continue
                a = acc[mode]
                a["y"].append(info.classes.index(state))
                a["pred"].append(int(np.nanargmax(probs[i])))
                a["score"].append(float(probs[i, k]) if k is not None else 0.0)
                if mode == "temporal":
                    a["raw"].append(tl.temporal_logits[i])
            ev, fa = event_metrics(times[mask], active[mask], pulps, tolerance_s)
            events[mode] += ev
            false_alarms[mode] += len(fa)
            activations[mode] += len(rising_edges(times[mask], active[mask]))
            row[f"{mode}_detectados"] = sum(e.detected for e in ev)
            row[f"{mode}_falsas"] = len(fa)
        per_clip.append(row)
        _plot(clip, tl, info, out_dir / "figuras" / f"{Path(clip.name).stem}.png", mask, split)
    result = {
        "particion": split, "creado_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "modelo": info.name, "backend": bundle.backend, "clips": len(selected),
        "horas_evaluadas": round(seconds / 3600, 3), "turno_h": shift_h,
        "tolerancia_s": tolerance_s, "margen_transicion_s": guard_s,
        "cuadros_sin_opinion": no_opinion, "por_clip": per_clip,
    }
    for mode in ("temporal", "base"):
        a = acc[mode]
        y, pred = np.array(a["y"], int), np.array(a["pred"], int)
        ev = events[mode]
        lat = [e.latency_s for e in ev if e.detected]
        shifts = seconds / (shift_h * 3600) if seconds else 0
        score, pos = np.array(a["score"]), y == k if k is not None else np.zeros(len(y), bool)
        thr = info.alarm.on_threshold
        acts = activations[mode]
        r = {
            "umbral": thr,
            "con_umbral": prf(score, pos, thr) if len(y) and k is not None else {},
            "roc_auc_pulpeo": roc_auc(score, pos) if len(y) and k is not None else None,
            "activaciones": acts,
            "precision_eventos": (acts - false_alarms[mode]) / acts if acts else None,
            "ventanas": int(len(y)),
            "por_clase": per_class(y, pred, info.classes) if len(y) else {},
            "matriz_confusion": _confusion(y, pred, len(info.classes)),
            "pr_auc_pulpeo": None if k is None or not len(y) else
            average_precision(np.array(a["score"]), y == k),
            "eventos": len(ev), "eventos_detectados": sum(e.detected for e in ev),
            "fraccion_eventos": (sum(e.detected for e in ev) / len(ev)) if ev else None,
            "latencia_mediana_s": float(np.median(lat)) if lat else None,
            "falsas_alarmas": false_alarms[mode],
            "falsas_por_turno": (false_alarms[mode] / shifts) if shifts else None,
        }
        if mode == "temporal" and a["raw"]:
            raw = np.array(a["raw"])
            r["ece"] = {"antes": expected_calibration_error(softmax(raw), y),
                        "despues": expected_calibration_error(softmax(raw, info.temperature), y)}
        result[mode] = r
        if k is not None and len(y):
            _plot_pr(np.array(a["score"]), y == k, out_dir / "figuras" / f"pr_{mode}.png")
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    (out_dir / "resumen.md").write_text(summary_markdown(result, info.classes),
                                        encoding="utf-8")
    return result


def _clip_in_split(clip: ClipData, split: str) -> bool:
    return split in clip.split_names


def _covered(times: np.ndarray, mask: np.ndarray) -> float:
    if len(times) < 2:
        return 0.0
    dt = np.diff(times, append=times[-1])
    return float(np.sum(dt[mask]))


def _confusion(y, pred, n) -> list[list[int]]:
    from pulpeo.training.metrics import confusion

    return confusion(y, pred, n).tolist() if len(y) else []


def _fmt(v, pct=False, dec=2) -> str:
    if v is None:
        return "—"
    return f"{100 * v:.1f} %" if pct else f"{v:.{dec}f}"


def summary_markdown(r: dict, classes: list[str]) -> str:
    """Tablas de resultados en Markdown."""
    lines = [f"# Evaluación — modelo `{r['modelo']}`, partición {r['particion']}",
             "", f"- Clips: {r['clips']} · horas evaluadas: {r['horas_evaluadas']:.2f} · "
             f"motor: {r['backend']} · turno de {r['turno_h']:g} h · tolerancia "
             f"{r['tolerancia_s']:g} s", "",
             "| Detector | Umbral | F2 pulpeo | F1 pulpeo | PR-AUC | ROC-AUC | "
             "Eventos con alarma | Latencia mediana | Falsas alarmas / turno | "
             "ECE (antes → después) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for mode, name in (("base", "Línea base: CNN + media en la ventana"),
                       ("temporal", "CNN + modelo temporal")):
        m = r[mode]
        cu = m.get("con_umbral") or {}
        ev = f"{m['eventos_detectados']}/{m['eventos']}" if m["eventos"] else "—"
        lat = "—" if m["latencia_mediana_s"] is None else f"{m['latencia_mediana_s']:.1f} s"
        ece = m.get("ece")
        ece_s = "—" if not ece else f"{ece['antes']:.3f} → {ece['despues']:.3f}"
        lines.append(f"| {name} | {_fmt(m.get('umbral'))} | {_fmt(cu.get('f2'))} | "
                     f"{_fmt(cu.get('f1'))} | {_fmt(m['pr_auc_pulpeo'])} | "
                     f"{_fmt(m.get('roc_auc_pulpeo'))} | {ev} | {lat} | "
                     f"{_fmt(m['falsas_por_turno'])} | {ece_s} |")
    lines += ["", "**Por clase (modelo temporal):**", "",
              "| Clase | Precisión | Exhaustividad | F1 | Soporte (ventanas) |",
              "|---|---|---|---|---|"]
    for c, v in r["temporal"]["por_clase"].items():
        lines.append(f"| {c} | {_fmt(v['precision'])} | {_fmt(v['exhaustividad'])} | "
                     f"{_fmt(v['f1'])} | {v['soporte']} |")
    lines += ["", "**Matriz de confusión (filas: real; columnas: predicho):**", "",
              "| | " + " | ".join(classes) + " |", "|---" * (len(classes) + 1) + "|"]
    for c, row in zip(classes, r["temporal"]["matriz_confusion"] or [], strict=False):
        lines.append(f"| {c} | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def _plot(clip: ClipData, tl: Timeline, info, path: Path, mask: np.ndarray, split: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = info.pulpeo_index
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 3.6), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 4]})
    for iv in clip.intervals:
        if iv.family in ("estado", "incierto"):
            ax0.axvspan(iv.start_s, iv.end_s, color=CLASS_COLORS.get(iv.label, "#999"),
                        alpha=0.85, lw=0)
    ax0.set_yticks([])
    ax0.set_ylabel("Etiqueta", rotation=0, ha="right", va="center", fontsize=8)
    t = tl.times
    if k is not None:
        ax1.plot(t, tl.base_probs[:, k], color="#8b95a7", lw=1, label="Línea base (CNN)")
        ax1.plot(t, tl.probs[:, k], color="#e5484d", lw=1.4, label="Modelo temporal")
        ax1.axhline(info.alarm.on_threshold, color="#e5484d", ls="--", lw=0.8)
        ax1.axhline(info.alarm.off_threshold, color="#e5484d", ls=":", lw=0.8)
        ax1.fill_between(t, 0, 1, where=tl.alarm, color="#e5484d", alpha=0.12, step="post",
                         label="Alarma")
    if not mask.all():
        ax1.fill_between(t, 0, 1, where=~mask, color="#000", alpha=0.06, step="post",
                         label=f"Fuera de «{split}»")
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("P(pulpeo)")
    ax1.set_xlabel("Tiempo en el clip [s]")
    ax1.legend(loc="upper right", fontsize=7, ncol=4, frameon=False)
    ax0.set_title(clip.name, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_pr(scores: np.ndarray, positive: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not positive.any():
        return
    rec, prec = pr_curve(scores, positive)
    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.plot(rec, prec, color="#e5484d")
    ax.set_xlabel("Exhaustividad")
    ax.set_ylabel("Precisión")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Pulpeo — PR-AUC {average_precision(scores, positive):.3f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
