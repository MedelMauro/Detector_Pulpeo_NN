"""Protocolo de evaluación y comparación de modelos.

Todos los modelos se evalúan sobre las mismas ventanas de los mismos clips, con el umbral
elegido por F2 en validación y la misma alarma (histéresis y retardos):

=====  ==========================================================================
Nivel  Detector
=====  ==========================================================================
A      Rasgos clásicos de la ventana + regresión logística / SVM
B      Rasgos de YOLO del último cuadro + regresión logística / SVM
C      Rasgos de YOLO resumidos en la ventana + regresión logística / SVM
D      Probabilidad de la CNN (YOLO) promediada en la ventana (línea base)
E      YOLO + LSTM / GRU / convolución 1D
=====  ==========================================================================

Las métricas por ventana se calculan con las ventanas etiquetadas (sin las transiciones);
las métricas por evento recorren cada clip completo con la alarma, como en operación.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pulpeo.dataset.labels import labels_at
from pulpeo.detection.alarm import HysteresisAlarm
from pulpeo.detection.calibration import softmax
from pulpeo.detection.model import ModelInfo
from pulpeo.training.features import clip_features, file_hash, load_dataset
from pulpeo.training.metrics import (
    average_precision,
    choose_threshold,
    event_metrics,
    fbeta,
    off_threshold,
    prf,
    roc_auc,
)
from pulpeo.training.stats import (
    binomial_greater,
    bootstrap_indices,
    ci,
    holm,
    p_greater,
)
from pulpeo.training.temporal import Windows, calibrate, fit_temporal, predict, window_indices

SPLITS = ("entrenamiento", "validacion", "prueba")
SPLIT_NAME = {"entrenamiento": "entrenamiento", "validacion": "validación",
              "prueba": "prueba"}
LEVELS = {"A": "Rasgos clásicos (ventana)", "B": "Rasgos de YOLO (un cuadro)",
          "C": "Rasgos de YOLO (ventana)", "D": "YOLO, media en la ventana (línea base)",
          "E": "YOLO + modelo temporal"}


@dataclass
class ClipWin:
    """Ventanas de un clip: índices globales de sus cuadros, etiqueta y partición."""

    name: str
    times: np.ndarray  # (M,) tiempos de los cuadros muestreados [s]
    frame_split: np.ndarray  # (M,) partición de cada cuadro
    ends: np.ndarray  # (N,) cuadro final (local) de cada ventana
    rows: np.ndarray  # (N, pasos) índices globales de los cuadros de cada ventana
    y: np.ndarray  # (N,) índice de clase; -1 sin etiqueta, incierta o en transición
    split: np.ndarray  # (N,) partición de cada ventana
    pulps: dict[str, list[tuple[float, float]]]  # pulpeos etiquetados por partición
    g0: int = 0  # primera ventana del clip en el arreglo global


@dataclass
class Experiment:
    info: ModelInfo
    clips: list[ClipWin]
    emb: np.ndarray  # (M_total, 1280) rasgos de la CNN
    cnn_logits: np.ndarray  # (M_total, C)
    classic: np.ndarray | None = None  # (M_total, d) rasgos clásicos
    rows: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.int64))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    split: np.ndarray = field(default_factory=lambda: np.zeros(0, object))

    @property
    def k(self) -> int:
        return self.info.pulpeo_index

    def windows(self, split: str, feats: np.ndarray | None = None,
                clip_ids: list[int] | None = None) -> Windows:
        """Ventanas etiquetadas de una partición (opcionalmente, solo de algunos clips)."""
        m = (self.split == split) & (self.y >= 0)
        if clip_ids is not None:
            allowed = np.zeros(len(self.y), bool)
            for c in clip_ids:
                cw = self.clips[c]
                allowed[cw.g0:cw.g0 + len(cw.y)] = True
            m &= allowed
        return Windows(self.emb if feats is None else feats, self.rows[m], self.y[m])


def load_experiment(model_dir: Path, dataset_dir: Path, guard_s: float | None = None,
                    with_classic: bool = True, log=print) -> Experiment:
    """Rasgos de todos los clips (desde la caché) y sus ventanas, como en ``train temporal``."""
    from pulpeo.training.classic import ClassicEncoder
    from pulpeo.training.cnn import TorchEncoder

    info = ModelInfo.load(model_dir)
    if guard_s is None:
        guard_s = float(info.training.get("temporal", {}).get("margen_transicion_s", 1.0))
    _, clips = load_dataset(dataset_dir)
    enc = TorchEncoder(model_dir / "cnn.pt")
    tag = f"torch:{file_hash(model_dir / 'cnn.pt')}"
    cenc = ClassicEncoder() if with_classic else None
    embs, logits, classics, out = [], [], [], []
    offset = gw = 0
    log(f"Rasgos de {len(clips)} clips ({info.sample_fps:g} FPS; caché en "
        f"{model_dir / 'rasgos'})")
    for clip in clips:
        times, emb, lg = clip_features(clip, enc, info.sample_fps,
                                       model_dir / "rasgos" / "torch", tag)
        if cenc is not None:
            cenc.reset()
            ct, cf, _ = clip_features(clip, cenc, info.sample_fps,
                                      model_dir / "rasgos" / "clasicos", "clasicos:v1")
            if len(ct) != len(times) or not np.allclose(ct, times):
                raise ValueError(f"{clip.name}: los rasgos clásicos no calzan con los de la CNN")
            classics.append(cf)
        ends, rows = window_indices(times, info)
        ends = np.asarray(ends, np.int64)
        y = np.full(len(ends), -1, np.int64)
        for j, i in enumerate(ends):
            state, _, unc = labels_at(clip.intervals, float(times[i]), guard_s)
            if not unc and state in info.classes:
                y[j] = info.classes.index(state)
        fsplit = np.array([clip.split_at(float(t)) for t in times], object)
        pulps: dict[str, list] = {}
        for iv in clip.intervals:
            if iv.label == "pulpeo":
                pulps.setdefault(clip.split_at(iv.start_s), []).append((iv.start_s, iv.end_s))
        out.append(ClipWin(clip.name, times, fsplit, ends, rows + offset, y,
                           fsplit[ends] if len(ends) else np.zeros(0, object), pulps, gw))
        embs.append(emb.astype(np.float32))
        logits.append(lg.astype(np.float32))
        offset += len(times)
        gw += len(ends)
    ex = Experiment(info, out, np.concatenate(embs), np.concatenate(logits),
                    np.concatenate(classics) if classics else None)
    ex.rows = np.concatenate([c.rows for c in out])
    ex.y = np.concatenate([c.y for c in out])
    ex.split = np.concatenate([c.split for c in out])
    for s in SPLITS:
        m = (ex.split == s) & (ex.y >= 0)
        log(f"  {s}: {int(m.sum())} ventanas etiquetadas, "
            f"{int(np.sum(ex.y[m] == ex.k))} de pulpeo")
    return ex


# -- detectores ---------------------------------------------------------------------------
@dataclass
class Detector:
    name: str
    level: str
    p: np.ndarray  # probabilidad de pulpeo de todas las ventanas (arreglo global)
    threshold: float = 0.5
    fit_s: float = 0.0
    params: int | None = None
    notes: dict = field(default_factory=dict)


def _sk_level(ex: Experiment, name: str, level: str, x: np.ndarray, kind: str,
              reduce: int | None, seed: int) -> Detector:
    from pulpeo.training.classic import SkDetector

    k = ex.k
    tr = (ex.split == "entrenamiento") & (ex.y >= 0)
    va = (ex.split == "validacion") & (ex.y >= 0)
    t0 = time.perf_counter()
    det = SkDetector(kind, reduce, seed).fit(x[tr], ex.y[tr] == k, x[va], ex.y[va] == k)
    p = det.predict_proba(x)
    return Detector(name, level, p, fit_s=time.perf_counter() - t0)


def classical_detectors(ex: Experiment, seed: int = 0, log=print) -> list[Detector]:
    """Niveles A, B y C (regresión logística y SVM)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    from pulpeo.training.classic import window_stats

    tr_frames = np.unique(ex.rows[(ex.split == "entrenamiento") & (ex.y >= 0)])
    sets = []
    if ex.classic is not None:
        sets.append(("A", "Clásicos", window_stats(ex.classic, ex.rows), None))
    d = ex.emb.shape[1]
    sets.append(("B", "YOLO cuadro", ex.emb[ex.rows[:, -1]], min(64, d)))
    sc = StandardScaler().fit(ex.emb[tr_frames])
    pca = PCA(min(32, d), random_state=seed).fit(sc.transform(ex.emb[tr_frames]))
    reduced = pca.transform(sc.transform(ex.emb)).astype(np.float32)
    sets.append(("C", "YOLO ventana", window_stats(reduced, ex.rows), None))
    out = []
    for level, label, x, reduce in sets:
        for kind, kname in (("lr", "regresión logística"), ("svm", "SVM RBF")):
            log(f"  {level}: {label} + {kname} ({x.shape[1]} rasgos)")
            out.append(_sk_level(ex, f"{label} + {kname}", level, x, kind, reduce, seed))
    return out


def baseline_detector(ex: Experiment) -> Detector:
    """Nivel D: media de la probabilidad de la CNN en la ventana (sin modelo temporal)."""
    p = softmax(ex.cnn_logits)[:, ex.k]
    return Detector("YOLO, media en la ventana", "D", p[ex.rows].mean(axis=1))


def temporal_detector(ex: Experiment, arch: str, seed: int = 0, loss: str = "ponderada",
                      beta: float = 2.0, train_clips: list[int] | None = None,
                      log=print, **kw) -> tuple[Detector, dict]:
    """Nivel E: entrena el modelo temporal (sin guardarlo) y predice todas las ventanas."""
    sets = {"entrenamiento": ex.windows("entrenamiento", clip_ids=train_clips),
            "validacion": ex.windows("validacion")}
    t0 = time.perf_counter()
    model, rep = fit_temporal(sets, ex.info, arch, seed=seed, loss=loss, beta=beta,
                              log=lambda *_: None, **kw)
    cal = calibrate(model, sets, ex.info, beta, rep["dispositivo"], log=lambda *_: None)
    fit_s = time.perf_counter() - t0
    allw = Windows(ex.emb, ex.rows, np.zeros(len(ex.rows), np.int64))
    lg = predict(model, allw, rep["dispositivo"])
    p = softmax(lg, cal["temperatura"])[:, ex.k]
    n_params = sum(int(v.numel()) for v in model.parameters())
    name = {"lstm": "YOLO + LSTM", "gru": "YOLO + GRU", "conv1d": "YOLO + conv. 1D"}[arch]
    log(f"  E: {name} (pérdida {loss}, semilla {seed}): {rep['epocas']} épocas, "
        f"mejor {rep['mejor_epoca']}, F{beta:g} val {rep['mejor_val']:.3f}")
    return Detector(name, "E", p, fit_s=fit_s, params=n_params,
                    notes={"temperatura": cal["temperatura"], "logits": lg}), {**rep, **cal}


# -- evaluación ---------------------------------------------------------------------------
@dataclass
class ClipStats:
    """Lo necesario para recalcular las métricas de un clip en el *bootstrap*."""

    vp: int
    fp: int
    fn: int
    scores: np.ndarray
    positive: np.ndarray
    events: int
    detected: int
    activations: int
    false: int
    seconds: float
    latencies: list[float]


def alarm_track(times: np.ndarray, p: np.ndarray, on: float, off: float, on_delay: float,
                off_delay: float) -> np.ndarray:
    alarm = HysteresisAlarm(on, off, on_delay, off_delay)
    return np.array([alarm.update(float(t), None if np.isnan(v) else float(v)).active
                     for t, v in zip(times, p, strict=True)], bool)


def clip_stats(ex: Experiment, det: Detector, split: str, on_delay: float, off_delay: float,
               tolerance_s: float = 30.0) -> list[ClipStats]:
    out = []
    thr = det.threshold
    off = off_threshold(thr)
    for cw in ex.clips:
        wmask = cw.split == split
        if not wmask.any():
            continue
        pw = det.p[cw.g0:cw.g0 + len(cw.y)]
        lab = wmask & (cw.y >= 0)
        pos = cw.y[lab] == ex.k
        s = pw[lab]
        pred = s >= thr
        # alarma en el tiempo: cada cuadro con ventana tiene probabilidad; los demás, sin opinión
        pf = np.full(len(cw.times), np.nan)
        pf[cw.ends] = pw
        active = alarm_track(cw.times, pf, thr, off, on_delay, off_delay)
        fm = cw.frame_split == split
        ev, false = event_metrics(cw.times[fm], active[fm], cw.pulps.get(split, []),
                                  tolerance_s)
        a = active[fm]
        acts = int(np.sum(a & ~np.concatenate([[False], a[:-1]])))
        dt = np.diff(cw.times, append=cw.times[-1])
        out.append(ClipStats(int(np.sum(pred & pos)), int(np.sum(pred & ~pos)),
                             int(np.sum(~pred & pos)), s, pos, len(ev),
                             sum(e.detected for e in ev), acts, len(false),
                             float(np.sum(dt[fm])),
                             [e.latency_s for e in ev if e.detected]))
    return out


def summarize(cs: list[ClipStats], beta: float = 2.0, shift_h: float = 12.0) -> dict:
    """Métricas de un conjunto de clips (también para cada réplica del *bootstrap*)."""
    vp, fp, fn = (sum(getattr(c, a) for c in cs) for a in ("vp", "fp", "fn"))
    if vp + fn == 0:  # sin pulpeos (p. ej., una réplica que solo sorteó clips sin pulpeo):
        nan = float("nan")  # la métrica no está definida y la réplica no cuenta
        prec = rec = nan
    else:
        prec = vp / (vp + fp) if vp + fp else 0.0
        rec = vp / (vp + fn)
    ev = sum(c.events for c in cs)
    det = sum(c.detected for c in cs)
    acts = sum(c.activations for c in cs)
    false = sum(c.false for c in cs)
    hours = sum(c.seconds for c in cs) / 3600
    erec = det / ev if ev else float("nan")
    eprec = (acts - false) / acts if acts else float("nan")
    lat = [x for c in cs for x in c.latencies]
    fb = (lambda b: float("nan")) if not np.isfinite(rec) else \
        (lambda b: fbeta(prec, rec, b))
    return {"precision": prec, "exhaustividad": rec, "f0_5": fb(0.5), "f1": fb(1.0),
            "f2": fb(2.0),
            "vp": vp, "fp": fp, "fn": fn,
            "eventos": ev, "eventos_detectados": det, "exhaustividad_eventos": erec,
            "activaciones": acts, "falsas": false, "precision_eventos": eprec,
            "f2_eventos": fbeta(eprec, erec, 2.0) if ev and acts else float("nan"),
            "horas": hours, "falsas_por_turno": false / (hours / shift_h) if hours else None,
            "latencia_mediana_s": float(np.median(lat)) if lat else None}


def threshold_free(cs: list[ClipStats], roc: bool = True) -> dict:
    s = np.concatenate([c.scores for c in cs]) if cs else np.zeros(0)
    y = np.concatenate([c.positive for c in cs]) if cs else np.zeros(0, bool)
    return {"pr_auc": average_precision(s, y), "roc_auc": roc_auc(s, y) if roc else None,
            "prevalencia": float(y.mean()) if len(y) else None, "ventanas": int(len(y))}


def choose_thresholds(ex: Experiment, dets: list[Detector], beta: float = 2.0) -> None:
    va = (ex.split == "validacion") & (ex.y >= 0)
    for d in dets:
        d.threshold = choose_threshold(d.p[va], ex.y[va] == ex.k, beta)


def evaluate_split(ex: Experiment, dets: list[Detector], split: str, on_delay: float,
                   off_delay: float, n_boot: int = 2000, m0: float = 0.5,
                   alpha: float = 0.05, chosen: str | None = None, seed: int = 0,
                   tolerance_s: float = 30.0, shift_h: float = 12.0) -> dict:
    """Métricas, intervalos de 95 % y pruebas de hipótesis de todos los detectores."""
    stats = {d.name: clip_stats(ex, d, split, on_delay, off_delay, tolerance_s) for d in dets}
    n_clips = len(next(iter(stats.values())))
    boot = bootstrap_indices(n_clips, n_boot, seed)
    rows, reps = [], {}
    for d in dets:
        cs = stats[d.name]
        m = {**summarize(cs, shift_h=shift_h), **threshold_free(cs)}
        f2b = np.array([summarize([cs[i] for i in b])["f2"] for b in boot])
        pab = np.array([threshold_free([cs[i] for i in b], roc=False)["pr_auc"] or np.nan
                        for b in boot])
        erb = np.array([summarize([cs[i] for i in b])["exhaustividad_eventos"] for b in boot])
        reps[d.name] = f2b
        m["replicas_validas"] = int(np.isfinite(f2b).sum())
        m.update({"nivel": d.level, "modelo": d.name, "umbral": d.threshold,
                  "f2_ic95": ci(f2b), "pr_auc_ic95": ci(pab), "exh_eventos_ic95": ci(erb),
                  "p_f2_mayor_m0": p_greater(f2b, m0),
                  "p_eventos_mayor_m0": binomial_greater(m["eventos_detectados"],
                                                         m["eventos"], m0),
                  "entrenamiento_s": round(d.fit_s, 1), "parametros": d.params})
        rows.append(m)
    result = {"particion": split, "clips": n_clips, "bootstrap": n_boot, "m0": m0,
              "alfa": alpha, "modelos": rows}
    if chosen:
        others = [d.name for d in dets if d.name != chosen]
        diffs = {o: reps[chosen] - reps[o] for o in others}
        praw = [p_greater(diffs[o], 0.0) for o in others]
        padj = holm(praw)
        result["elegido"] = chosen
        result["comparaciones"] = [
            {"contra": o, "dif_f2": next(r["f2"] for r in rows if r["modelo"] == chosen)
             - next(r["f2"] for r in rows if r["modelo"] == o),
             "dif_f2_ic95": ci(diffs[o]), "p": pr, "p_holm": pa, "significativo": pa < alpha}
            for o, pr, pa in zip(others, praw, padj, strict=True)]
    return result


# -- informes -----------------------------------------------------------------------------
def _f(v, d=2) -> str:
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def _ci(t) -> str:
    return "—" if t is None or not np.all(np.isfinite(t)) else f"[{t[0]:.2f}; {t[1]:.2f}]"


def es_decimal(md: str) -> str:
    """Formato de la tesis: coma decimal y espacio antes de «%» (las tablas se copian tal cual)."""
    import re

    md = re.sub(r"(?<=\d)\.(?=\d)", ",", md)
    return re.sub(r"(?<=\d)%", " %", md)


def _p(v) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return "< 0,001" if v < 0.001 else f"{v:.3f}".replace(".", ",")


def comparison_markdown(r: dict, title: str) -> str:
    lines = [f"### {title}", "",
             f"Partición: **{SPLIT_NAME.get(r['particion'], r['particion'])}** · "
             f"{r['clips']} clips · *bootstrap* por clips "
             f"con {r['bootstrap']} réplicas · umbral de cada modelo elegido por F2 en "
             "validación.", "",
             "| Nivel | Modelo | Umbral | Precisión | Exhaustividad | F2 [IC 95 %] | F1 | "
             "PR-AUC [IC 95 %] | ROC-AUC | Eventos con alarma | Falsas / turno |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in r["modelos"]:
        star = "**" if m["modelo"] == r.get("elegido") else ""
        lines.append(
            f"| {m['nivel']} | {star}{m['modelo']}{star} | {m['umbral']:.2f} | "
            f"{_f(m['precision'])} | {_f(m['exhaustividad'])} | {star}{_f(m['f2'])}{star} "
            f"{_ci(m['f2_ic95'])} | {_f(m['f1'])} | {_f(m['pr_auc'])} {_ci(m['pr_auc_ic95'])} | "
            f"{_f(m['roc_auc'])} | {m['eventos_detectados']}/{m['eventos']} | "
            f"{_f(m['falsas_por_turno'], 0)} |")
    prev = r["modelos"][0].get("prevalencia")
    lines += ["", f"Prevalencia de pulpeo (PR-AUC de un clasificador al azar): {_f(prev, 4)}."]
    nv = r["modelos"][0].get("replicas_validas", r["bootstrap"])
    if nv < r["bootstrap"]:
        lines.append(f"Se descartaron {r['bootstrap'] - nv} réplicas que no sortearon ningún "
                     "clip con pulpeo (el F2 no está definido sin positivos).")
    if r["clips"] < 10:
        lines.append(f"> **Advertencia:** solo {r['clips']} clips. Con tan pocos grupos, el "
                     "*bootstrap* por clips subestima la variabilidad: los intervalos y los "
                     "valores p son optimistas. Se necesitan al menos ~10 clips (idealmente de "
                     "días distintos) en la partición.")
    return "\n".join(lines) + "\n"


def hypothesis_markdown(r: dict) -> str:
    m0, a = r["m0"], r["alfa"]
    ch = next(m for m in r["modelos"] if m["modelo"] == r["elegido"])
    lines = [f"### Pruebas de hipótesis ({SPLIT_NAME.get(r['particion'], r['particion'])}; "
             f"α = {a:g}, valor de referencia "
             f"m₀ = {m0:g})", "",
             "| Hipótesis nula (H₀) | Método | Estadístico | Valor p | Decisión |",
             "|---|---|---|---|---|",
             f"| F2 por ventana del modelo elegido ≤ {m0:g} | *Bootstrap* por clips "
             f"(unilateral) | F2 = {_f(ch['f2'])} {_ci(ch['f2_ic95'])} | "
             f"{_p(ch['p_f2_mayor_m0'])} | "
             f"{'Se rechaza H₀' if ch['p_f2_mayor_m0'] < a else 'No se rechaza H₀'} |",
             f"| Exhaustividad por evento del modelo elegido ≤ {m0:g} | Binomial exacta "
             f"(unilateral) | {ch['eventos_detectados']} de {ch['eventos']} eventos | "
             f"{_p(ch['p_eventos_mayor_m0'])} | "
             f"{'Se rechaza H₀' if ch['p_eventos_mayor_m0'] < a else 'No se rechaza H₀'} |"]
    for c in r.get("comparaciones", []):
        lines.append(
            f"| F2 de «{r['elegido']}» ≤ F2 de «{c['contra']}» | *Bootstrap* pareado, Holm | "
            f"ΔF2 = {c['dif_f2']:+.2f} {_ci(c['dif_f2_ic95'])} | {_p(c['p_holm'])} | "
            f"{'Se rechaza H₀' if c['significativo'] else 'No se rechaza H₀'} |")
    return "\n".join(lines) + "\n"


def beta_markdown(ex: Experiment, det: Detector) -> str:
    va = (ex.split == "validacion") & (ex.y >= 0)
    pos = ex.y[va] == ex.k
    lines = ["### Sensibilidad a β (modelo elegido, validación)", "",
             "| β | β² (peso de la exhaustividad en la fórmula) | Umbral que maximiza Fβ | "
             "Precisión | "
             "Exhaustividad | Fβ |", "|---|---|---|---|---|---|"]
    for b in (0.5, 1.0, 2.0):
        t = choose_threshold(det.p[va], pos, b)
        m = prf(det.p[va], pos, t, (b,))
        lines.append(f"| {b:g} | {b * b:g} | {t:.2f} | "
                     f"{m['precision']:.2f} | {m['exhaustividad']:.2f} | "
                     f"{m[f'f{b:g}'.replace('.', '_')]:.2f} |")
    return "\n".join(lines) + "\n"


def save_json(path: Path, obj) -> None:
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)

    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=conv),
                    encoding="utf-8")
