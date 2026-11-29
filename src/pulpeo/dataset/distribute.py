"""Reparto de los videos etiquetados en entrenamiento, validación y prueba.

La unidad que se reparte es el video de 10 minutos completo, para que cuadros casi idénticos
no queden a ambos lados de la partición.

Método por defecto (``metodo="busqueda"``):

1. Cada video pertenece a un estrato: su cámara y su noche de grabación. Dentro de cada
   estrato se fija cuántos videos van a cada partición (60/20/20 por defecto), así que todas
   las noches y cámaras aparecen en las tres particiones.
2. Se sortean muchos repartos al azar que cumplan esas cantidades (semilla fija) y se elige
   el que mejor iguala, en cada partición, la proporción de:
   - pulpeos (en total y por estrato);
   - pulpeos cortos, medios y largos (cortes en los terciles de la duración);
   - segundos de pulpeo y horas de video.

Así las tres particiones tienen pulpeos en la misma proporción, y no solo en cantidad:
también eventos breves y largos, de todas las noches.

El método anterior (``metodo="voraz"``) asigna primero los videos con más pulpeos a la
partición más lejos de su meta. Se conserva porque con él se armó el conjunto ``v2``.

Otras reglas:

- El reparto es incremental: un video ya asignado no cambia, salvo con ``rehacer=True``.
- ``hueco=True`` descarta (pasa a ``reserva``) un video entre dos contiguos de particiones
  distintas; la alternativa más barata es el margen en segundos de ``dataset split``.
- Los eventos guardados por el panel (clips de ~10 s) no se mueven y van solo a
  entrenamiento: los eligió el propio modelo, así que evaluarlos sesgaría las métricas. Se
  excluyen si vienen de una cámara de archivo o se solapan con validación o prueba.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from pulpeo.dataset.clips import VIDEO_EXTENSIONS
from pulpeo.dataset.extract import clip_duration, clip_info
from pulpeo.dataset.labels import excluded, labels_path_for, read_labels
from pulpeo.dataset.layout import (
    EVENTS_DIR,
    EXCLUDED,
    LABELED_DIR,
    PARTITIONS_DIR,
    RESERVE,
    SPLITS,
    file_sources,
    load_registry,
    location,
    move_video,
    now_iso,
    partition_of_folder,
    save_registry,
)

CONTIGUOUS_GAP_S = 120.0  # dos videos de una cámara son contiguos si entre ellos hay menos
# Pesos del puntaje de la búsqueda: la cantidad de pulpeos pesa más que el resto.
WEIGHTS = {"pulpeos": 3.0, "cortos": 1.0, "medios": 1.0, "largos": 1.0, "seg_pulpeo": 1.0,
           "horas": 1.0, "estrato": 1.0}


@dataclass
class Video:
    name: str
    path: Path
    kind: str  # "clip" | "evento"
    camera: str
    start: datetime | None  # UTC
    duration_s: float
    pulps: int
    pulp_s: float
    fixed: str | None = None  # partición ya asignada (no cambia)
    split: str | None = None
    reason: str = ""
    source_kind: str = ""
    locked: bool = False  # lo usa una cámara de archivo: no se mueve ni cambia de partición
    durs: list[float] = field(default_factory=list)  # duración de cada pulpeo [s]

    @property
    def end(self) -> datetime | None:
        return None if self.start is None else self.start + timedelta(seconds=self.duration_s)

    @property
    def night(self) -> str:
        """Fecha de la noche de grabación: un turno que cruza la medianoche es una sola noche."""
        if self.start is None:
            return "?"
        return (self.start.astimezone() - timedelta(hours=12)).date().isoformat()

    @property
    def stratum(self) -> str:
        return f"{self.camera}/{self.night}"


@dataclass
class Plan:
    videos: list[Video]
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (nombre, motivo)
    params: dict = field(default_factory=dict)

    def summary(self) -> dict:
        cuts = self.params.get("cortes_s") or (1.0, 5.0)
        out: dict[str, dict] = {}
        for v in self.videos:
            row = out.setdefault(v.split or "sin_asignar",
                                 {"videos": 0, "eventos_panel": 0, "pulpeos": 0, "cortos": 0,
                                  "medios": 0, "largos": 0, "seg_pulpeo": 0.0, "horas": 0.0,
                                  "nuevos": 0})
            row["videos" if v.kind == "clip" else "eventos_panel"] += 1
            row["pulpeos"] += v.pulps
            c, m, lg = _bin_counts(v.durs, cuts)
            row["cortos"] += c
            row["medios"] += m
            row["largos"] += lg
            row["seg_pulpeo"] = round(row["seg_pulpeo"] + v.pulp_s, 1)
            row["horas"] = round(row["horas"] + v.duration_s / 3600, 2)
            row["nuevos"] += v.kind == "clip" and v.fixed is None
        return out

    def by_stratum(self) -> dict[str, dict[str, list[int]]]:
        """``{estrato: {partición: [videos, pulpeos]}}`` de los clips."""
        out: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for v in self.videos:
            if v.kind == "clip" and v.split:
                cell = out[v.stratum][v.split]
                cell[0] += 1
                cell[1] += v.pulps
        return {k: dict(d) for k, d in sorted(out.items())}

    def moves(self, data_root: Path) -> list[tuple[Video, Path]]:
        """(video, carpeta de destino) de cada clip que cambia de carpeta."""
        out = []
        for v in self.videos:
            if v.kind != "clip" or v.split is None or v.locked:
                continue
            dest = data_root / PARTITIONS_DIR / v.split
            if v.path.parent.resolve() != dest.resolve():
                out.append((v, dest))
        return out


def _bin_counts(durs: list[float], cuts: tuple[float, float]) -> tuple[int, int, int]:
    short = sum(d < cuts[0] for d in durs)
    long_ = sum(d >= cuts[1] for d in durs)
    return short, len(durs) - short - long_, long_


def _utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.astimezone(UTC)  # sin zona: hora local del equipo que grabó (la de este equipo)


def _labels(video: Path) -> tuple[list[float], bool]:
    """(duración de cada pulpeo, tiene etiquetas) según el CSV junto al video."""
    csv_path = labels_path_for(video)
    if not csv_path.is_file():
        return [], False
    ivs = [iv for iv in read_labels(csv_path).intervals if iv.clip == video.resolve()]
    return [iv.end_s - iv.start_s for iv in ivs if iv.label == "pulpeo"], bool(ivs)


def collect(data_root: Path, cameras_dir: Path | None = None) -> tuple[list[Video], list]:
    """Videos etiquetados de ``data/`` (clips y eventos) con su partición actual."""
    data_root = data_root.resolve()
    reg = load_registry(data_root)["videos"]
    in_use = file_sources(cameras_dir) if cameras_dir is not None else set()
    videos, skipped = [], []
    for p in sorted(data_root.rglob("*")):
        if p.suffix.lower() not in VIDEO_EXTENSIONS or not p.is_file():
            continue
        rel = p.relative_to(data_root)
        if excluded(rel.parts):
            continue
        loc = location(p, data_root)
        if loc == "otra":
            continue  # p. ej. data/Testing: fuera de la organización
        durs, labeled = _labels(p)
        if not labeled:
            continue
        info = clip_info(p)
        camera = info.camera_id or info.name_camera or "?"
        if loc == "evento":
            meta = _event_meta(p)
            videos.append(Video(p.name, p, "evento", camera, _utc(info.start),
                                float(meta.get("duration_s") or clip_duration(p) or 10.0),
                                len(durs), sum(durs), source_kind=meta.get("fuente_tipo", ""),
                                durs=durs))
            continue
        fixed = partition_of_folder(p, data_root)
        locked = p.resolve() in in_use
        if locked:
            skipped.append((p.name, "lo usa una cámara de archivo: no se mueve ni cambia de "
                                    "partición"))
        if fixed is None and reg.get(p.name, {}).get("particion") in (*SPLITS, RESERVE):
            fixed = reg[p.name]["particion"]  # registrado pero fuera de su carpeta: se repone
        duration = clip_duration(p) or 600.0
        videos.append(Video(p.name, p, "clip", camera, _utc(info.start), duration, len(durs),
                            sum(durs), fixed=fixed, split=fixed, locked=locked, durs=durs))
    return videos, skipped


def _event_meta(video: Path) -> dict:
    meta = video.with_suffix("").with_name(video.with_suffix("").name + ".meta.json")
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _runs(clips: list[Video]) -> list[list[Video]]:
    """Secuencias de videos contiguos de una misma cámara, en orden temporal."""
    by_cam: dict[str, list[Video]] = defaultdict(list)
    for v in clips:
        by_cam[v.camera].append(v)
    runs = []
    for cam in sorted(by_cam):
        vs = sorted(by_cam[cam], key=lambda v: (v.start or datetime.min.replace(tzinfo=UTC),
                                                v.name))
        run = [vs[0]]
        for prev, cur in zip(vs, vs[1:], strict=False):
            if _contiguous(prev, cur):
                run.append(cur)
            else:
                runs.append(run)
                run = [cur]
        runs.append(run)
    return runs


def _contiguous(a: Video, b: Video) -> bool:
    if a.start is None or b.start is None or a.camera != b.camera:
        return False
    return abs((b.start - a.end).total_seconds()) <= CONTIGUOUS_GAP_S


def duration_cuts(clips: list[Video]) -> tuple[float, float]:
    """Terciles de la duración de los pulpeos, redondeados a 0,1 s."""
    durs = sorted(d for v in clips for d in v.durs)
    if len(durs) < 3:
        return (1.0, 5.0)
    return (round(durs[len(durs) // 3], 1), round(durs[2 * len(durs) // 3], 1))


def _quotas(n: int, ratios: list[float]) -> list[int]:
    """Reparte ``n`` videos según las proporciones (método del mayor resto)."""
    raw = [r * n for r in ratios]
    q = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - q[i], reverse=True)[:n - sum(q)]:
        q[i] += 1
    return q


def plan(videos: list[Video], ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
         seed: int = 0, hueco: bool = False, tramo: int = 1,
         test_cameras: tuple[str, ...] = (), include_file_events: bool = False,
         metodo: str = "busqueda", iteraciones: int = 200000, rehacer: bool = False) -> Plan:
    """Asigna la partición de cada video nuevo (o de todos, con ``rehacer``)."""
    if abs(sum(ratios) - 1.0) > 1e-6 or min(ratios) < 0:
        raise ValueError("Las proporciones deben ser no negativas y sumar 1")
    if tramo < 1:
        raise ValueError("tramo debe ser al menos 1")
    if metodo not in ("busqueda", "voraz"):
        raise ValueError("metodo debe ser 'busqueda' o 'voraz'")
    ratio = dict(zip(SPLITS, ratios, strict=True))
    clips = [v for v in videos if v.kind == "clip"]
    events = [v for v in videos if v.kind == "evento"]
    if rehacer:  # todo se reparte de nuevo, salvo los videos que usa una cámara
        for v in clips:
            if not v.locked:
                v.fixed = v.split = None
    cuts = duration_cuts(clips)
    params = {"metodo": metodo, "proporciones": list(ratios), "semilla": seed, "hueco": hueco,
              "tramo": tramo, "camaras_no_vistas": list(test_cameras),
              "incluir_eventos_archivo": include_file_events, "rehacer": rehacer,
              "cortes_s": list(cuts)}
    if metodo == "voraz":
        _greedy(clips, ratio, seed, tramo, test_cameras)
    else:
        params.update(_search(clips, ratios, seed, iteraciones, test_cameras, cuts))
    if hueco:
        _apply_gap(clips, ratio)
    _assign_events(clips, events, include_file_events)
    return Plan(videos, params=params)


def _search(clips: list[Video], ratios: tuple[float, float, float], seed: int, iters: int,
            test_cameras: tuple[str, ...], cuts: tuple[float, float]) -> dict:
    """Búsqueda aleatoria del reparto más equilibrado, con cupos fijos por estrato."""
    pool = [v for v in clips if v.split != RESERVE]
    if not pool:
        return {"iteraciones": 0}
    strata = sorted({v.stratum for v in pool})
    names = ["pulpeos", "cortos", "medios", "largos", "seg_pulpeo", "horas"] + \
        [f"pulpeos {s}" for s in strata]
    rows = []
    for v in pool:
        c, m, lg = _bin_counts(v.durs, cuts)
        rows.append([v.pulps, c, m, lg, v.pulp_s, v.duration_s / 3600] +
                    [v.pulps if v.stratum == s else 0 for s in strata])
    feats = np.asarray(rows, float)
    w = np.array([WEIGHTS[n] if n in WEIGHTS else WEIGHTS["estrato"] for n in names])
    r = np.asarray(ratios, float)
    target = r[:, None] * feats.sum(axis=0)[None, :]
    active = (target > 0)
    scale = np.where(active, target, 1.0)

    # Cupos de videos nuevos por estrato y partición; los ya asignados cuentan.
    base = np.full(len(pool), -1)
    groups = []
    for s in strata:
        idx = [i for i, v in enumerate(pool) if v.stratum == s]
        new = [i for i in idx if pool[i].fixed is None]
        for i in idx:
            if pool[i].fixed is not None:
                base[i] = SPLITS.index(pool[i].fixed)
        if not new:
            continue
        if pool[new[0]].camera in test_cameras:
            groups.append((np.array(new), [0, 0, len(new)]))
            continue
        want = _quotas(len(idx), list(ratios))
        have = [int(np.sum(base[idx] == k)) for k in range(3)]
        quota = [max(want[k] - have[k], 0) for k in range(3)]
        while sum(quota) > len(new):  # más asignados de lo previsto en alguna partición
            quota[int(np.argmax(quota))] -= 1
        while sum(quota) < len(new):
            quota[int(np.argmax(r * len(idx) - np.array(have) - quota))] += 1
        groups.append((np.array(new), quota))

    rng = np.random.default_rng(seed)
    best_a, best_score, best_err = None, np.inf, None
    for _ in range(max(iters, 1)):
        a = base.copy()
        for idx, (q0, q1, _q2) in groups:
            perm = rng.permutation(idx)
            a[perm[:q0]] = 0
            a[perm[q0:q0 + q1]] = 1
            a[perm[q0 + q1:]] = 2
        onehot = np.eye(3)[a]
        got = onehot.T @ feats
        err = np.where(active, (got - target) / scale, 0.0)
        score = float(np.sum(w * err ** 2))
        if score < best_score:
            best_a, best_score, best_err = a, score, err
    # Mejora local: intercambiar dos videos nuevos del mismo estrato entre particiones
    # mientras el puntaje baje.
    def score_of(a: np.ndarray) -> tuple[float, np.ndarray]:
        got = np.eye(3)[a].T @ feats
        err = np.where(active, (got - target) / scale, 0.0)
        return float(np.sum(w * err ** 2)), err

    swaps, improved = 0, True
    while improved:
        improved = False
        for idx, _ in groups:
            for x in range(len(idx)):
                for y in range(x + 1, len(idx)):
                    i, j = idx[x], idx[y]
                    if best_a[i] == best_a[j]:
                        continue
                    cand = best_a.copy()
                    cand[i], cand[j] = best_a[j], best_a[i]
                    sc, er = score_of(cand)
                    if sc < best_score - 1e-12:
                        best_a, best_score, best_err = cand, sc, er
                        swaps += 1
                        improved = True
    for v, k in zip(pool, best_a, strict=True):
        v.split = SPLITS[k]
    worst = {n: round(float(np.max(np.abs(best_err[:, j]))), 3) for j, n in enumerate(names)}
    return {"iteraciones": iters, "intercambios": swaps, "puntaje": round(best_score, 4),
            "desvio_relativo_max": worst}


def _greedy(clips: list[Video], ratio: dict[str, float], seed: int, tramo: int,
            test_cameras: tuple[str, ...]) -> None:
    """Método voraz (conjunto ``v2``): primero los videos con más pulpeos."""
    counted = [v for v in clips if v.split != RESERVE]
    total_e = sum(v.pulps for v in counted) or 0
    total_d = sum(v.duration_s for v in counted) or 1.0
    cur_e = {s: sum(v.pulps for v in counted if v.split == s) for s in SPLITS}
    cur_d = {s: sum(v.duration_s for v in counted if v.split == s) for s in SPLITS}

    units: list[list[Video]] = []  # tramos de hasta `tramo` videos nuevos contiguos
    for run in _runs(clips):
        cur: list[Video] = []
        for v in run:
            if v.fixed is not None:
                if cur:
                    units.append(cur)
                cur = []
                continue
            cur.append(v)
            if len(cur) == tramo:
                units.append(cur)
                cur = []
        if cur:
            units.append(cur)
    rng = random.Random(seed)
    rng.shuffle(units)
    units.sort(key=lambda u: -sum(v.pulps for v in u))  # estable: empates en orden aleatorio

    def deficit(s: str, e: int) -> tuple[float, float]:
        if ratio[s] == 0:
            return (float("-inf"), float("-inf"))
        te, td = ratio[s] * total_e, ratio[s] * total_d
        de = (te - cur_e[s]) / te if te > 0 else 0.0
        dd = (td - cur_d[s]) / td
        return (de, dd) if e > 0 else (dd, de)

    for u in units:
        e, d = sum(v.pulps for v in u), sum(v.duration_s for v in u)
        s = "prueba" if u[0].camera in test_cameras else max(SPLITS, key=lambda s: deficit(s, e))
        for v in u:
            v.split = s
        cur_e[s] += e
        cur_d[s] += d


def _assign_events(clips: list[Video], events: list[Video], include_file_events: bool) -> None:
    """Eventos: entrenamiento, salvo fuente de archivo o solape con validación/prueba/reserva."""
    held_out = [v for v in clips if v.split in ("validacion", "prueba", RESERVE)
                and v.start is not None]
    gap = timedelta(seconds=CONTIGUOUS_GAP_S)
    for ev in events:
        ev.split, ev.reason = "entrenamiento", ""
        if ev.source_kind == "file" and not include_file_events:
            ev.split, ev.reason = EXCLUDED, "cámara de archivo: repite un video ya grabado"
        elif ev.start is not None and any(ev.start < h.end + gap and h.start - gap < ev.end
                                          for h in held_out):
            ev.split, ev.reason = EXCLUDED, "se solapa en el tiempo con validación o prueba"


def _apply_gap(clips: list[Video], ratio: dict[str, float]) -> None:
    """Entre dos videos contiguos de particiones distintas, uno nuevo pasa a ``reserva``."""
    for run in _runs(clips):
        for a, b in zip(run, run[1:], strict=False):
            if RESERVE in (a.split, b.split) or a.split == b.split:
                continue
            cands = [v for v in (a, b) if v.fixed is None]
            if not cands:
                continue  # frontera entre dos videos ya asignados: se respeta
            # Se descarta el del lado con más datos (normalmente entrenamiento); a igual peso,
            # el que tiene menos pulpeos.
            v = max(cands, key=lambda v: (ratio.get(v.split, 0), -v.pulps))
            v.split, v.reason = RESERVE, "hueco entre particiones"


def apply(p: Plan, data_root: Path, log=print) -> dict:
    """Mueve los clips a ``data/particiones/<partición>/`` y actualiza el registro."""
    data_root = data_root.resolve()
    reg = load_registry(data_root)
    stamp = now_iso()
    moved, failed = 0, []
    for v, dest in p.moves(data_root):
        try:
            v.path = move_video(v.path, dest)
            moved += 1
        except OSError as exc:
            failed.append((v.name, str(exc)))
            log(f"  no se movió {v.name}: {exc}")
            v.split = None
    for v in p.videos:
        if v.split is None:
            continue
        old = reg["videos"].get(v.name, {})
        reg["videos"][v.name] = {
            "ruta": v.path.resolve().relative_to(data_root).as_posix(),
            "tipo": v.kind, "particion": v.split, "camara": v.camera, "noche": v.night,
            "inicio_utc": None if v.start is None else v.start.isoformat(timespec="seconds"),
            "duracion_s": round(v.duration_s, 1), "pulpeos": v.pulps,
            "seg_pulpeo": round(v.pulp_s, 1), "motivo": v.reason or None,
            "asignado_utc": old.get("asignado_utc") if old.get("particion") == v.split
            else stamp,
        }
    summary = p.summary()
    reg["corridas"].append({"fecha_utc": stamp, **p.params, "movidos": moved,
                            "fallidos": len(failed), "resumen": summary,
                            "por_estrato": p.by_stratum()})
    save_registry(data_root, reg)
    return {"movidos": moved, "fallidos": failed, "resumen": summary}


def organize(data_root: Path, cameras_dir: Path | None = None) -> list[tuple[Path, str]]:
    """Plan de ``dataset organize``: (video, destino) de cada video fuera de su carpeta.

    - etiquetado en la raíz → ``etiquetados/``;
    - sin etiquetas en ``etiquetados/`` → raíz (vuelve a pendientes).
    Los videos que usa una cámara de archivo no se incluyen.
    """
    data_root = data_root.resolve()
    in_use = file_sources(cameras_dir) if cameras_dir is not None else set()
    out = []
    for folder, want_labeled, dest in ((data_root, True, data_root / LABELED_DIR),
                                       (data_root / LABELED_DIR, False, data_root)):
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in VIDEO_EXTENSIONS or not p.is_file():
                continue
            if _labels(p)[1] != want_labeled:
                continue
            if p.resolve() in in_use:
                out.append((p, "en uso"))
                continue
            out.append((p, dest.relative_to(data_root).as_posix() or "."))
    return out


__all__ = ["EVENTS_DIR", "Plan", "Video", "apply", "collect", "duration_cuts", "organize",
           "plan"]
