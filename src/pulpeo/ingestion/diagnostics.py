"""Diagnóstico de una fuente: metadatos, rendimiento de lectura y calidad temporal.

Lo usan el comando ``pulpeo probe``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from pulpeo.ingestion.base import SourceInfo, VideoSource


@dataclass(frozen=True)
class ProbeReport:
    info: SourceInfo
    frames: int
    elapsed_s: float
    read_fps: float  # cuadros entregados por segundo de reloj
    raw_non_increasing: int  # PTS crudos que no avanzan (retrocesos o repetidos)
    raw_large_gaps: int  # PTS crudos con salto > 3 × mediana
    corrected: int  # cuadros cuya marca de tiempo fue corregida
    median_dt_ms: float | None  # Δt típico de la línea de tiempo usada
    media_fps: float | None  # 1000 / median_dt_ms
    duration_s: float | None  # duración de la línea de tiempo usada

    def as_dict(self) -> dict:
        d = asdict(self)
        d["info"] = asdict(self.info)
        return d


def probe(
    source: VideoSource, max_frames: int | None = None, max_seconds: float | None = None
) -> ProbeReport:
    """Lee de una fuente abierta hasta ``max_frames`` cuadros o ``max_seconds`` segundos y
    resume su comportamiento."""
    raw: list[float] = []
    ref: list[float] = []
    corrected = 0
    n = 0
    t0 = time.perf_counter()
    while (max_frames is None or n < max_frames) and (
        max_seconds is None or time.perf_counter() - t0 < max_seconds
    ):
        frame = source.read()
        if frame is None:
            break
        n += 1
        ref.append(frame.t_ref)
        corrected += frame.ts_corrected
        if frame.t_source_raw_ms is not None:
            raw.append(frame.t_source_raw_ms)
    elapsed = time.perf_counter() - t0

    raw_non_inc = raw_gaps = 0
    if len(raw) > 1:
        d_raw = np.diff(raw)
        med = float(np.median(d_raw[d_raw > 0])) if np.any(d_raw > 0) else 0.0
        raw_non_inc = int(np.sum(d_raw <= 0))
        raw_gaps = int(np.sum(d_raw > 3 * med)) if med > 0 else 0

    median_dt = media_fps = duration = None
    if len(ref) > 1:
        d_ref = np.diff(ref) * 1000.0
        median_dt = float(np.median(d_ref))
        media_fps = 1000.0 / median_dt if median_dt > 0 else None
        duration = float(ref[-1] - ref[0])

    return ProbeReport(
        info=source.info,
        frames=n,
        elapsed_s=elapsed,
        read_fps=n / elapsed if elapsed > 0 else 0.0,
        raw_non_increasing=raw_non_inc,
        raw_large_gaps=raw_gaps,
        corrected=corrected,
        median_dt_ms=median_dt,
        media_fps=media_fps,
        duration_s=duration,
    )
