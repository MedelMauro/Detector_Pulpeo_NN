"""Punto de entrada del comando `pulpeo`.

Los subcomandos se agregan por etapa.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

from pulpeo import __version__
from pulpeo.cli.dataset import add_parser as add_dataset_parser
from pulpeo.cli.overlay import RED, YELLOW, draw_lines, grid
from pulpeo.cli.train import add_parsers as add_train_parsers
from pulpeo.core.config import load_camera_config
from pulpeo.ingestion.base import SourceError, VideoSource
from pulpeo.ingestion.diagnostics import probe
from pulpeo.ingestion.factory import create_source, create_source_from_config
from pulpeo.ingestion.rate import FpsMeter
from pulpeo.ingestion.reader import ThreadedReader
from pulpeo.ingestion.recorder import ClipRecorder


def _add_source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "source",
        help="YAML de una cámara (config/cameras/*.yaml), ruta de archivo, rtsp://... o http(s)://...",
    )
    p.add_argument("--camera-id", default=None, help="identificador de la cámara (sin YAML)")
    p.add_argument(
        "--timestamps", choices=["sanitized", "raw", "nominal"], default="sanitized",
        help="marcas de tiempo de archivos (por defecto: sanitized)",
    )
    p.add_argument("--max-gap-ms", type=float, default=1000.0,
                   help="salto máximo aceptable entre cuadros en archivos (1000 ms)")
    p.add_argument("--gap-factor", type=float, default=None,
                   help="salto máximo relativo al Δt típico (solo archivos con PTS defectuosos)")
    p.add_argument("--backend", choices=["http", "opencv"], default="http",
                   help="lector MJPEG: http (propio, por defecto) u opencv")


def _source_from_spec(spec: str, args: argparse.Namespace, **file_options) -> VideoSource:
    """Crea la fuente desde un YAML o una URI. ``file_options`` prevalece sobre el YAML."""
    if spec.lower().endswith((".yaml", ".yml")):
        return create_source_from_config(load_camera_config(spec), **file_options)
    return create_source(
        spec, getattr(args, "camera_id", None), mjpeg_backend=args.backend,
        timestamp_mode=args.timestamps, max_gap_ms=args.max_gap_ms,
        max_gap_factor=args.gap_factor, **file_options,
    )


def _make_source(args: argparse.Namespace, **file_options) -> VideoSource:
    return _source_from_spec(args.source, args, **file_options)


def cmd_probe(args: argparse.Namespace) -> int:
    source = _make_source(args, pacing="asfast")
    source.open()
    try:
        seconds = args.seconds
        if seconds is None and args.max_frames is None and source.kind != "file":
            seconds = 10.0  # una fuente en vivo no termina: se mide 10 s por defecto
        report = probe(source, args.max_frames, max_seconds=seconds)
    finally:
        source.close()

    if args.json:
        print(json.dumps(report.as_dict(), indent=2, ensure_ascii=False))
        return 0

    i = report.info
    fmt = lambda v, s="": "—" if v is None else f"{v:.2f}{s}"  # noqa: E731
    print(f"Fuente           : {i.kind}  {i.uri}")
    print(f"Resolución       : {i.width}×{i.height}   códec: {i.codec or '—'}")
    print(f"FPS nominal      : {fmt(i.nominal_fps)}   cuadros declarados: {i.frame_count}")
    print(f"Cuadros leídos   : {report.frames} en {report.elapsed_s:.2f} s "
          f"→ {report.read_fps:.1f} cuadros/s de lectura")
    print(f"Línea de tiempo  : Δt mediana {fmt(report.median_dt_ms, ' ms')} "
          f"(≈ {fmt(report.media_fps, ' FPS')}), duración {fmt(report.duration_s, ' s')}")
    print(f"PTS crudos       : {report.raw_non_increasing} no crecientes, "
          f"{report.raw_large_gaps} saltos > 3× mediana")
    print(f"Marcas corregidas: {report.corrected} "
          f"({100 * report.corrected / max(report.frames, 1):.1f} %)")
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    import cv2

    source = _make_source(args, pacing="asfast" if args.fast else "realtime", loop=args.loop)
    source.open()
    window = f"pulpeo view - {source.camera_id}  [q: salir, espacio: pausa]"
    meter = FpsMeter(window_s=3.0)
    try:
        while True:
            frame = source.read()
            if frame is None:
                break
            meter.tick(frame.t_ref)
            img = frame.image
            if args.scale != 1.0:
                img = cv2.resize(img, None, fx=args.scale, fy=args.scale,
                                 interpolation=cv2.INTER_AREA)
            fps = meter.fps
            lines = [
                f"{frame.camera_id}  #{frame.seq}  t={frame.t_ref:.3f}s",
                f"FPS: {'-' if fps is None else f'{fps:.1f}'}  estado: {source.state.value}",
            ]
            if frame.ts_corrected:
                lines.append("marca de tiempo corregida")
            draw_lines(img, lines, scale=0.7)
            cv2.imshow(window, img)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                cv2.waitKey(0)
    finally:
        source.close()
        cv2.destroyAllWindows()
    return 0


def cmd_multiview(args: argparse.Namespace) -> int:
    """Lee varias cámaras en paralelo (un ThreadedReader por cámara) y las muestra en grilla."""
    import cv2

    readers: list[ThreadedReader] = []
    for spec in args.sources:
        for k in range(args.copies):
            source = _source_from_spec(spec, args, pacing="realtime", loop=True)
            if args.copies > 1:
                source.camera_id = f"{source.camera_id}#{k + 1}"
            readers.append(ThreadedReader(source, policy="drop_oldest", queue_size=2))
    for r in readers:
        r.start()

    tile_w, tile_h = args.tile_width, int(args.tile_width * 9 / 16)
    blank = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    last: dict[str, np.ndarray] = {}
    cols = args.cols or math.ceil(math.sqrt(len(readers)))
    window = f"pulpeo multiview - {len(readers)} camaras  [q: salir]"
    try:
        while True:
            tiles = []
            for r in readers:
                frame = r.get_latest()
                if frame is not None:
                    last[r.camera_id] = cv2.resize(frame.image, (tile_w, tile_h),
                                                   interpolation=cv2.INTER_AREA)
                tile = last.get(r.camera_id, blank).copy()
                h = r.health
                fps = "-" if h.fps_in is None else f"{h.fps_in:.1f}"
                lat = "-" if h.latency_ms is None else f"{h.latency_ms:.0f}"
                draw_lines(tile, [r.camera_id, f"FPS {fps}  lat {lat} ms",
                                  f"{h.state.value}  desc. {h.frames_dropped}"],
                           color=RED if h.degraded else YELLOW, scale=0.5)
                tiles.append(tile)
            cv2.imshow(window, grid(tiles, cols))
            if (cv2.waitKey(15) & 0xFF) in (ord("q"), 27):
                break
    finally:
        for r in readers:
            r.stop()
        cv2.destroyAllWindows()
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    """Graba un clip (video + .frames.csv + .meta.json) para el conjunto de datos."""
    import time

    source = _source_from_spec(args.source, args, pacing="asfast")
    duration = args.seconds if args.seconds is not None else 60.0 * args.minutes
    # Cola amplia: el disco puede demorar algunas escrituras sin perder cuadros en vivo.
    reader = ThreadedReader(source, queue_size=64).start()
    recorder = ClipRecorder(args.out, source.camera_id, fmt=args.format)
    t_end = None
    print(f"Grabando {source.camera_id} durante {duration:g} s (Ctrl+C para terminar)...")
    try:
        while True:
            frame = reader.get(timeout=1.0)
            if frame is None:
                if reader.finished:
                    break
                continue
            if t_end is None:
                t_end = time.monotonic() + duration
                recorder.source_info = source.info
            recorder.write(frame)
            if time.monotonic() >= t_end:
                break
    except KeyboardInterrupt:
        pass
    finally:
        health = reader.health
        reader.stop()
        recorder.extra_meta = {
            "cuadros_descartados_cola": health.frames_dropped,
            "reconexiones": health.reconnections,
        }
        info = recorder.close()
    if info is None:
        print("No se recibió ningún cuadro.", file=sys.stderr)
        return 1
    fps = "—" if info.fps_measured is None else f"{info.fps_measured:.2f}"
    print(f"Clip   : {info.video}")
    print(f"Formato: {info.format}   {info.width}×{info.height}   {info.bytes / 1e6:.1f} MB")
    print(f"Cuadros: {info.frames} en {info.duration_s:.2f} s (FPS medido {fps}); "
          f"descartados {health.frames_dropped}, reconexiones {health.reconnections}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Levanta el servidor web: API, WebSocket en vivo y panel compilado."""
    import logging

    import uvicorn

    from pulpeo.api.app import create_app
    from pulpeo.core.settings import load_app_settings

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = load_app_settings(args.settings)
    f = settings.features
    print(f"Funcionalidades ({args.settings}): medición de velocidad "
          f"{'activa' if f.measurement else 'desactivada'}, detección de pulpeo "
          f"{'activa' if f.detection else 'desactivada'}")
    app = create_app(args.config_dir, args.web_dist, settings)
    print(f"Panel: http://{args.host}:{args.port}/   (Ctrl+C para detener)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pulpeo", description="Detección de pulpeo")
    parser.add_argument("--version", action="version", version=f"pulpeo {__version__}")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("probe", help="diagnostica una fuente de video")
    _add_source_args(p)
    p.add_argument("--max-frames", type=int, default=None, help="límite de cuadros a leer")
    p.add_argument("--seconds", type=float, default=None,
                   help="duración de la medición (en vivo, 10 s por defecto)")
    p.add_argument("--json", action="store_true", help="salida en JSON")
    p.set_defaults(func=cmd_probe)

    v = sub.add_parser("view", help="muestra el video con métricas superpuestas")
    _add_source_args(v)
    v.add_argument("--scale", type=float, default=0.5, help="escala de la ventana (0.5)")
    v.add_argument("--fast", action="store_true", help="no respetar el tiempo real")
    v.add_argument("--loop", action="store_true", help="repetir el archivo")
    v.set_defaults(func=cmd_view)

    r = sub.add_parser("record", help="graba un clip para el conjunto de datos")
    _add_source_args(r)
    dur = r.add_mutually_exclusive_group()
    dur.add_argument("--minutes", type=float, default=1.0, help="duración en minutos (1)")
    dur.add_argument("--seconds", type=float, default=None, help="duración en segundos")
    r.add_argument("--out", default="data/raw/clips", help="carpeta raíz (data/raw/clips)")
    r.add_argument("--format", choices=["auto", "mjpeg", "mp4"], default="auto",
                   help="auto: JPEG originales si la fuente es MJPEG; si no, mp4")
    r.set_defaults(func=cmd_record)

    s = sub.add_parser("serve", help="levanta el servidor web del panel")
    s.add_argument("--config-dir", default="config/cameras", help="YAML de las cámaras")
    s.add_argument("--web-dist", default="web/dist", help="frontend compilado")
    s.add_argument("--settings", default="config/app.yaml",
                   help="ajustes globales: funcionalidades activas (config/app.yaml)")
    s.add_argument("--host", default="127.0.0.1", help="0.0.0.0 para aceptar otros equipos")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    add_dataset_parser(sub)
    add_train_parsers(sub)

    m = sub.add_parser("multiview", help="lee varias cámaras en paralelo y las muestra en grilla")
    m.add_argument("sources", nargs="+", help="YAML de cámaras, rutas o URIs")
    m.add_argument("--copies", type=int, default=1,
                   help="repetir cada fuente N veces (simular varias cámaras con un clip)")
    m.add_argument("--cols", type=int, default=None, help="columnas de la grilla")
    m.add_argument("--tile-width", type=int, default=480, help="ancho de cada celda (480)")
    m.add_argument("--timestamps", choices=["sanitized", "raw", "nominal"], default="sanitized")
    m.add_argument("--max-gap-ms", type=float, default=1000.0)
    m.add_argument("--gap-factor", type=float, default=None)
    m.add_argument("--backend", choices=["http", "opencv"], default="http")
    m.set_defaults(func=cmd_multiview)
    return parser


def main(argv: list[str] | None = None) -> int:
    # La consola de Windows usa una página de códigos (cp1252) que no tiene "→" ni "×".
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except (SourceError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
