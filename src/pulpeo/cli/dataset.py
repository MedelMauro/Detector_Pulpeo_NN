"""Subcomandos ``pulpeo dataset ...``."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from pulpeo.dataset.labels import COLUMNS, format_time, read_labels, validate
from pulpeo.detection.classes import ALL_CLASSES, DESCRIPTIONS

TEMPLATE_ROWS = [
    {"clip": "clips/L9_C1/2026-11-20/L9_C1_20261120T080000Z.mp4", "camara": "L9_C1",
     "inicio": "0:00", "fin": "4:30", "clase": "rebose_normal", "etiquetador": "MM",
     "revisor": "", "notas": "ejemplo: borre estas filas"},
    {"clip": "clips/L9_C1/2026-11-20/L9_C1_20261120T080000Z.mp4", "camara": "L9_C1",
     "inicio": "4:30", "fin": "4:45", "clase": "incierto", "etiquetador": "MM",
     "revisor": "", "notas": "transición dudosa"},
    {"clip": "clips/L9_C1/2026-11-20/L9_C1_20261120T080000Z.mp4", "camara": "L9_C1",
     "inicio": "4:45", "fin": "6:10", "clase": "pulpeo", "etiquetador": "MM",
     "revisor": "", "notas": ""},
]


def cmd_template(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"Ya existe {out}; use --force para reemplazarlo.")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:  # BOM: Excel lo abre bien
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(TEMPLATE_ROWS)
    print(f"Plantilla: {out}")
    print("Clases válidas:")
    for c in ALL_CLASSES:
        print(f"  {c:<14} {DESCRIPTIONS[c]}")
    return 0


def _durations(ls) -> dict:
    from pulpeo.dataset.extract import clip_duration

    return {clip: d for clip in ls.by_clip() if clip.exists()
            and (d := clip_duration(clip)) is not None}


def cmd_validate(args: argparse.Namespace) -> int:
    if not Path(args.labels).exists():
        print(f"No existe {args.labels}: etiquete clips en el panel (vista Etiquetado) "
              "o indique un CSV.")
        return 1
    ls = read_labels(args.labels)
    validate(ls, _durations(ls))
    for issue in ls.issues:
        print(issue)
    # Resumen: horas etiquetadas y eventos por clase.
    total: Counter[str] = Counter()
    events: Counter[str] = Counter()
    reviewed = 0
    for iv in ls.intervals:
        total[iv.label] += max(iv.end_s - iv.start_s, 0.0)
        events[iv.label] += 1
        reviewed += bool(iv.reviewer)
    print(f"\n{len(ls.intervals)} intervalos en {len(ls.by_clip())} clips; "
          f"{reviewed} revisados por una segunda persona.")
    print(f"{'clase':<14} {'eventos':>8} {'duración':>12}")
    for c in ALL_CLASSES:
        if events[c]:
            print(f"{c:<14} {events[c]:>8} {format_time(total[c]):>12}")
    n_err = len(ls.errors)
    print(f"\n{'Sin errores.' if not n_err else f'{n_err} errores.'}")
    return 1 if n_err else 0


def cmd_extract(args: argparse.Namespace) -> int:
    from pulpeo.dataset.extract import extract

    if not Path(args.labels).exists():
        print(f"No existe {args.labels}: etiquete clips en el panel (vista Etiquetado) "
              "o indique un CSV.")
        return 1
    ls = read_labels(args.labels)
    validate(ls, _durations(ls))
    if ls.errors:
        for issue in ls.errors:
            print(issue)
        print("Corrija los errores antes de extraer.")
        return 1
    summary = extract(ls, args.out, args.cameras_dir, sample_fps=args.fps, size=args.size,
                      guard_s=args.guard, default_camera=args.camera,
                      roi_cameras=dict(x.split("=", 1) for x in args.roi_camara),
                      progress=lambda m: print(f"  {m}"))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    from pulpeo.dataset.split import split_dataset

    ratios = tuple(float(x) for x in args.ratios.split(","))
    try:
        summary = split_dataset(args.dataset, ratios, args.block, tuple(args.test_camera),
                                data_root=args.data_root, margin_s=args.margin)
    except ValueError as exc:
        print(exc)
        return 1
    (Path(args.dataset) / "split.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["por_particion"], indent=2, ensure_ascii=False))
    for split, blocks in summary["bloques"].items():
        print(f"{split}: {len(blocks)} bloques")
    if summary["fuera_de_particion"]:
        print(f"Cuadros sin usar (reserva o excluidos): {summary['fuera_de_particion']}")
    return 0


def _print_plan(p, data_root: Path) -> None:
    cuts = p.params.get("cortes_s") or [1.0, 5.0]
    print(f"Duración de los pulpeos: cortos < {cuts[0]:g} s ≤ medios < {cuts[1]:g} s ≤ largos")
    print(f"{'partición':<14} {'videos':>6} {'nuevos':>6} {'eventos':>7} {'pulpeos':>7} "
          f"{'cortos':>6} {'medios':>6} {'largos':>6} {'s pulpeo':>8} {'horas':>6}")
    for s, r in sorted(p.summary().items()):
        print(f"{s:<14} {r['videos']:>6} {r['nuevos']:>6} {r['eventos_panel']:>7} "
              f"{r['pulpeos']:>7} {r['cortos']:>6} {r['medios']:>6} {r['largos']:>6} "
              f"{r['seg_pulpeo']:>8.0f} {r['horas']:>6.2f}")
    print("Por cámara y noche (videos / pulpeos):")
    for st, cells in p.by_stratum().items():
        txt = "   ".join(f"{s}: {cells.get(s, [0, 0])[0]} / {cells.get(s, [0, 0])[1]}"
                       for s in ("entrenamiento", "validacion", "prueba"))
        print(f"  {st:<22} {txt}")
    if "puntaje" in p.params:
        worst = p.params["desvio_relativo_max"]
        print(f"Búsqueda: {p.params['iteraciones']} repartos; puntaje {p.params['puntaje']:g}; "
              f"desvío relativo máximo: pulpeos {worst['pulpeos']:.0%}, cortos "
              f"{worst['cortos']:.0%}, medios {worst['medios']:.0%}, largos "
              f"{worst['largos']:.0%}, segundos {worst['seg_pulpeo']:.0%}")
    reasons = Counter(v.reason for v in p.videos if v.reason)
    for reason, n in sorted(reasons.items()):
        print(f"  {n} × {reason}")
    for name, why in p.skipped:
        print(f"  {name}: {why}")


def cmd_distribute(args: argparse.Namespace) -> int:
    from pulpeo.dataset.distribute import apply, collect, plan

    data_root = Path(args.data_root)
    ratios = tuple(float(x) for x in args.ratios.split(","))
    videos, skipped = collect(data_root, Path(args.cameras_dir))
    if not any(v.kind == "clip" for v in videos):
        print("No hay videos etiquetados en data/, data/etiquetados ni data/particiones.")
        return 1
    p = plan(videos, ratios, seed=args.seed, hueco=args.hueco, tramo=args.tramo,
             test_cameras=tuple(args.test_camera), include_file_events=args.incluir_archivo,
             metodo=args.metodo, iteraciones=args.iteraciones, rehacer=args.rehacer)
    p.skipped = skipped
    _print_plan(p, data_root)
    moves = p.moves(data_root)
    print(f"\n{len(moves)} videos cambian de carpeta.")
    if not args.aplicar:
        for v, dest in moves[:args.mostrar]:
            print(f"  {v.path.relative_to(data_root.resolve()).as_posix()} → "
                  f"{dest.relative_to(data_root).as_posix()}/")
        if len(moves) > args.mostrar:
            print(f"  … y {len(moves) - args.mostrar} más")
        print("Simulación: no se movió nada. Repita con --aplicar para mover y registrar.")
        return 0
    out = apply(p, data_root, log=print)
    print(f"Movidos: {out['movidos']}; fallidos: {len(out['fallidos'])}. "
          f"Registro: {data_root / 'particiones.json'}")
    return 1 if out["fallidos"] else 0


def cmd_organize(args: argparse.Namespace) -> int:
    from pulpeo.dataset.distribute import organize
    from pulpeo.dataset.layout import move_video

    data_root = Path(args.data_root).resolve()
    items = organize(data_root, Path(args.cameras_dir))
    todo = [(v, d) for v, d in items if d != "en uso"]
    for v, d in items:
        mark = "se omite (lo usa una cámara de archivo)" if d == "en uso" else f"→ {d}/"
        print(f"  {v.relative_to(data_root).as_posix()} {mark}")
    print(f"{len(todo)} videos por mover.")
    if not args.aplicar:
        print("Simulación: no se movió nada. Repita con --aplicar.")
        return 0
    failed = 0
    for v, d in todo:
        try:
            move_video(v, data_root / d if d != "." else data_root)
        except OSError as exc:
            failed += 1
            print(f"  no se movió {v.name}: {exc}")
    print(f"Movidos: {len(todo) - failed}; fallidos: {failed}.")
    return 1 if failed else 0


def add_parser(sub) -> None:
    d = sub.add_parser("dataset", help="conjunto de datos etiquetado")
    dsub = d.add_subparsers(dest="dataset_command", required=True)

    t = dsub.add_parser("template", help="crea un CSV de etiquetas de ejemplo (etiquetado manual)")
    t.add_argument("out", nargs="?", default="data/labels/intervalos.csv")
    t.add_argument("--force", action="store_true")
    t.set_defaults(func=cmd_template)

    v = dsub.add_parser("validate", help="revisa el CSV de etiquetas e informa un resumen")
    v.add_argument("labels", nargs="?", default="data",
                   help="CSV o carpeta con *.etiquetas.csv (data)")
    v.set_defaults(func=cmd_validate)

    e = dsub.add_parser("extract", help="extrae recortes etiquetados de los clips")
    e.add_argument("labels", nargs="?", default="data",
                   help="CSV o carpeta con *.etiquetas.csv (data)")
    e.add_argument("--out", required=True, help="carpeta de salida, p. ej. data/dataset/v1")
    e.add_argument("--cameras-dir", default="config/cameras", help="YAML con la ROI de cada cámara")
    e.add_argument("--camera", default=None,
                   help="cámara (ROI) de los clips sin cámara conocida (sin .meta.json)")
    e.add_argument("--roi-camara", action="append", default=[], metavar="CAM=OTRA",
                   help="usa la ROI de la cámara OTRA para los clips de CAM (p. ej. cam1=C1)")
    e.add_argument("--fps", type=float, default=2.0, help="cuadros por segundo de t_ref (2)")
    e.add_argument("--size", type=int, default=224, help="lado del recorte en px (224)")
    e.add_argument("--guard", type=float, default=1.0,
                   help="segundos que se descartan en cada borde de un estado (1)")
    e.set_defaults(func=cmd_extract)

    s = dsub.add_parser("split", help="partición por cámara y fecha, y carpetas de Ultralytics")
    s.add_argument("dataset", help="carpeta creada por 'dataset extract'")
    s.add_argument("--ratios", default="0.7,0.15,0.15", help="entrenamiento,validación,prueba")
    s.add_argument("--block", choices=["dia", "hora", "clip", "carpeta"], default="dia",
                   help="unidad que nunca se divide entre particiones (dia); 'carpeta' usa el "
                        "registro de 'dataset distribute'")
    s.add_argument("--data-root", default="data", help="carpeta del registro (con --block carpeta)")
    s.add_argument("--margin", type=float, default=0.0,
                   help="con --block carpeta: segundos que se descartan junto a un video vecino "
                        "de otra partición (0)")
    s.add_argument("--test-camera", action="append", default=[],
                   help="cámara no vista: va completa a prueba (se puede repetir)")
    s.set_defaults(func=cmd_split)

    dd = dsub.add_parser("distribute",
                         help="reparte los videos etiquetados en data/particiones (simulación "
                              "salvo --aplicar)")
    dd.add_argument("--data-root", default="data")
    dd.add_argument("--cameras-dir", default="config/cameras",
                    help="los videos que usa una cámara de archivo no se mueven")
    dd.add_argument("--ratios", default="0.6,0.2,0.2", help="entrenamiento,validación,prueba")
    dd.add_argument("--seed", type=int, default=0)
    dd.add_argument("--hueco", action="store_true",
                    help="descarta (reserva) un video entre dos contiguos de particiones distintas")
    dd.add_argument("--tramo", type=int, default=1,
                    help="videos contiguos que forman una unidad indivisible (1)")
    dd.add_argument("--test-camera", action="append", default=[],
                    help="cámara no vista: sus videos nuevos van a prueba")
    dd.add_argument("--incluir-archivo", action="store_true",
                    help="incluye eventos registrados desde cámaras de archivo (no recomendado)")
    dd.add_argument("--metodo", choices=["busqueda", "voraz"], default="busqueda",
                    help="busqueda: cupos por cámara y noche y el reparto más equilibrado entre "
                         "muchos sorteos (por defecto); voraz: método del conjunto v2")
    dd.add_argument("--iteraciones", type=int, default=200000,
                    help="repartos que se sortean con --metodo busqueda (200000)")
    dd.add_argument("--rehacer", action="store_true",
                    help="vuelve a repartir todos los videos, también los ya asignados")
    dd.add_argument("--aplicar", action="store_true", help="mueve los videos y escribe el registro")
    dd.add_argument("--mostrar", type=int, default=20, help="movimientos que lista la simulación")
    dd.set_defaults(func=cmd_distribute)

    o = dsub.add_parser("organize",
                        help="mueve los etiquetados de la raíz a data/etiquetados (y al revés)")
    o.add_argument("--data-root", default="data")
    o.add_argument("--cameras-dir", default="config/cameras")
    o.add_argument("--aplicar", action="store_true")
    o.set_defaults(func=cmd_organize)
