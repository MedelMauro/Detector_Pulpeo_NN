"""Subcomandos ``pulpeo train`` y ``pulpeo model``.

Requieren las dependencias de entrenamiento (PyTorch, Ultralytics, OpenVINO, MLflow), que
solo se instalan en el equipo de desarrollo. Se importan dentro de cada
comando para que el resto de ``pulpeo`` funcione sin ellas.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _print_json(d: dict) -> None:
    print(json.dumps(d, indent=2, ensure_ascii=False, default=str))


def cmd_train_cnn(args: argparse.Namespace) -> int:
    from pulpeo.training.cnn import train_cnn
    from pulpeo.training.tracking import log_run

    print(f"Entrenando la CNN ({args.base}) con {args.data}/cls → {args.model}")
    r = train_cnn(args.data, args.model, args.base, args.epochs, args.batch, args.workers,
                  args.seed, args.patience, beta=args.beta)
    log_run(f"{Path(args.model).name}-cnn", {"etapa": "cnn", "base": args.base,
                                             "epocas": args.epochs, "lote": args.batch,
                                             "beta": args.beta, "datos": str(args.data)},
            r.get("metricas_val", {}), [Path(args.model) / "cnn" / "results.png",
                                        Path(args.model) / "modelo.yaml"])
    _print_json({k: v for k, v in r.items()})
    return 0


def cmd_train_temporal(args: argparse.Namespace) -> int:
    import numpy as np

    from pulpeo.detection.model import ModelInfo
    from pulpeo.training.cnn import TorchEncoder
    from pulpeo.training.features import clip_features, file_hash, load_dataset
    from pulpeo.training.temporal import Windows, build_windows, train_temporal
    from pulpeo.training.tracking import log_run

    model_dir = Path(args.model)
    meta, clips = load_dataset(args.data)
    info = ModelInfo.load(model_dir)
    info.sample_fps = args.fps or float(meta["muestreo_fps"])
    info.window_s, info.steps = args.window, args.steps
    enc = TorchEncoder(model_dir / "cnn.pt")
    tag = f"torch:{file_hash(model_dir / 'cnn.pt')}"
    acc: dict[str, tuple[list, list]] = {}
    feats, offset = [], 0
    print(f"Rasgos por clip ({len(clips)} clips, {info.sample_fps:g} FPS, CNN en {enc.device})")
    for clip in clips:
        print(f"  {clip.name}")
        times, emb, _ = clip_features(clip, enc, info.sample_fps, model_dir / "rasgos" / "torch",
                                      tag)
        for split, (idx, ys) in build_windows(times, clip.intervals, info, clip.split_at,
                                              args.guard, offset).items():
            a = acc.setdefault(split, ([], []))
            a[0].extend(idx)
            a[1].extend(ys)
        feats.append(emb.astype(np.float32))
        offset += len(emb)
    all_feats = np.concatenate(feats)
    sets = {s: Windows(all_feats, np.stack(i), np.array(y)) for s, (i, y) in acc.items() if i}
    for s, w in sets.items():
        counts = np.bincount(w.y, minlength=len(info.classes))
        print(f"  {s}: {len(w.y)} ventanas · " + ", ".join(
            f"{c} {n}" for c, n in zip(info.classes, counts, strict=True)))
    print(f"Entrenando el modelo temporal ({args.arch}, ventana {info.window_s:g} s en "
          f"{info.steps} pasos, pérdida {args.loss}, selección por F{args.beta:g})")
    r = train_temporal(sets, info, model_dir, args.arch, args.hidden,
                       getattr(args, "temporal_epochs", None) or args.epochs, seed=args.seed,
                       patience=getattr(args, "temporal_patience", None) or args.patience,
                       loss=args.loss, beta=args.beta)
    info.arch = args.arch
    info.temperature = r["temperatura"]
    r["alarma"].update(on_delay_s=args.on_delay, off_delay_s=args.off_delay)
    info.alarm = type(info.alarm).model_validate(r["alarma"])
    info.training = {**info.training, "temporal": {**r, "margen_transicion_s": args.guard}}
    info.save(model_dir)
    log_run(f"{model_dir.name}-temporal",
            {"etapa": "temporal", "arquitectura": args.arch, "perdida": args.loss,
             "beta": args.beta, "ventana_s": info.window_s,
             "pasos": info.steps, "muestreo_fps": info.sample_fps, "datos": str(args.data)},
            {"mejor_val": r["mejor_val"], "temperatura": r["temperatura"],
             "umbral_activacion": r["alarma"]["on_threshold"], "ece_val": r["ece_val"]},
            [model_dir / "modelo.yaml"])
    _print_json({k: v for k, v in r.items() if k != "historial"})
    return 0


def cmd_train_all(args: argparse.Namespace) -> int:
    rc = cmd_train_cnn(args)
    return rc or cmd_train_temporal(args)


def _bundle(args):
    from pulpeo.detection.model import ModelBundle
    from pulpeo.training.export import torch_bundle

    if args.backend == "openvino":
        return ModelBundle.load_openvino(args.model)
    return torch_bundle(Path(args.model))


def cmd_evaluate(args: argparse.Namespace) -> int:
    from pulpeo.training.evaluate import evaluate
    from pulpeo.training.tracking import log_run

    if args.split == "prueba":
        print("Recordatorio: la partición de prueba se usa UNA vez por modelo, al final "
              "(los umbrales y la temperatura ya se eligieron con validación).")
    bundle = _bundle(args)
    out = Path(args.model) / "eval" / f"{args.split}_{args.backend}"
    # Mismo margen de transición con que se entrenó el modelo temporal (modelo.yaml).
    guard = args.guard if args.guard is not None else float(
        bundle.info.training.get("temporal", {}).get("margen_transicion_s", 1.0))
    r = evaluate(bundle, Path(args.data), args.split, out, guard, args.tolerance, args.shift_h)
    log_run(f"{Path(args.model).name}-eval-{args.split}",
            {"etapa": "evaluacion", "particion": args.split, "motor": args.backend},
            {"temporal": {k: v for k, v in r["temporal"].items() if not isinstance(v, list)},
             "base": {k: v for k, v in r["base"].items() if not isinstance(v, list)}},
            [out / "metrics.json", out / "resumen.md"])
    print((out / "resumen.md").read_text(encoding="utf-8"))
    print(f"Figuras y métricas en {out}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np

    from pulpeo.detection.model import ModelInfo
    from pulpeo.training.export import export_openvino

    info = ModelInfo.load(Path(args.model))
    data = Path(args.data or info.dataset.get("carpeta", ""))
    files = sorted((data / "cls" / "val").rglob("*.jpg"))[:32] if data.is_dir() else []
    crops = np.stack([cv2.imread(str(f)) for f in files]) if files else None
    r = export_openvino(Path(args.model), crops)
    print(f"Modelo exportado en {Path(args.model) / 'openvino'}")
    _print_json(r)
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from pulpeo.training.export import benchmark

    r = benchmark(Path(args.model), args.runs)
    print("| Motor | Precisión | ms por cuadro (CNN) | ms por ventana (temporal) | "
          f"Cámaras a {r['muestreo_fps']:g} FPS de muestreo |")
    print("|---|---|---|---|---|")
    for m in r["motores"]:
        print(f"| {m['motor']} | {m['precision']} | {m['ms_cuadro']:.2f} | {m['ms_ventana']:.2f} "
              f"| {m['camaras_a_fps_muestreo']} |")
    print(f"CPU: {r['cpu']} ({r['nucleos_logicos']} núcleos lógicos)")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    print((Path(args.model) / "modelo.yaml").read_text(encoding="utf-8"))
    return 0


def add_parsers(sub) -> None:
    t = sub.add_parser("train", help="entrenar los modelos de pulpeo")
    tsub = t.add_subparsers(dest="train_command", required=True)

    def common(p, temporal: bool, cnn: bool) -> None:
        p.add_argument("--data", required=True, help="conjunto particionado (data/dataset/v1)")
        p.add_argument("--model", required=True, help="carpeta del modelo (models/pulpeo_v1)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--beta", type=float, default=2.0,
                       help="β de Fβ para elegir la época y el umbral (2: pesa más no perder "
                            "pulpeos)")
        if cnn:
            p.add_argument("--base", default="yolo11n-cls",
                           help="modelo preentrenado (yolo11n-cls; o yolo26n-cls)")
            p.add_argument("--epochs", type=int, default=30, help="épocas de la CNN (30)")
            p.add_argument("--batch", type=int, default=64)
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--patience", type=int, default=10)
        if temporal:
            p.add_argument("--arch", choices=["lstm", "gru", "conv1d"], default="lstm")
            p.add_argument("--loss", choices=["ce", "ponderada", "cb", "focal"],
                           default="ponderada",
                           help="pérdida del modelo temporal (ponderada)")
            p.add_argument("--window", type=float, default=8.0, help="ventana en segundos (8)")
            p.add_argument("--steps", type=int, default=16, help="pasos por ventana (16)")
            p.add_argument("--fps", type=float, default=None,
                           help="muestreo (por defecto, el de la extracción)")
            p.add_argument("--hidden", type=int, default=64)
            p.add_argument("--guard", type=float, default=1.0,
                           help="s descartados en cada transición (1)")
            p.add_argument("--on-delay", type=float, default=5.0,
                           help="s sobre el umbral antes de activar la alarma (5)")
            p.add_argument("--off-delay", type=float, default=10.0,
                           help="s bajo el umbral antes de desactivarla (10)")
            if not cnn:
                p.add_argument("--epochs", type=int, default=40, help="épocas (40)")
                p.add_argument("--patience", type=int, default=8)
            else:
                p.add_argument("--temporal-epochs", type=int, default=40,
                               help="épocas del modelo temporal (40)")
                p.add_argument("--temporal-patience", type=int, default=8)

    c = tsub.add_parser("cnn", help="ajuste fino de la CNN por cuadro (YOLO nano cls)")
    common(c, temporal=False, cnn=True)
    c.set_defaults(func=cmd_train_cnn)
    tp = tsub.add_parser("temporal", help="modelo temporal, temperatura y umbrales")
    common(tp, temporal=True, cnn=False)
    tp.set_defaults(func=cmd_train_temporal)
    a = tsub.add_parser("all", help="CNN y luego modelo temporal")
    common(a, temporal=True, cnn=True)
    a.set_defaults(func=cmd_train_all)

    m = sub.add_parser("model", help="evaluar, exportar y medir un modelo")
    msub = m.add_subparsers(dest="model_command", required=True)
    e = msub.add_parser("evaluate", help="métricas por ventana y por evento en una partición")
    e.add_argument("--model", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--split", choices=["validacion", "prueba", "entrenamiento"],
                   default="validacion")
    e.add_argument("--backend", choices=["torch", "openvino"], default="torch")
    e.add_argument("--guard", type=float, default=None,
                   help="s descartados en cada transición (por defecto, el del entrenamiento)")
    e.add_argument("--tolerance", type=float, default=30.0,
                   help="s después del fin de un pulpeo en que la alarma aún cuenta (30)")
    e.add_argument("--shift-h", type=float, default=12.0, help="horas de un turno (12)")
    e.set_defaults(func=cmd_evaluate)
    x = msub.add_parser("export", help="exportar a OpenVINO y verificar la paridad")
    x.add_argument("--model", required=True)
    x.add_argument("--data", default=None, help="conjunto para la paridad (por defecto, el "
                                                "del entrenamiento)")
    x.set_defaults(func=cmd_export)
    b = msub.add_parser("benchmark", help="latencia por cuadro y por ventana")
    b.add_argument("--model", required=True)
    b.add_argument("--runs", type=int, default=200)
    b.set_defaults(func=cmd_benchmark)
    i = msub.add_parser("info", help="muestra modelo.yaml")
    i.add_argument("--model", required=True)
    i.set_defaults(func=cmd_info)
