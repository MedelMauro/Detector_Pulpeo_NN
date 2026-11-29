"""Exportación a OpenVINO, paridad con PyTorch y costo de inferencia.

OpenVINO convierte directamente los módulos de PyTorch (``openvino.convert_model``), sin pasar
por ONNX. Se exportan en FP32 con el lote variable:

- ``openvino/cnn.xml|bin``: (N,3,224,224) → (rasgos, logits);
- ``openvino/temporal.xml|bin``: (N, pasos, d) → logits.

Después se verifica la paridad (diferencia máxima entre PyTorch y OpenVINO con datos del
conjunto) y se mide la latencia por cuadro y por ventana.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from pulpeo.detection.model import ModelBundle, ModelInfo, OpenVinoEncoder, OpenVinoTemporal


def torch_bundle(model_dir: Path, device: str | None = None) -> ModelBundle:
    from pulpeo.training.cnn import TorchEncoder
    from pulpeo.training.temporal import TorchTemporal

    model_dir = Path(model_dir)
    info = ModelInfo.load(model_dir)
    temporal = TorchTemporal(model_dir, device or "cpu") \
        if (model_dir / "temporal.pt").is_file() else None
    return ModelBundle(info, TorchEncoder(model_dir / "cnn.pt", device), temporal, "torch",
                       model_dir)


def export_openvino(model_dir: Path, sample_crops: np.ndarray | None = None) -> dict:
    import openvino as ov
    import torch

    from pulpeo.training.cnn import build_wrapper
    from pulpeo.training.temporal import TorchTemporal

    model_dir = Path(model_dir)
    info = ModelInfo.load(model_dir)
    out = model_dir / "openvino"
    out.mkdir(exist_ok=True)
    s = info.input_size
    cnn = build_wrapper(model_dir / "cnn.pt").cpu().eval()
    m = ov.convert_model(cnn, example_input=torch.zeros(1, 3, s, s))
    m.reshape({m.input(0): ov.PartialShape([-1, 3, s, s])})
    ov.save_model(m, out / "cnn.xml", compress_to_fp16=False)
    tt = TorchTemporal(model_dir, "cpu")
    d = tt.meta["d"]
    m = ov.convert_model(tt.module, example_input=torch.zeros(1, info.steps, d))
    m.reshape({m.input(0): ov.PartialShape([-1, info.steps, d])})
    ov.save_model(m, out / "temporal.xml", compress_to_fp16=False)

    # Paridad con datos reales del conjunto (o aleatorios si no se entregan).
    rng = np.random.default_rng(0)
    crops = sample_crops if sample_crops is not None and len(sample_crops) else \
        rng.integers(0, 256, (8, s, s, 3), dtype=np.uint8)
    from pulpeo.training.cnn import TorchEncoder

    te = TorchEncoder(model_dir / "cnn.pt", "cpu")
    e1, l1 = te.encode(crops)
    win = np.stack([e1[rng.integers(0, len(e1), info.steps)] for _ in range(8)])
    t1 = tt.logits(win)
    parity = {"muestras": int(len(crops))}
    caps = ov.Core().get_property("CPU", "OPTIMIZATION_CAPABILITIES")
    for prec in ("f32", "bf16") if "BF16" in caps else ("f32",):
        e2, l2 = OpenVinoEncoder(out / "cnn.xml", precision=prec).encode(crops)
        t2 = OpenVinoTemporal(out / "temporal.xml", precision=prec).logits(win)
        parity[prec] = {"cnn_rasgos_max_abs": float(np.max(np.abs(e1 - e2))),
                        "cnn_logits_max_abs": float(np.max(np.abs(l1 - l2))),
                        "temporal_logits_max_abs": float(np.max(np.abs(t1 - t2))),
                        "misma_clase_cnn": bool(np.all(l1.argmax(1) == l2.argmax(1)))}
    info.export = {"formato": "OpenVINO IR (pesos FP32)", "openvino": ov.__version__,
                   "precision_inferencia": "f32", "paridad": parity}
    info.save(model_dir)
    return info.export


def benchmark(model_dir: Path, runs: int = 200) -> dict:
    """Mediana de milisegundos por cuadro (CNN, lote 1) y por ventana (temporal, lote 1)."""
    import torch

    model_dir = Path(model_dir)
    info = ModelInfo.load(model_dir)
    s, rng = info.input_size, np.random.default_rng(0)
    crop = rng.integers(0, 256, (1, s, s, 3), dtype=np.uint8)
    rows = []

    def bench(fn, x) -> float:
        for _ in range(10):
            fn(x)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn(x)
            ts.append((time.perf_counter() - t0) * 1000)
        return float(np.median(ts))

    from pulpeo.training.cnn import TorchEncoder
    from pulpeo.training.temporal import TorchTemporal

    engines = [("PyTorch CPU", "FP32", TorchEncoder(model_dir / "cnn.pt", "cpu"),
                TorchTemporal(model_dir, "cpu"))]
    if torch.cuda.is_available():
        engines.append(("PyTorch GPU", "FP32", TorchEncoder(model_dir / "cnn.pt", "cuda"),
                        TorchTemporal(model_dir, "cuda")))
    ov_dir = model_dir / "openvino"
    if (ov_dir / "cnn.xml").is_file():
        import openvino as ov

        caps = ov.Core().get_property("CPU", "OPTIMIZATION_CAPABILITIES")
        for prec in ("f32", "bf16") if "BF16" in caps else ("f32",):
            engines.append(("OpenVINO CPU", prec.upper(),
                            OpenVinoEncoder(ov_dir / "cnn.xml", precision=prec),
                            OpenVinoTemporal(ov_dir / "temporal.xml", precision=prec)))
    win = rng.standard_normal((1, info.steps, info.embed_dim or 1)).astype(np.float32)
    for name, prec, enc, tmp in engines:
        ms_cnn = bench(enc.encode, crop)
        ms_tmp = bench(tmp.logits, win)
        per_cam = (ms_cnn + ms_tmp) * info.sample_fps  # ms de cómputo por segundo y cámara
        rows.append({"motor": name, "precision": prec, "ms_cuadro": round(ms_cnn, 2),
                     "ms_ventana": round(ms_tmp, 2),
                     "camaras_a_fps_muestreo": int(1000 // per_cam) if per_cam else None})
    import os
    import platform

    result = {"muestreo_fps": info.sample_fps, "repeticiones": runs, "motores": rows,
              "cpu": platform.processor(), "nucleos_logicos": os.cpu_count()}
    info.export = {**info.export, "latencia": result}
    info.save(model_dir)
    return result
