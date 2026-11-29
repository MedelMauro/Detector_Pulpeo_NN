"""Pruebas del protocolo de evaluación."""

from pathlib import Path

import numpy as np
import pytest

from pulpeo.detection.model import AlarmParams, ModelInfo
from pulpeo.training.metrics import choose_threshold, fbeta, prf, roc_auc
from pulpeo.training.stats import binomial_greater, binomial_power, ci, cluster_bootstrap, holm


def test_fbeta_and_threshold_choice():
    # Fβ calculado a mano; con β = 2 el umbral elegido baja (pesa más no perder pulpeos)
    assert fbeta(0.5, 1.0, 1) == pytest.approx(2 / 3)
    assert fbeta(0.5, 1.0, 2) == pytest.approx(5 * 0.5 / (4 * 0.5 + 1))
    assert fbeta(0.0, 0.0, 2) == 0.0
    m = prf(np.array([0.9, 0.6, 0.4, 0.2]), np.array([1, 0, 1, 0], bool), 0.5)
    assert (m["vp"], m["fp"], m["fn"]) == (1, 1, 1) and m["f1"] == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    pos = rng.random(4000) < 0.05
    s = np.clip(np.where(pos, rng.normal(0.55, 0.2, 4000), rng.normal(0.25, 0.15, 4000)), 0, 1)
    assert choose_threshold(s, pos, 2.0) < choose_threshold(s, pos, 1.0) \
        <= choose_threshold(s, pos, 0.5)


def test_roc_auc_matches_pair_definition():
    # ROC-AUC = P(puntaje de un positivo > puntaje de un negativo), con empates a medias
    s = np.array([0.9, 0.8, 0.8, 0.3, 0.1])
    y = np.array([1, 0, 1, 0, 0], bool)
    pairs = [(a, b) for a in s[y] for b in s[~y]]
    expected = np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs])
    assert roc_auc(s, y) == pytest.approx(expected)
    assert roc_auc(s, np.zeros(5, bool)) is None


def test_hypothesis_tests():
    # binomial exacta (9 de 10 con p0 = 0,5 → 11/1024), potencia con 30 eventos y Holm
    assert binomial_greater(9, 10, 0.5) == pytest.approx(11 / 1024)
    assert binomial_power(30, 0.8) == (20, pytest.approx(0.97, abs=0.01))
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    data = np.random.default_rng(1).normal(0.7, 0.1, 40)
    reps = cluster_bootstrap(lambda idx: float(data[idx].mean()), 40, 500)
    lo, hi = ci(reps)
    assert lo < 0.7 < hi and hi - lo < 0.1


def test_gru_and_losses_train(tmp_path):
    # GRU y las cuatro pérdidas entrenan y aprenden una separación simple; la GRU se
    # exporta a OpenVINO con los mismos logits
    from pulpeo.training.temporal import (
        LOSSES,
        TorchTemporal,
        Windows,
        class_weights,
        train_temporal,
    )

    rng = np.random.default_rng(0)

    def windows(n):
        y = (rng.random(n) < 0.2).astype(int)  # clase 0 (pulpeo) minoritaria
        y = 1 - y
        x = rng.normal(0, 1, (n, 6, 8)).astype(np.float32)
        x[y == 0, :, :2] += 3.0
        return Windows(x.reshape(n * 6, 8), np.arange(n * 6).reshape(n, 6), y)

    info = ModelInfo(name="t", classes=["pulpeo", "rebose_normal"], steps=6)
    sets = {"entrenamiento": windows(400), "validacion": windows(150)}
    w = class_weights(sets["entrenamiento"].y, 2, "cb")
    assert w[0] > w[1] and np.sum(w * np.bincount(sets["entrenamiento"].y)) == \
        pytest.approx(400)
    for loss in LOSSES:
        r = train_temporal(sets, info, tmp_path, "gru", hidden=16, epochs=15, device="cpu",
                           loss=loss, log=lambda *_: None)
        assert r["mejor_val"] > 0.8 and r["criterio"] == "F2 pulpeo", loss
    ov = pytest.importorskip("openvino")
    import torch

    from pulpeo.detection.model import OpenVinoTemporal

    tt = TorchTemporal(tmp_path, "cpu")
    m = ov.convert_model(tt.module, example_input=torch.zeros(1, 6, 8))
    m.reshape({m.input(0): ov.PartialShape([-1, 6, 8])})
    ov.save_model(m, tmp_path / "temporal.xml", compress_to_fp16=False)
    x = rng.normal(0, 1, (5, 6, 8)).astype(np.float32)
    diff = np.abs(tt.logits(x) - OpenVinoTemporal(Path(tmp_path / "temporal.xml")).logits(x))
    assert diff.max() < 1e-4


def test_classic_features():
    # rasgos clásicos con nombre y rango; el movimiento detecta el cambio entre cuadros
    from pulpeo.training.classic import CLASSIC_NAMES, ClassicEncoder, window_stats

    rng = np.random.default_rng(0)
    crops = rng.integers(0, 256, (3, 224, 224, 3), dtype=np.uint8)
    crops[1] = crops[0]
    enc = ClassicEncoder()
    f, _ = enc.encode(crops)
    assert f.shape == (3, len(CLASSIC_NAMES)) and np.all(np.isfinite(f))
    mov = CLASSIC_NAMES.index("movimiento")
    assert f[0, mov] == 0 and f[1, mov] == 0 and f[2, mov] > 0.02
    lbp = [CLASSIC_NAMES.index(f"lbp{i}") for i in range(10)]
    assert f[0, lbp].sum() == pytest.approx(1.0)
    st = window_stats(f, np.array([[0, 1, 2], [2, 2, 2]]))
    assert st.shape == (2, 5 * len(CLASSIC_NAMES)) and np.allclose(st[1, -f.shape[1]:], 0)


def test_sklearn_detectors_calibrated():
    # regresión logística y SVM separan clases desbalanceadas; Platt da probabilidades
    from pulpeo.training.classic import SkDetector

    rng = np.random.default_rng(0)

    def data(n):
        y = rng.random(n) < 0.05
        x = rng.normal(0, 1, (n, 10))
        x[y, :3] += 2.5
        return x, y

    (xt, yt), (xv, yv), (xe, ye) = data(3000), data(1000), data(1000)
    for kind in ("lr", "svm"):
        p = SkDetector(kind, max_train=1500).fit(xt, yt, xv, yv).predict_proba(xe)
        assert p.min() >= 0 and p.max() <= 1 and roc_auc(p, ye) > 0.95, kind


def _synthetic_experiment():
    """Seis clips de 60 s a 2 FPS (2 de cada partición) con un pulpeo cada uno."""
    from pulpeo.training.experiments import ClipWin, Experiment
    from pulpeo.training.temporal import window_indices

    rng = np.random.default_rng(0)
    info = ModelInfo(name="s", classes=["pulpeo", "rebose_normal"], sample_fps=2, window_s=4,
                     steps=8, alarm=AlarmParams(on_delay_s=0, off_delay_s=2))
    clips, embs, logits = [], [], []
    offset = gw = 0
    for c in range(6):
        split = ("entrenamiento", "entrenamiento", "validacion", "validacion", "prueba",
                 "prueba")[c]
        t = np.arange(0, 60, 0.5)
        hot = (t >= 20 + c) & (t < 28 + c)
        emb = rng.normal(0, 1, (len(t), 40)).astype(np.float32)
        emb[hot, :4] += 2.0
        lg = np.stack([emb[:, 0], -emb[:, 0]], 1).astype(np.float32)
        ends, rows = window_indices(t, info)
        ends = np.asarray(ends)
        y = np.where(hot[ends], 0, 1)
        sp = np.array([split] * len(t), object)
        clips.append(ClipWin(f"c{c}", t, sp, ends, rows + offset, y, sp[ends],
                             {split: [(20.0 + c, 28.0 + c)]}, gw))
        embs.append(emb)
        logits.append(lg)
        offset += len(t)
        gw += len(ends)
    ex = Experiment(info, clips, np.concatenate(embs), np.concatenate(logits),
                    np.concatenate(embs)[:, :10].copy())
    ex.rows = np.concatenate([c.rows for c in clips])
    ex.y = np.concatenate([c.y for c in clips])
    ex.split = np.concatenate([c.split for c in clips])
    return ex


def test_comparison_protocol_end_to_end(tmp_path):
    # la escalera de modelos se evalúa en las mismas ventanas, con IC, pruebas de
    # hipótesis y comparaciones pareadas con Holm; y genera sus figuras
    from pulpeo.training import plots
    from pulpeo.training.experiments import (
        baseline_detector,
        choose_thresholds,
        classical_detectors,
        comparison_markdown,
        evaluate_split,
        hypothesis_markdown,
        temporal_detector,
    )

    ex = _synthetic_experiment()
    dets = classical_detectors(ex, log=lambda *_: None) + [baseline_detector(ex)]
    det, rep = temporal_detector(ex, "lstm", hidden=8, epochs=4, device="cpu",
                                 log=lambda *_: None)
    dets.append(det)
    choose_thresholds(ex, dets)
    assert {d.level for d in dets} == {"A", "B", "C", "D", "E"}
    r = evaluate_split(ex, dets, "prueba", 0.0, 2.0, n_boot=200, chosen=det.name)
    m = next(x for x in r["modelos"] if x["modelo"] == det.name)
    assert m["eventos"] == 2 and r["clips"] == 2
    assert m["f2_ic95"][0] <= m["f2"] <= m["f2_ic95"][1]
    assert len(r["comparaciones"]) == len(dets) - 1
    assert all(c["p_holm"] >= c["p"] for c in r["comparaciones"])
    md = comparison_markdown(r, "Prueba") + hypothesis_markdown(r)
    assert "Binomial exacta" in md and "Holm" in md
    va = (ex.split == "validacion") & (ex.y >= 0)
    plots.comparison_forest(r, tmp_path / "f.png")
    plots.fbeta_vs_threshold(det.p[va], ex.y[va] == 0, det.threshold, tmp_path / "b.png")
    plots.pr_roc([(d.name, d.p[va], ex.y[va] == 0) for d in dets[:3]], tmp_path / "p.png")
    plots.training_curves(None, rep["historial"], tmp_path / "c.png")
    plots.learning_curve([{"fraccion": f, "f2_media": 0.5, "f2_desv": 0.1}
                          for f in (0.25, 1.0)], tmp_path / "a.png")
    plots.reliability(det.p[va], det.p[va], ex.y[va] == 0, tmp_path / "r.png")
    assert all((tmp_path / f).stat().st_size > 1000 for f in
               ("f.png", "b.png", "p.png", "c.png", "a.png", "r.png"))


def test_cnn_fbeta_trainer_fitness():
    # la época de la CNN se elige por Fβ de pulpeo (no por exactitud): con una matriz
    # de confusión «filas = predicho» se calcula el Fβ esperado
    pytest.importorskip("ultralytics")
    from types import SimpleNamespace

    from pulpeo.training.cnn import fbeta_trainer

    cls = fbeta_trainer(2.0)
    tr = cls.__new__(cls)
    m = np.array([[8.0, 4.0], [2.0, 986.0]])  # pulpeo: VP 8, FP 4, FN 2
    tr.validator = lambda _self: {"metrics/accuracy_top1": 0.994, "fitness": 0.997}
    tr.validator.confusion_matrix = SimpleNamespace(matrix=m)
    tr.data = {"names": {0: "pulpeo", 1: "rebose_normal"}}
    tr.best_fitness = None
    metrics, fit = cls.validate(tr)
    expected = fbeta(8 / 12, 8 / 10, 2.0)
    assert metrics["metrics/fbeta_pulpeo"] == pytest.approx(expected, abs=1e-4)
    assert fit == pytest.approx(expected, abs=1e-3) and tr.best_fitness == fit
