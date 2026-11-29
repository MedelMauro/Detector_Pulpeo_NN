"""Piezas comunes de la detección de pulpeo."""

import numpy as np
import pytest

from pulpeo.detection.alarm import HysteresisAlarm
from pulpeo.detection.calibration import (
    expected_calibration_error,
    fit_temperature,
    nll,
    softmax,
)
from pulpeo.detection.classes import family
from pulpeo.detection.preprocess import crop_roi, square_box
from pulpeo.detection.temporal import FeatureWindow, TimeSampler


def test_square_box_contains_roi_and_stays_inside():
    # el recorte es cuadrado, contiene la ROI y se desplaza hacia adentro de la imagen.
    roi = [(1000, 100), (1250, 100), (1250, 300), (1000, 300)]
    x0, y0, side = square_box((1280, 720), roi)
    assert side == 250 and x0 + side <= 1280 and y0 >= 0
    assert x0 <= 1000 and x0 + side >= 1250 and y0 <= 100 and y0 + side >= 300
    assert square_box((1280, 720), None) == (280, 0, 720)  # sin ROI: cuadrado central


def test_crop_roi_size_and_padding():
    # siempre 224×224; si la ROI es más alta que la imagen se rellena con negro.
    img = np.full((100, 400, 3), 200, np.uint8)
    out = crop_roi(img, [(0, 0), (399, 0), (399, 99), (0, 99)])
    assert out.shape == (224, 224, 3)
    assert out[0, 112].max() == 0 and out[112, 112].min() == 200


def test_time_sampler_is_independent_of_fps():
    # a 2 FPS de muestreo se acepta ~1 cuadro cada 0,5 s, venga el video a 30 o a 3 FPS.
    for src_fps in (30.0, 3.0):
        s = TimeSampler(2.0)
        t = np.arange(0, 10, 1 / src_fps)
        kept = [x for x in t if s.accept(float(x))]
        assert len(kept) == pytest.approx(20, abs=1)
        assert np.all(np.diff(kept) >= 0.3)
    s = TimeSampler(2.0)
    assert s.accept(5.0) and not s.accept(5.1) and s.accept(1.0)  # retroceso: reinicia


def test_feature_window_fixed_steps_and_gaps():
    # la ventana entrega siempre `steps` vectores; con un hueco largo no entrega nada.
    w = FeatureWindow(window_s=4.0, steps=8)
    assert w.array() is None
    for i in range(9):  # 0..4 s a 2 FPS
        w.add(i * 0.5, np.array([i], np.float32))
    a = w.array()
    assert a.shape == (8, 1) and a[-1, 0] == 8 and a[0, 0] == 1
    w2 = FeatureWindow(window_s=4.0, steps=8)
    for t in (0.0, 0.5, 3.5, 4.0):  # hueco de 3 s > window_s / 2
        w2.add(t, np.zeros(1))
    assert w2.array() is None


def test_temperature_scaling_reduces_overconfidence():
    # con logits sobreconfiados, T > 1 baja la NLL y el ECE sin cambiar la predicción.
    rng = np.random.default_rng(0)
    n, k = 2000, 4
    labels = rng.integers(0, k, n)
    logits = rng.normal(0, 1, (n, k))
    correct = rng.random(n) < 0.7  # 70 % de aciertos...
    logits[np.arange(n), np.where(correct, labels, (labels + 1) % k)] += 3.0
    logits *= 3.0  # ...pero con confianza exagerada
    t = fit_temperature(logits, labels)
    assert t > 1.5
    assert nll(logits, labels, t) < nll(logits, labels, 1.0)
    p1, pt = softmax(logits), softmax(logits, t)
    assert expected_calibration_error(pt, labels) < expected_calibration_error(p1, labels)
    assert np.array_equal(p1.argmax(1), pt.argmax(1))


def test_alarm_hysteresis_and_delays():
    # se activa tras on_delay_s sobre el umbral; entre umbrales mantiene el estado.
    a = HysteresisAlarm(on_threshold=0.7, off_threshold=0.4, on_delay_s=2.0, off_delay_s=3.0)
    assert not a.update(0.0, 0.9).active
    assert not a.update(1.0, 0.9).active
    s = a.update(2.0, 0.9)
    assert s.active and s.changed and s.since == 2.0
    assert a.update(3.0, 0.5).active  # entre umbrales: sigue activa
    a.update(4.0, 0.3)
    assert a.update(6.0, 0.3).active  # 2 s bajo el umbral: aún no
    assert not a.update(7.0, 0.3).active


def test_alarm_ignores_spikes_and_invalid_quality():
    # un pico breve no activa; con imagen no válida los temporizadores se reinician.
    a = HysteresisAlarm(on_delay_s=2.0)
    a.update(0.0, 0.95)
    a.update(1.0, 0.1)  # el pico se interrumpe
    assert not a.update(2.5, 0.95).active
    a.update(3.0, 0.95, valid=False)  # cámara sucia: no cuenta
    assert not a.update(4.0, 0.95).active
    assert a.update(6.0, 0.95).active


def test_class_families():
    assert family("pulpeo") == "estado" and family("costrones") == "calidad"
    assert family("incierto") == "incierto"
    with pytest.raises(ValueError):
        family("pulpo")
