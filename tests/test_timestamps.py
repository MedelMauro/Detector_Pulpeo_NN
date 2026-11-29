"""Pruebas del saneamiento de marcas de tiempo."""

import numpy as np
import pytest

from pulpeo.ingestion.timestamps import TimestampSanitizer


def run(raw, **kw):
    s = TimestampSanitizer(30.0, **kw)
    out = [s.update(r) for r in raw]
    return np.array([t for t, _ in out]), [c for _, c in out], s


def test_clean_sequence_is_unchanged():
    raw = [i * 33.3 for i in range(50)]
    t, flags, s = run(raw)
    assert np.allclose(t, raw)
    assert not any(flags) and s.corrected_count == 0


def test_variable_fps_is_respected_by_default():
    # la cámara baja de 30 a 3 FPS y vuelve; los saltos son legítimos.
    raw = [i * 33.3 for i in range(20)]
    raw += [raw[-1] + 333.3 * k for k in range(1, 11)]
    raw += [raw[-1] + 33.3 * k for k in range(1, 11)]
    t, flags, _ = run(raw)
    assert np.allclose(t, raw)
    assert not any(flags)


def test_backward_jump_is_corrected_and_timeline_stays_increasing():
    # patrón observado en L9_C1.mp4 (retroceso de PTS).
    raw = [0, 33, 66, 100, 2600, 133, 166, 200]
    t, flags, s = run(raw)
    assert np.all(np.diff(t) > 0)
    assert s.corrected_count >= 1
    # tras el retroceso, el espaciado original se respeta
    assert np.allclose(np.diff(t[-3:]), np.diff(raw[-3:]))


def test_gap_above_max_gap_ms_is_corrected():
    raw = [0, 33, 66, 2066, 2099]
    t, flags, _ = run(raw, max_gap_ms=1000)
    assert flags[3] is True
    assert t[3] - t[2] == pytest.approx(33, abs=1)
    assert t[4] - t[3] == pytest.approx(33, abs=1)


def test_relative_rule_only_when_enabled():
    # con max_gap_factor=3 un salto de 300 ms (a ~30 FPS) se corrige.
    raw = [i * 33.3 for i in range(10)] + [333 + 300 + i * 33.3 for i in range(5)]
    _, flags_default, _ = run(raw)
    _, flags_factor, _ = run(raw, max_gap_factor=3.0)
    assert not any(flags_default)
    assert any(flags_factor)


def test_restart_continues_timeline():
    s = TimestampSanitizer(10.0)
    for r in [0, 100, 200]:
        s.update(r)
    s.restart()
    t, corrected = s.update(0)
    assert t == pytest.approx(300) and corrected is False
    assert s.update(100) == (pytest.approx(400), False)


def test_missing_pts_uses_typical_dt():
    s = TimestampSanitizer(10.0)
    s.update(0)
    t, corrected = s.update(None)
    assert t == pytest.approx(100) and corrected is True
