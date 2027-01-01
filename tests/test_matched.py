"""Control matching, empirical tails and effective evidence."""

# pylint: disable=missing-function-docstring

import numpy as np
import pytest

from pyvidaesthetics import matched as mt


def test_selection_and_robust_spread():
    source = np.arange(1100, dtype=np.float32)
    frames = np.arange(len(source))
    controls = np.arange(0, 1100, 30)
    out = source**2
    residual, spread = mt.matched_change(out, source, frames, controls, 1)
    assert residual.dtype == spread.dtype == np.float32
    for i in (0, 1, 15, 30, 540, 1023, 1024, 1099):
        near = sorted(set(controls.tolist()) - {i}, key=lambda j, i=i: (abs(j - i), j))[:6]
        centre = np.median(out[near])
        assert residual[i] == out[i] - centre
        assert spread[i] == pytest.approx(np.float32(1.4826) * np.median(abs(out[near] - centre)))
    assert np.isnan(mt.matched_scores(out, source, frames, controls[:0], 1)).all()
    result = mt.matched_scores(out, source, frames, controls[:1], np.float32(0.25))
    assert np.isnan(result[0]) and result[1] == 4


def test_mid_p_and_combination():
    values = np.array([100, -1, 5], dtype=np.float32)
    p = mt.tail_p(values, np.arange(10, dtype=np.float32))
    assert p.tolist() == pytest.approx([0.5 / 11, 10.5 / 11, 5 / 11])
    assert mt.fisher_z(np.empty(0, dtype=np.float32)) == (0, 0)
    assert mt.fisher_z(np.array([0.5], dtype=np.float32))[0] == pytest.approx(0)
    assert mt.fisher_z(np.array([0.9], dtype=np.float32))[0] == pytest.approx(-1.2815516)
    assert (
        mt.fisher_z_log(np.full(30, -2000, dtype=np.float32))[0]
        > mt.fisher_z_log(np.full(30, -1000, dtype=np.float32))[0]
        > 30
    )
    assert mt.effective(np.ones(30, dtype=np.float32)) == 30
    assert mt.effective(np.arange(30, dtype=np.float32)) < 5
    assert mt.Regime(np.arange(4), {1: 2}).of(1, np.arange(4)).tolist() == [0, 1, 0, 1]
