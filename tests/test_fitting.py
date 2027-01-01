"""Model-free characterization of array responses."""

# pylint: disable=missing-function-docstring
import numpy as np
import pytest
from pyvidaesthetics import fitting as fit, settling
from pyvidaesthetics.survival import effective_samples, critical_z, SIGMA, follow_z


def test_scale_and_noise():
    x = np.array([[1, 0], [1, 1], [1, 2]], dtype=np.float32)
    np.testing.assert_allclose(fit.robust_scale(x), [1, 1.4826])
    assert fit.noise(x, x).dtype == np.float32
    assert fit.noise(x, x[:, :0]).size == 0
    replicated = np.repeat(x, 2, axis=0)
    y = np.tile([0, 2], 3)[:, None]
    assert fit.noise(replicated, y)[0] == pytest.approx(1.4826)


def test_curve():
    x = np.array([0, 0, 1, 1])
    y = np.array([[0], [2], [9], [11]])
    unique, curve = fit.curve(x, y)
    assert curve.dtype == np.float32
    assert unique.tolist() == [0, 1]
    np.testing.assert_allclose(curve[:, 0], [1, 10])
    _, flat = fit.curve(x[:2], y[:2])
    assert flat.tolist() == [[1]]


def test_hysteresis():
    x = np.array([0, 1, 2, 1, 0])
    rows = np.arange(len(x))
    assert fit.hysteresis(rows, x, np.array([0, 1, 2, 4, 0]), 0.1)
    assert not fit.hysteresis(rows, x, x, 0.1)
    assert not fit.hysteresis(rows[:2], x, x, 0.1)
    assert not fit.hysteresis(rows, rows, x, 0.1)
    assert not fit.hysteresis(rows, np.array([0, 1, 2, 3, 0]), x, 0.1)


def test_joint_design():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    response = x[:, 0] ^ x[:, 1]
    assert fit.interactions(x, response, [0, 1], bins=2) == [(1, 2, 0.5)]
    assert not fit.interactions(x, response, [0, 1])
    effects = fit.regression_effects(x, x, [0, 1])
    assert effects[0].dtype == np.float32
    np.testing.assert_allclose(effects[0], [1, 0], atol=1e-6)
    projected = fit.principal_response(x[:, :1])
    assert projected.dtype == np.float32
    np.testing.assert_allclose(projected, [-0.5, -0.5, 0.5, 0.5])


def test_hold_length():
    ti = np.random.default_rng(1).standard_normal(500, dtype=np.float32)
    effects = settling.effect_sizes(ti, [2])
    assert effects.dtype == np.float32 and np.isnan(effects[0])
    assert settling.hold_at(ti, 0, 0) == 0
    assert settling.hold_at(ti, 0.01, 0) == 0
    assert settling.holds(ti, [2], starts=[0, 499]).tolist() == [0, 0]
    h = settling.hold_at(ti, 0.8, 10)
    assert h > 4
    for length in [h - 1, h]:
        values = ti[10 : 10 + length]
        power = follow_z(0.8, effective_samples(values, values))
        assert (power >= critical_z() + SIGMA) == (length == h)
