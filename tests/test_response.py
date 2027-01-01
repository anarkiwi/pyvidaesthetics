"""Known transients and gaps in measured responses."""

# pylint: disable=missing-function-docstring

import numpy as np

from pyvidaesthetics.response import differences, lag_scores, moving


def test_signed_rank_lags():
    series = np.zeros(400, dtype=np.float32)
    frames = np.arange(0, 400, 20)
    series[frames] = 3
    series[frames + 1] = 2
    series[frames + 2] = 1
    series[frames + 4] = 1
    params, z, steps = lag_scores([differences(series, frames, np.ones_like(frames))])
    assert params == (1,)
    assert steps[0, :4].tolist() == [20, 20, 20, 0]
    assert z.dtype == np.float32
    assert np.all(z[:, [0, 1, 2, 4]] > 3)
    assert moving(z[0], 3, (0, 1)) == 2
    assert moving(z[1], 6, (0, 1)) == -1
    assert moving(z[0], 3, (0, 1, 2)) == 2


def test_coincident_steps_and_empty_parts():
    diff, sole = differences(np.arange(20, dtype=np.float32), np.array([2, 2, 10]), np.array([1, 2, 3]))
    assert sole.tolist() == [0, 3]
    assert diff[0, 0] == -5.5
    assert np.isnan(diff[0, -1])
    assert diff[1, -1] == -3
    assert lag_scores([])[1].shape == (1, 0)
    assert differences(np.ones(1, dtype=np.float32), np.empty(0, int), np.empty(0, int))[0].shape == (0, 0)


def test_large_signed_rank_evidence_stays_finite():
    _, z, _ = lag_scores([(np.ones((400, 1), dtype=np.float32), np.ones(400, dtype=int))])
    assert np.isfinite(z).all() and z[0, 0] == 20
