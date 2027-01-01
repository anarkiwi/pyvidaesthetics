"""Forecast origins and frozen response models."""

# pylint: disable=missing-function-docstring

import numpy as np
import pytest

from pyvidaesthetics.horizons import Direct, adaptive, errors, examples, initial_expert


def test_future_output_cannot_enter_predictors():
    values = np.arange(144, dtype=np.float32).reshape(24, 2, 3)
    plan = np.arange(24)[:, None]
    for h in [1, 4, 9]:
        at = 12
        first = examples(values, h, states=plan, period=4)
        edited = values.copy()
        edited[at + 1 :, :, 1:] = 0
        second = examples(edited, h, states=plan, period=4)
        i = np.searchsorted(first.target, at + h)
        assert first.target[i] == at + h
        assert first.seasonal[i] == values[at - (-h % 4), 0, 1]
        np.testing.assert_array_equal(first.history[i], values[at, :, 1])
        np.testing.assert_array_equal(first.source[i], values[at + h, :, 0])
        assert first.control[i, 2] == h
        assert second.seasonal[i] == first.seasonal[i]
        for key, x in first.designs().items():
            np.testing.assert_array_equal(second.designs()[key][i], x[i])


def test_no_history_or_target_spans_a_gap():
    x = np.ones((14, 2, 3), dtype=np.float32)
    x[6] = np.nan
    x[7, 1] = np.nan
    assert examples(x, 3).target.tolist() == [3, 4, 5, 11, 12, 13]
    assert examples(x, 1, period=4).target.tolist() == [4, 5, 11, 12, 13]
    assert not examples(x, 15, period=16).target.size


def test_response_learns_state_dependent_gain_on_unseen_trajectory():
    def data(seed):
        rng = np.random.default_rng(seed)
        x = rng.random((160, 2, 3), dtype=np.float32) * np.float32(30)
        plan = rng.integers(0, 2, (len(x), 1))
        x[:, 0, 0] = rng.choice([2, 12], len(x))
        x[:, 0, 1] = 3 + plan[:, 0].astype(np.float32) * x[:, 0, 0]
        return examples(x, 5, states=plan), x[:, 0, 1]

    train, y = data(7)
    fit = Direct.fit([train], [y])
    test, truth = data(9)
    pred = fit.predict(test)
    np.testing.assert_allclose(pred["full"], truth[test.target], atol=1e-10)
    np.testing.assert_allclose(pred["planned"], truth[test.target], atol=1e-10)
    assert np.mean(abs(pred["combined"] - truth[test.target])) > 1
    assert np.all(pred["mean"] == y[5:].mean())
    assert np.array_equal(pred["persistence"], truth[:-5])


@pytest.mark.parametrize(
    "args",
    [
        {"horizon": 0},
        {"horizon": True},
        {"horizon": 1, "period": -1},
        {"horizon": 1, "states": np.ones((5, 2), dtype=np.float32)},
    ],
)
def test_invalid_arguments(args):
    with pytest.raises(ValueError):
        examples(np.ones((4, 1, 3), dtype=np.float32), **args)


@pytest.mark.parametrize("horizon", [1, 3, 9, 50])
def test_delayed_choices_match_online_replay(horizon):
    rng = np.random.default_rng(91)
    values = rng.random((48, 2, 3), dtype=np.float32)
    values[18] = np.nan
    values[[5, 12, 30], 1, 0] = np.nan
    sample = examples(values, horizon, states=np.zeros((len(values), 1), dtype=np.float32))
    names = ("persistence", "planned", "full", "history")
    predictions = {name: rng.random(len(sample.target), dtype=np.float32) for name in names}
    truth = values[:, 0, 1]
    result, counts, cold = adaptive(sample, predictions, truth)
    expected = dict.fromkeys(names, 0)
    unresolved = 0
    for i, target in enumerate(sample.target):
        losses = dict.fromkeys(names, np.float32(0))
        for j, previous in enumerate(sample.target[:i]):
            if previous <= target - horizon and (previous < 18) == (target < 18):
                for name in names:
                    losses[name] += abs(predictions[name][j] - truth[previous])
        unresolved += not any(losses.values())
        winner = min(names, key=losses.get)
        assert result[i] == predictions[winner][i]
        expected[winner] += 1
    assert counts == expected
    assert cold.sum() == unresolved


def test_cold_start_and_errors():
    x = np.arange(24, dtype=np.float32).reshape(12, 1, 2)
    sample = examples(x, 1)
    y = x[:, 0, 1]
    assert initial_expert([sample], [y], ["a"])["expert"] == "persistence"
    result = initial_expert([sample, sample], [y, y], ["a", "b"])
    assert result["folds"] == 2 and result["mae"]["source"] == 0
    assert result["mae"]["persistence"] == 2
    error = np.array([[3], [-4]], dtype=np.float32)
    assert errors(error, slice(None), ["m"])["mae"]["m"] == 3.5
    assert errors(error, slice(0), ["m"]) == {"events": 0}
    with pytest.raises(ValueError):
        Direct.fit([examples(x, 13)], [y])
    with pytest.raises(ValueError):
        examples(y, 1)
