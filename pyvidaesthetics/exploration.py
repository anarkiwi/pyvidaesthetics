"""Response-space selection and independent repeat evaluation."""

import numpy as np
from tqdm.auto import trange


def _responses(*values):
    arrays = tuple(np.asarray(x, dtype=np.float32) for x in values)
    if any(
        x.ndim != 2 or not x.size or x.shape != arrays[0].shape or not np.isfinite(x).all() for x in arrays
    ):
        raise ValueError("expected matching finite response matrices")
    return arrays


def _indices(values, start, stop):
    ids = np.asarray(values)
    if ids.ndim != 1 or not ids.size:
        raise ValueError("expected nonempty index vector")
    if (
        ids.dtype.kind not in "iu"
        or ids.min() < start
        or ids.max() >= stop
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("expected distinct eligible indices")
    return ids.astype(np.intp)


def _distance(rows, row):
    delta = rows - row
    return np.abs(delta, out=delta).mean(axis=1)


def farthest_first(predicted, calibration, count):
    """Select candidate indices maximizing minimum mean absolute distance."""
    (rows,) = _responses(predicted)
    (known,) = _responses(calibration)
    if rows.shape[1] != known.shape[1] or not 0 < count <= len(rows):
        raise ValueError("need matching features and enough candidates")
    nearest = np.full(len(rows), np.inf, dtype=np.float32)
    for row in known:
        np.minimum(nearest, _distance(rows, row), out=nearest)
    selected = np.empty(count, dtype=np.intp)
    for i in trange(count, desc="predicted settings", unit="setting", disable=None):
        j = nearest.argmax()
        selected[i] = j
        np.minimum(nearest, _distance(rows, rows[j]), out=nearest)
        nearest[j] = -1
    return selected


def score(first, repeat, prefix, additions):
    """Score independent repeat responses, in mean absolute digital levels."""
    first, repeat = _responses(first, repeat)
    additions = _indices(additions, prefix, len(first))
    if prefix < 1:
        raise ValueError("need calibration rows")
    chosen = np.r_[np.arange(prefix), additions]
    distances = np.stack([_distance(repeat, row) for row in first[chosen]], axis=1)
    sample = repeat[chosen]
    diversity = np.sum(
        [_distance(sample[:i], sample[i]).sum() for i in range(1, len(sample))], dtype=np.float32
    )
    diversity /= np.float32(len(sample) * (len(sample) - 1) // 2)
    matches = distances[additions]
    diagonal = np.arange(len(additions)), np.arange(prefix, len(chosen))
    errors = matches[diagonal]
    matches[diagonal] = np.inf
    return {
        "additions": additions.tolist(),
        "diversity": float(diversity),
        "novelty": float(distances[additions, :prefix].min(axis=1).mean()),
        "coverage_error": float(distances.min(axis=1).mean()),
        "repeat_error": float(errors.mean()),
        "identified": int(np.count_nonzero(errors < matches.min(axis=1))),
    }


def repeat_priority(first, second=None):
    """Rank isolated responses or, after two loads, observed disagreements."""
    if second is None:
        (first,) = _responses(first)
        if len(first) < 2:
            raise ValueError("need two responses")
        risk = np.empty(len(first), dtype=np.float32)
        for i, row in enumerate(first):
            distances = _distance(first, row)
            distances[i] = np.inf
            risk[i] = distances.min()
    else:
        first, second = _responses(first, second)
        risk = np.abs(first - second).mean(axis=1)
    return np.argsort(-risk, kind="stable")


def repeat_errors(loads, selected, *, paired):
    """Evaluate selected revisits and the exact expected MAE of uniform revisits."""
    a, b, c, test = _responses(*loads)
    selected = _indices(selected, 0, len(a))
    original = (a + b) / 2 if paired else a
    median = np.median([a, b, c], axis=0)
    before = np.abs(original - test).mean(axis=1)
    after = np.abs(median - test).mean(axis=1)
    gain = before - after
    return {
        "baseline": float(before.mean()),
        "uniform": float(before.mean() - np.float32(len(selected)) / np.float32(len(gain)) * gain.mean()),
        "selective": float(before.mean() - gain[selected].sum() / np.float32(len(gain))),
        "all": float(after.mean()),
        "improved": int(np.sum(gain[selected] > 0)),
        "worsened": int(np.sum(gain[selected] < 0)),
    }
