"""Step response relative to the settled half of each quiet interval."""

from typing import Iterable, Sequence

import numpy as np
from scipy.special import ndtri  # pylint: disable=no-name-in-module
from scipy.stats import wilcoxon


def differences(scores: np.ndarray, frames: np.ndarray, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per step frame, its score at each lag less the median of where it settled, and its sole parameter.

    A step's quiet period ``w`` runs to the next landing (the take's end for the last); lags below
    ``w // 2`` are compared with the median score over the rest of it, NaN elsewhere. The parameter
    is 0 where several landed together.
    """
    scores = np.asarray(scores, dtype=np.float32)
    count = scores.size
    at, first = np.unique(frames, return_index=True)
    solo = np.bincount(np.searchsorted(at, frames), minlength=at.size) == 1
    sole = np.where(solo, params[first], 0)
    width = np.r_[at[1:], count] - at
    lags = int(width.max() // 2) if at.size else 0
    index = at[:, None] + np.arange(lags)
    diff = np.where(np.arange(lags) < (width // 2)[:, None], scores[np.clip(index, 0, count - 1)], np.nan)
    settled = np.array(
        [
            (
                np.nanmedian(scores[f + w // 2 : f + w])
                if np.isfinite(scores[f + w // 2 : f + w]).any()
                else np.nan
            )
            for f, w in zip(at, width)
        ],
        dtype=np.float32,
    )
    return diff - settled[:, None], sole


def moving(scores: np.ndarray, critical: float, landing_lags: Sequence[int]) -> int:
    """Last significant lag in a fixed sequence starting with a joint landing test."""
    z = np.where(np.isfinite(scores), scores, -np.inf) > critical
    landing = [k for k in landing_lags if k < z.size and z[k]]
    if not landing:
        return -1
    past = max(landing_lags) + 1
    k = past
    while k < z.size and z[k]:
        k += 1
    return k - 1 if k > past else max(landing)


def lag_scores(
    parts: Iterable[tuple[np.ndarray, np.ndarray]],
) -> tuple[tuple[int, ...], np.ndarray, np.ndarray]:
    """Pool signed-rank departures from settled values by lag and by parameter.

    Row zero pools every step. Remaining rows follow the returned parameter IDs.
    Tests omit unavailable lags and leave all-zero contrasts undefined.
    """
    parts = list(parts)
    lags = max((d.shape[1] for d, _ in parts), default=0)
    diff = np.concatenate(
        [
            np.pad(np.asarray(d, dtype=np.float32), ((0, 0), (0, lags - d.shape[1])), constant_values=np.nan)
            for d, _ in parts
        ]
        or [np.zeros((0, lags), dtype=np.float32)]
    )
    sole = np.concatenate([s for _, s in parts] or [np.zeros(0, dtype=np.int64)])
    params = tuple(int(p) for p in np.unique(sole[sole > 0]))
    rows = (np.ones(sole.size, dtype=bool), *(sole == p for p in params))
    z = np.full((len(rows), lags), np.nan, dtype=np.float32)
    steps = np.zeros((len(rows), lags), dtype=np.int64)
    for r, mask in enumerate(rows):
        for k in range(lags):
            d = diff[mask, k]
            d = d[np.isfinite(d)]
            if np.count_nonzero(d):
                steps[r, k] = d.size
                tail = np.float32(wilcoxon(d).pvalue) * np.float32(0.5)
                z[r, k] = -ndtri(tail) if tail else abs(wilcoxon(d, method="approx").zstatistic)
    return params, z, steps
