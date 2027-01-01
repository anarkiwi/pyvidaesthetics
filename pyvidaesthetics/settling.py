"""Window lengths needed to detect motion following on correlated footage."""

from typing import Sequence
import numpy as np
from .survival import SIGMA, critical_z, effective_samples


def effect_sizes(ti: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Per frame, the least follow the planner's dead-bar test can tell from none over the bar it is in.

    Over a bar of ``n`` effective samples of the footage's TI, a follow is called once its Fisher z
    passes :func:`critical_z`, so the least is ``tanh(z / sqrt(n - 3))``; NaN where a bar is too short.
    """
    ti = np.asarray(ti, dtype=np.float32)
    edges = np.unique(np.clip(np.r_[0, np.asarray(edges, dtype=np.int64), ti.size], 0, ti.size))
    out = np.full(ti.size, np.nan, dtype=np.float32)
    for a, b in zip(edges[:-1], edges[1:]):
        n = effective_samples(ti[a:b], ti[a:b]) if b - a > 2 else 0.0
        if n > 3.0:
            out[a:b] = np.tanh(np.float32(critical_z()) / np.sqrt(np.float32(n - 3)))
    return out


def _lag1_growing(y: np.ndarray) -> np.ndarray:
    """Lag-one autocorrelation of ``y[:h]`` for every ``h`` from 1, as :mod:`survival` measures it."""
    n = np.arange(1, y.size + 1, dtype=np.float32)
    y = y - y[0]
    s, q = np.cumsum(y), np.cumsum(y * y)
    c = np.r_[np.float32(0), np.cumsum(y[:-1] * y[1:])]
    mean = s / n
    den = q - n * mean**2
    num = c - mean * ((s - y) + (s - y[0])) + (n - 1) * mean**2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((den > 0) & (n > 2), num / den, 0.0)


def hold_at(ti: np.ndarray, effect: float, start: int, sigma: float = SIGMA) -> int:
    """Frames from ``start`` the follow test needs to see a follow of ``effect`` at the evidence's power.

    That is ``atanh(effect) * sqrt(n_eff - 3)`` reaching ``critical_z() + sigma``, a miss as rare as a
    false call, ``n_eff`` the footage TI's own effective samples; 0 if the clip ends first.
    """
    y = np.asarray(ti[start:], dtype=np.float32)
    if not y.size or not np.isfinite(effect) or effect <= 0:
        return 0
    a = _lag1_growing(y)
    n_eff = np.arange(1, y.size + 1, dtype=np.float32) * (1.0 - a * a) / (1.0 + a * a)
    target = np.float32(critical_z() + sigma)
    gain = target if effect >= 1 else min(np.arctanh(np.float32(effect)), target)
    z = gain * np.sqrt(np.maximum(n_eff - 3, 0))
    enough = np.flatnonzero(z >= target)
    return int(enough[0]) + 1 if enough.size else 0


def holds(ti: np.ndarray, edges: np.ndarray, starts: Sequence[int] | None = None) -> np.ndarray:
    """:func:`hold_at` for each start, ``effect`` the bar's (:func:`effect_sizes`); every frame by default."""
    effect = effect_sizes(ti, edges)
    starts = np.arange(np.size(ti)) if starts is None else np.asarray(starts, dtype=np.int64)
    return np.array([hold_at(ti, float(effect[t]), int(t)) for t in starts], dtype=np.int64)
