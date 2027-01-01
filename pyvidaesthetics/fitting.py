"""Float32 response curves, interactions and path dependence for repeated measurements."""

import numpy as np
from scipy import linalg


def robust_scale(values, axis=0):
    """Scale by median absolute deviation with a standard deviation fallback."""
    values = np.asarray(values, dtype=np.float32)
    mad = np.median(np.abs(values - np.median(values, axis=axis, keepdims=True)), axis=axis)
    scale = 1.4826 * mad
    fallback = values.std(axis=axis)
    return np.where(scale > 0, scale, np.where(fallback > 0, fallback, 1.0))


def noise(params, metrics, *, noise_floor=0.05):
    """Measurement noise per metric, from replicated parameter vectors."""
    metrics = np.asarray(metrics, dtype=np.float32)
    floor = np.full(metrics.shape[1], noise_floor, dtype=np.float32)
    if metrics.size == 0:
        return floor
    _, inverse, counts = np.unique(params, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    replicated = counts[inverse] > 1
    if replicated.sum() < 4:
        return floor
    sums = np.zeros((counts.size, metrics.shape[1]), dtype=np.float32)
    np.add.at(sums, inverse, metrics)
    residual = metrics[replicated] - (sums / counts[:, None].astype(np.float32))[inverse[replicated]]
    return np.maximum(1.4826 * np.median(np.abs(residual), axis=0), floor)


def _bandwidths(unique):
    """Candidate kernel widths: the per-value-mean limit, then dyadic from the least gap to the span."""
    gap, span = np.float32(np.diff(unique).min()), np.float32(unique[-1] - unique[0])
    return np.r_[
        np.float32(0),
        np.minimum(
            gap * np.exp2(np.arange(int(np.ceil(np.log2(span / gap))) + 1, dtype=np.float32)),
            span,
        ),
    ]


def _weights(excess, width):
    """Gaussian kernel weights over squared distances in excess of each row's nearest, at ``width``."""
    if width == 0:
        return (excess == 0).astype(np.float32)
    return np.exp(-0.5 * excess / width**2)


def curve(values, metrics):
    """E[metrics | values] at each distinct value, by Nadaraya-Watson with a Gaussian kernel.

    The width minimises the leave-one-out squared error summed over the columns, the narrowest
    on a tie; each row's weights are shifted by its nearest other record, so none underflows and
    replicates leave their own mean in reach as the width shrinks.
    """
    metrics = np.asarray(metrics, dtype=np.float32)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    sums = np.zeros((unique.size, metrics.shape[1]), dtype=np.float32)
    np.add.at(sums, inverse, metrics)
    if unique.size < 2:
        return unique, sums / counts[:, None].astype(np.float32)
    counts = counts.astype(np.float32)
    d2 = np.square(np.subtract.outer(unique, unique, dtype=np.float32))
    others = d2 + np.diag(np.where(counts > 1, np.float32(0), np.float32(np.inf)))
    excess = others - others.min(axis=1, keepdims=True)

    def loo(width):
        kernel = _weights(excess, width)
        own = np.diag(kernel)[inverse]
        num, den = kernel @ sums, kernel @ counts
        fit = (num[inverse] - own[:, None] * metrics) / (den[inverse] - own)[:, None]
        return float(np.square(metrics - fit).sum())

    widths = _bandwidths(unique)
    best = widths[int(np.argmin([loo(w) for w in widths]))]
    kernel = _weights(d2, best)
    return unique, (kernel @ sums) / (kernel @ counts)[:, None]


def hysteresis(order, values, metric, floor):
    """True when ascending and descending passes disagree consistently at shared setpoints.

    The threshold is the noise floor rather than the replicate estimate: replicates
    of a hysteresis plan differ by path, which is the effect being measured.
    """
    metric = np.asarray(metric, dtype=np.float32)
    if order.size < 4:
        return False
    direction = np.sign(np.diff(values[order]))
    up, down = order[1:][direction > 0], order[1:][direction < 0]
    if up.size == 0 or down.size == 0:
        return False
    shared = np.intersect1d(values[up], values[down])
    if shared.size == 0:
        return False
    gaps = [metric[up[values[up] == v]].mean() - metric[down[values[down] == v]].mean() for v in shared]
    return bool(abs(np.median(gaps)) > 2.0 * floor)


def regression_effects(params, metrics, varying):
    """Standardized main effects from a design that varies every parameter at once.

    A Sobol sweep has no one-at-a-time subset, and the alternative is attributing
    the whole sweep's variation to every parameter alike, which makes them indistinguishable.
    """
    metrics = np.asarray(metrics, dtype=np.float32)
    x = params[:, varying].astype(np.float32)
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)
    y = (metrics - metrics.mean(axis=0)) / (metrics.std(axis=0) + 1e-12)
    beta = linalg.lstsq(np.column_stack([np.ones(len(x), dtype=np.float32), x]), y)[0]
    return {j: np.abs(beta[i + 1]) for i, j in enumerate(varying)}


def _filled_mean(values, axis=None):
    """Mean over the filled cells, where an empty slice is zero rather than a warning."""
    filled = np.isfinite(values)
    total = np.where(filled, values, 0.0).sum(axis=axis, keepdims=True)
    count = filled.sum(axis=axis, keepdims=True, dtype=np.float32)
    return np.divide(total, count, out=np.zeros_like(total, dtype=np.float32), where=count > 0)


def _pair_strength(response, a_bins, b_bins, shape, min_filled):
    flat = a_bins * shape[1] + b_bins
    counts = np.bincount(flat, minlength=shape[0] * shape[1]).astype(np.float32)
    sums = np.zeros_like(counts)
    np.add.at(sums, flat, response)
    cells = np.where(counts > 0, sums / np.maximum(counts, 1.0), np.nan).reshape(shape)
    filled = np.isfinite(cells)
    if filled.mean(dtype=np.float32) < min_filled:
        return 0.0
    residual = cells - (_filled_mean(cells, axis=1) + _filled_mean(cells, axis=0) - _filled_mean(cells))
    return float(np.sqrt(np.mean(residual[filled] ** 2)))


def _bins(column, q):
    ranks = np.unique(column, return_inverse=True)[1].ravel()
    return np.minimum(ranks * q // max(ranks.max() + 1, 1), q - 1)


def interactions(params, response, varying, *, bins=4, min_strength=0.05, min_filled=0.75):
    """One-based pairs ranked by non-additivity: residual of a row-plus-column model over a binned grid."""
    response = np.asarray(response, dtype=np.float32)
    scale = float(np.ptp(response)) or 1.0
    ranked = {j: _bins(params[:, j], bins) for j in varying}
    found = []
    for i, a in enumerate(varying):
        for b in varying[i + 1 :]:
            strength = _pair_strength(response, ranked[a], ranked[b], (bins, bins), min_filled)
            if strength / scale >= min_strength:
                found.append((int(a + 1), int(b + 1), float(strength / scale)))
    return sorted(found, key=lambda t: t[2], reverse=True)


def principal_response(metrics):
    """Scalar response: the first principal component of the standardized metrics."""
    metrics = np.asarray(metrics, dtype=np.float32)
    centered = metrics - metrics.mean(axis=0)
    _, _, right = linalg.svd(centered, full_matrices=False)
    component = centered @ right[0]
    return component * np.sign(right[0, int(np.argmax(np.abs(right[0])))] or 1.0)
