"""Structural segmentation of feature sequences by Foote checkerboard novelty."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import find_peaks

__all__ = ["Section", "feature_novelty", "novelty", "segment", "self_similarity"]

_EPS = np.float32(1e-12)


@dataclass(frozen=True)
class Section:
    """One labelled span in seconds."""

    start: float
    end: float
    label: str
    destroy: bool = False

    @property
    def duration(self) -> float:
        """Section length in seconds."""
        return self.end - self.start


def _unit(feat):
    x = np.asarray(feat, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=0, keepdims=True) + _EPS)


def self_similarity(feat: np.ndarray) -> np.ndarray:
    """Cosine self-similarity matrix of a (dimensions, frames) feature sequence."""
    unit = _unit(feat)
    return unit.T @ unit


def _kernel(length, kernel_frames):
    half = max(1, min(kernel_frames // 2, length // 2))
    x = np.arange(-half, half + 1, dtype=np.float32) * (np.float32(2) / np.float32(half))
    return np.sign(x) * np.exp(np.float32(-0.5) * x * x)


def _scale(values):
    values -= values.min()
    return values / (values.max() + _EPS)


def novelty(ssm: np.ndarray, *, kernel_frames: int) -> np.ndarray:
    """Checkerboard response on the diagonal of a similarity matrix with nearest-edge extension."""
    matrix = np.asarray(ssm, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("expected a nonempty square similarity matrix")
    weights = _kernel(len(matrix), kernel_frames)
    padded = np.pad(matrix, weights.size // 2, mode="edge")
    blocks = sliding_window_view(padded, (weights.size, weights.size)).diagonal()
    rows = np.einsum("ijt,i->jt", blocks, weights)
    return _scale(np.einsum("jt,j->t", rows, weights))


def feature_novelty(feat: np.ndarray, *, kernel_frames: int) -> np.ndarray:
    """Evaluate checkerboard novelty directly on (dimensions, frames) features.

    For a window X of unit columns and signed weights w, the diagonal response
    w.T @ (X.T @ X) @ w equals the squared norm of X @ w. The window view
    uses O(dimensions * frames) storage including edge padding.
    """
    unit = _unit(feat)
    weights = _kernel(unit.shape[1], kernel_frames)
    half = weights.size // 2
    padded = np.pad(unit, ((0, 0), (half, half)), mode="edge")
    windows = sliding_window_view(padded, weights.size, axis=1)
    response = np.einsum("dtk,k->dt", windows, weights)
    return _scale(np.einsum("dt,dt->t", response, response))


def _labels(means):
    similarity = self_similarity(means)
    off = similarity[np.triu_indices(len(similarity), k=1)]
    threshold = np.median(off) if off.size else np.float32(1)
    labels = []
    next_label = ord("A")
    for index, row in enumerate(similarity):
        nearest = int(row[:index].argmax()) if index else None
        if nearest is not None and row[nearest] > threshold:
            labels.append(labels[nearest])
        else:
            labels.append(chr(next_label))
            next_label += 1
    return labels


def segment(
    feat: np.ndarray,
    rate: float,
    *,
    kernel_s: float = 8.0,
    min_section_s: float = 6.0,
    prominence_sigma: float = 1.0,
) -> tuple[Section, ...]:
    """Sections from novelty peaks, labelled by mutual similarity of section means."""
    feat = np.asarray(feat, dtype=np.float32)
    n = feat.shape[1]
    fps = np.float32(rate)
    if n < 4:
        return (Section(0.0, float(np.float32(n) / fps), "A"),)
    strength = feature_novelty(feat, kernel_frames=max(3, int(np.float32(kernel_s) * fps)))
    peaks, _ = find_peaks(
        strength,
        distance=max(1, int(np.float32(min_section_s) * fps)),
        prominence=np.float32(prominence_sigma) * strength.std(),
    )
    bounds = np.r_[0, peaks, n]
    means = np.add.reduceat(feat, bounds[:-1], axis=1) / np.diff(bounds).astype(np.float32)
    seconds = bounds.astype(np.float32) / fps
    return tuple(
        Section(float(a), float(b), label) for a, b, label in zip(seconds[:-1], seconds[1:], _labels(means))
    )
