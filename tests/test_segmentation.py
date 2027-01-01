"""Compare direct feature segmentation with a dense checkerboard reference."""

# pylint: disable=missing-function-docstring

import numpy as np
import pytest

from pyvidaesthetics import segmentation as seg


def dense_response(matrix, kernel_frames):
    """Apply the full two-dimensional checkerboard to each padded diagonal block."""
    radius = max(1, min(kernel_frames // 2, len(matrix) // 2))
    x = np.arange(-radius, radius + 1, dtype=np.float32) * np.float32(2) / np.float32(radius)
    weights = np.sign(x) * np.exp(-np.square(x) / np.float32(2))
    checkerboard = np.outer(weights, weights)
    padded = np.pad(matrix, radius, mode="edge")
    size = weights.size
    values = np.empty(len(matrix), dtype=np.float32)
    for index in range(len(matrix)):
        patch = padded[index : index + size, index : index + size]
        values[index] = np.sum(checkerboard * patch)
    values -= values.min()
    return values / (values.max() + np.float32(1e-12))


@pytest.mark.parametrize("frames,kernel", [(8, 1), (29, 6), (40, 15), (24, 100)])
def test_separable_equivalence_with_nearest_edges(frames, kernel):
    features = np.random.default_rng(421).standard_normal((7, frames), dtype=np.float32)
    features[:, 2] = 0
    matrix = seg.self_similarity(features)
    expected = dense_response(matrix, kernel)
    assert matrix.dtype == expected.dtype == np.float32
    for actual in (
        seg.novelty(matrix, kernel_frames=kernel),
        seg.feature_novelty(features, kernel_frames=kernel),
    ):
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected, atol=np.float32(32) * np.spacing(np.float32(1)))


def test_cosine_respects_polarity_and_zero_columns():
    features = np.array([[3, -6, 0, -4], [4, -8, 0, 3]], dtype=np.float32)
    matrix = seg.self_similarity(features)
    np.testing.assert_allclose(matrix[0], np.array([1, -1, 0, 0], np.float32), atol=np.spacing(np.float32(1)))
    assert not matrix[2].any()


@pytest.mark.parametrize("size", [0, 3, 4, 31])
def test_flat_input_is_one_span(size):
    features = np.ones((3, size), np.float32)
    (section,) = seg.segment(features, 2)
    duration = np.float32(size) * np.float32(0.5)
    assert section == seg.Section(0, duration, "A")
    assert section.duration == duration and not section.destroy


@pytest.mark.parametrize("shape", [(2, 3), (0, 0), (4,)])
def test_invalid_similarity_matrix(shape):
    with pytest.raises(ValueError, match="square"):
        seg.novelty(np.empty(shape, dtype=np.float32), kernel_frames=3)


def test_recurring_sections_only_compare_their_means(monkeypatch):
    features = np.repeat(np.eye(2, dtype=np.float32)[:, [0, 1, 0]], 20, axis=1)
    cosine = seg.self_similarity
    widths = []

    def measure(feat):
        widths.append(feat.shape[1])
        return cosine(feat)

    monkeypatch.setattr(seg, "self_similarity", measure)
    sections = seg.segment(features, 1, kernel_s=8, min_section_s=5)
    assert widths == [3]
    assert [(s.start, s.end, s.label) for s in sections] == [(0, 19, "A"), (19, 39, "B"), (39, 60, "A")]
