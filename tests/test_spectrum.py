"""Radial power spectrum slope and fractal dimension."""

import numpy as np
import pytest
from scipy import fft

from pyvidaesthetics.spectrum import radial_power, spectral_stats
from tests import to_rgb


def power_law_frame(rng, size=128, beta=2.0):
    """Synthetic frame whose power spectrum follows f**-beta."""
    axis = np.arange(size, dtype=np.float32) / size
    freq = np.minimum(axis, 1 - axis)
    freq = np.hypot(freq[:, None], freq)
    freq[0, 0] = 1.0
    spectrum = fft.fft2(rng.standard_normal((size, size), dtype=np.float32)) * freq ** (-beta / 2.0)
    image = np.real(fft.ifft2(spectrum))
    return to_rgb((image - image.min()) / np.ptp(image))


@pytest.mark.parametrize("beta", [1.0, 2.0, 3.0])
def test_slope_recovers_the_synthesized_power_law(beta):
    """The log-log fit returns the exponent used to synthesize the frame."""
    stats = spectral_stats(power_law_frame(np.random.default_rng(3), beta=beta))
    assert stats.slope == pytest.approx(-beta, abs=0.2)
    assert stats.r2 > 0.9


def test_white_noise_is_flat_and_maximally_rough():
    """White noise has near-zero slope, so fractal dimension clamps at 2.0."""
    rng = np.random.default_rng(1)
    stats = spectral_stats(rng.random((64, 64, 3), dtype=np.float32))
    assert abs(stats.slope) < 0.2
    assert stats.fractal_dimension == 2.0


@pytest.mark.parametrize("slope,dimension", [(-2, 1.5), (-3, 1), (-1, 2)])
def test_fractal_dimension_follows_the_slope_relation(monkeypatch, slope, dimension):
    """Known power laws exercise both clamps and the linear interval."""
    freq = np.arange(1, 17, dtype=np.float32) / 32
    monkeypatch.setattr("pyvidaesthetics.spectrum.radial_power", lambda _: (freq, freq**slope))
    stats = spectral_stats(np.zeros((32, 32, 3), dtype=np.float32))
    assert stats.slope == pytest.approx(slope)
    assert stats.fractal_dimension == pytest.approx(dimension)


def test_constant_frame_is_degenerate():
    """A frame with no spectral content returns a null fit."""
    stats = spectral_stats(np.full((32, 32, 3), 0.25, dtype=np.float32))
    assert (stats.slope, stats.r2, stats.fractal_dimension) == (0.0, 0.0, 1.0)


def test_tiny_frame_has_no_radial_bins():
    """Frames smaller than the minimum radial binning return an empty spectrum."""
    freq, power = radial_power(np.zeros((6, 6, 3), dtype=np.float32))
    assert freq.size == 0 and power.size == 0


def test_non_square_frames_are_supported():
    """Radial averaging handles anisotropic frame shapes."""
    rng = np.random.default_rng(7)
    freq, power = radial_power(rng.random((32, 96, 3), dtype=np.float32))
    assert freq.size == power.size > 0 and freq.max() <= 0.55
