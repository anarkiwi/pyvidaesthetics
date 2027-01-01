"""Rhythm extraction and timing on synthetic impulses and known beat grids."""

# pylint: disable=missing-function-docstring

import numpy as np
import pytest

from pyvidaesthetics import audio as F

SR = 8192


def test_click_grid():
    y = np.zeros(SR * 6, dtype=np.float32)
    y[512 :: SR // 2] = 1
    result = F.analyze_audio(y, SR, rng=np.random.default_rng(1), hop=128, n_fft=512)
    assert result.tempo == pytest.approx(120)
    assert result.bar_duration == pytest.approx(2)
    assert result.bands.shape == (0, y.size)
    assert result.onset_ic.shape == result.beats.shape
    np.testing.assert_allclose(np.diff(result.beats), np.float32(0.5))
    peaks = result.times[result.onset_strength > np.float32(0.5)]
    assert peaks.size >= 11
    assert np.max(np.abs(peaks * 2 - np.round(peaks * 2))) < 0.1
    for val in vars(result).values():
        if isinstance(val, np.ndarray):
            assert val.dtype == np.float32


def test_short_and_backend():
    y = np.zeros(16, dtype=np.float32)
    assert F.band_spectrogram(y).dtype == np.float32
    assert F.onset_strength(y, SR).tolist() == [0]
    data = F.analyze_audio(
        y,
        SR,
        rng=np.random.default_rng(1),
        bands=y[None, :],
        backend=lambda **kw: np.arange(4, dtype=np.float32),
    )
    assert data.onset_strength.tolist() == pytest.approx([0, 0.333333, 0.666667, 1], abs=1e-6)
    assert data.bands.shape == (1, 16)
    assert data.phrase_bars == 1


def test_tempo_interpolation():
    beats = np.asarray([0, 1, 1.5], dtype=np.float32)
    grid = np.asarray([0, 0.875, 2], dtype=np.float32)
    assert F.tempo_curve(beats, grid, 80).tolist() == [60, 90, 120]
    assert F.tempo_curve(beats[:2], grid, 80).tolist() == [60] * 3


def test_invalid_inputs():
    y = np.zeros(16, dtype=np.float32)
    with pytest.raises(ValueError):
        F.band_spectrogram(y, hop=0)
    with pytest.raises(ValueError):
        F.tempo_period(y, 0)
    with pytest.raises(ValueError):
        F.onset_strength(y, 0)
    with pytest.raises(ValueError):
        F.beat_track(y, 0)
    with pytest.raises(ValueError):
        F.beat_track(y[:0], 1)
    with pytest.raises(ValueError):
        F.downbeat_times(y, y, 1, meter=0)
    with pytest.raises(ValueError):
        F.tempo_curve(y, y, 80)
    with pytest.raises(ValueError):
        F.analyze_audio(y, SR, rng=np.random.default_rng(1), bands=y)


def test_tempo_period_falls_back_outside_range():
    env = np.zeros(8, dtype=np.float32)
    assert F.tempo_period(env, 2.0, bpm_range=(1000.0, 2000.0)) > 0


def test_information_content_ranks_random_above_periodic():
    rng = np.random.default_rng(0)
    periodic = np.tile(np.arange(2, dtype=np.float32), 256)
    noise = rng.random(512, dtype=np.float32)
    ic = F.information_content
    assert ic(noise, rng=rng).mean() > ic(periodic, rng=rng).mean()
    assert F.information_content(noise, rng=rng).shape == (512,)


def test_onset_prediction_uses_unit_peak_bins_and_no_future_events():
    rng = np.random.default_rng(1)
    onset = np.zeros(21, dtype=np.float32)
    onset[-1] = 0.1
    bits = F.information_content(onset, rng=rng)
    np.testing.assert_array_equal(bits[:-1], F.information_content(onset[:-1], rng=rng))
    assert bits[-1] > bits[0] > bits[-2]


def test_downbeats_and_tempo_curve_edge_cases():
    beats = np.arange(8, dtype=np.float32) * np.float32(0.5)
    env = np.zeros(64, dtype=np.float32)
    env[np.round(beats[::4] * np.float32(8)).astype(int)] = 1.0
    downs = F.downbeat_times(beats, env, 8.0, meter=4)
    assert downs.size == 2 and downs[0] == pytest.approx(0.0)
    assert F.downbeat_times(np.array([0.1], dtype=np.float32), env, 8.0).size == 1
    assert (
        F.tempo_curve(np.array([0.0], dtype=np.float32), np.zeros(3, dtype=np.float32), 90.0).tolist()
        == [90.0] * 3
    )
    assert F.tempo_curve(beats, np.array([0.75], dtype=np.float32), 90.0)[0] == pytest.approx(120.0)


def test_bar_duration_falls_back_to_tempo():
    audio = F.AudioFeatures(
        sr=SR,
        duration=1.0,
        rate=43.0,
        tempo=120.0,
        times=np.zeros(1, dtype=np.float32),
        beats=np.zeros(1, dtype=np.float32),
        downbeats=np.zeros(1, dtype=np.float32),
        tempo_curve=np.zeros(1, dtype=np.float32),
        onset_strength=np.zeros(1, dtype=np.float32),
        onset_ic=np.zeros(1, dtype=np.float32),
        bands=np.zeros((4, 1), dtype=np.float32),
        sections=(),
    )
    assert audio.bar_duration == pytest.approx(2.0)


def test_phrase_bars_is_the_longest_grid_most_boundaries_share():
    downbeats = np.arange(64, dtype=np.float32)
    on_four = [
        F.Section(float(a), float(b), "A") for a, b in zip([0, 4, 8, 16, 24, 33], [4, 8, 16, 24, 33, 64])
    ]
    assert F.phrase_bars(on_four, downbeats) == 8
    assert F.phrase_bars(on_four[:1], downbeats) == 1
    assert F.phrase_bars([F.Section(0.0, 3.0, "A"), F.Section(3.0, 7.0, "B")], downbeats) == 3


def test_phrases_split_long_sections_and_keep_their_marks():
    downbeats = np.arange(20, dtype=np.float32)
    split = F.phrases([F.Section(0.0, 3.0, "A"), F.Section(3.0, 19.0, "B", destroy=True)], downbeats, 4)
    assert [(s.start, s.end) for s in split] == [
        (0.0, 3.0),
        (3.0, 4.0),
        (4.0, 8.0),
        (8.0, 12.0),
        (12.0, 16.0),
        (16.0, 19.0),
    ]
    assert all(s.destroy and s.label == "B" for s in split[1:])


def test_mono_vectors_preserve_sample_units():
    y = np.asarray([0, 2, 0], dtype=np.int16)
    assert F.band_spectrogram(y, n_fft=4)[0, 0] == pytest.approx(np.log1p(np.float32(3)))
    with pytest.raises(ValueError, match="mono"):
        F.band_spectrogram(y[:, None])
