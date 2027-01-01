"""Rhythmic and structural analysis of mono sample arrays."""

from dataclasses import dataclass, replace
from typing import Any, Callable, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft

from .segmentation import Section, segment
from .surprisal import information_content as surprisal

_EPS = np.float32(1e-12)
_MINUTE = np.float32(60)


@dataclass(frozen=True, eq=False)
class AudioFeatures:
    """Musical structure of the track at the two control timescales."""

    sr: int
    duration: float
    rate: float
    tempo: float
    times: np.ndarray
    beats: np.ndarray
    downbeats: np.ndarray
    tempo_curve: np.ndarray
    onset_strength: np.ndarray
    onset_ic: np.ndarray
    bands: np.ndarray
    sections: tuple[Section, ...]

    @property
    def bar_duration(self) -> float:
        """Median downbeat spacing, falling back to four beats at the estimated tempo."""
        return (
            float(np.median(np.diff(self.downbeats)))
            if self.downbeats.size > 1
            else float(np.float32(240) / np.float32(self.tempo))
        )

    @property
    def phrase_bars(self) -> int:
        """Bars per phrase: the longest grid of whole bars most section boundaries fall on."""
        return phrase_bars(self.sections, self.downbeats)


def _mono(y):
    samples = np.asarray(y, dtype=np.float32)
    if samples.ndim != 1 or not samples.size:
        raise ValueError("expected a nonempty mono array")
    return samples


def band_spectrogram(y: np.ndarray, *, n_fft: int = 2048, hop: int = 512, n_bands: int = 64) -> np.ndarray:
    """Log-compressed spectral magnitudes in up to n_bands geometric bands by frame."""
    if n_fft < 4 or hop < 1 or n_bands < 1:
        raise ValueError("expected n_fft >= 4, positive hop and band count")
    y = _mono(y)
    if y.size < n_fft:
        y = np.pad(y, (0, n_fft - y.size))
    frames = sliding_window_view(y, n_fft)[::hop]
    phase = np.arange(n_fft, dtype=np.float32) * (np.float32(2) * np.float32(np.pi) / np.float32(n_fft - 1))
    window = np.float32(0.5) * (np.float32(1) - np.cos(phase))
    freq = np.arange(n_bands, dtype=np.float32) / np.float32(n_bands)
    bins = np.float32(n_fft // 2)
    edges = np.unique(np.rint(np.exp(freq * np.log(bins))).astype(np.intp))
    edges = edges[edges < n_fft // 2]
    pooled = np.empty((frames.shape[0], edges.size), dtype=np.float32)
    for start in range(0, len(frames), 1024):
        block = frames[start : start + 1024]
        mag = np.abs(fft.rfft(block * window))
        pooled[start : start + len(block)] = np.add.reduceat(mag, edges, axis=1)
    return np.log1p(pooled, out=pooled).T


def _onsets(y, sr, n_fft, hop, backend, spectrum=None):
    if sr <= 0:
        raise ValueError("expected positive sample rate")
    if backend is None:
        if spectrum is None:
            spectrum = band_spectrogram(y, n_fft=n_fft, hop=hop)
        flux = np.maximum(np.diff(spectrum, axis=1), np.float32(0))
        env = np.pad(flux.sum(axis=0), (1, 0))
    else:
        env = _mono(backend(y=y, sr=sr, n_fft=n_fft, hop_length=hop))
    return env / (env.max() + _EPS)


def onset_strength(
    y: np.ndarray, sr: int, *, n_fft: int = 2048, hop: int = 512, backend: Callable | None = None
) -> np.ndarray:
    """Unit-peak rectified spectral flux or normalized output of a librosa-style backend."""
    return _onsets(_mono(y), sr, n_fft, hop, backend)


def tempo_period(
    env: np.ndarray,
    rate: float,
    *,
    bpm_range: tuple[float, float] = (50.0, 200.0),
    prior_bpm: float = 120.0,
    prior_octaves: float = 1.0,
) -> float:
    """Autocorrelation tempo estimate in frames per beat, under a log-normal tempo prior."""
    env = _mono(env)
    if min(rate, prior_bpm, prior_octaves) <= 0:
        raise ValueError("expected positive rate, prior and width")
    minute = _MINUTE * np.float32(rate)
    prior_bpm = np.float32(prior_bpm)
    lags = np.arange(1, env.size, dtype=np.float32)
    bpm = minute / lags
    ok = (bpm >= np.float32(bpm_range[0])) & (bpm <= np.float32(bpm_range[1]))
    if not ok.any() or np.ptp(env) == 0:
        return max(1.0, float(minute / prior_bpm))
    n = fft.next_fast_len(2 * env.size - 1, real=True)
    spectrum = fft.rfft(env - env.mean(), n)
    ac = fft.irfft(np.square(np.abs(spectrum)), n)[1 : env.size]
    distance = np.log2(bpm[ok] / prior_bpm) / np.float32(prior_octaves)
    prior = np.exp(np.float32(-0.5) * distance * distance)
    return float(lags[ok][np.argmax(ac[ok] * prior)])


def beat_track(env: np.ndarray, rate: float, *, period: float | None = None, tightness: float = 100.0):
    """Ellis dynamic-programming beat tracker over the onset envelope; returns beat times and tempo."""
    env = _mono(env)
    rate = np.float32(rate)
    if rate <= 0:
        raise ValueError("expected positive rate")
    period = tempo_period(env, rate) if period is None else period
    p = max(2, int(round(period)))
    local = (env - env.mean()) / (env.std() + _EPS)
    stride = p // 2
    width = min(local.size, 2 * p)
    cum = np.full(width + local.size, -np.inf, dtype=np.float32)
    scores = cum[width:]
    scores[:stride] = local[:stride]
    back = np.full(local.size, -1, dtype=np.intp)
    if stride < local.size:
        lags = np.arange(width, stride - 1, -1, dtype=np.float32)
        cost = np.float32(tightness) * np.square(np.log(lags / np.float32(p)))
        windows = sliding_window_view(cum, lags.size)
        # No predecessor lies inside the same half-period block.
        for start in range(stride, local.size, stride):
            end = min(start + stride, local.size)
            candidates = windows[start:end] - cost
            best = candidates.argmax(axis=1)
            scores[start:end] = local[start:end] + candidates.max(axis=1)
            back[start:end] = np.arange(start, end) - width + best
    beats = []
    i = int(scores.argmax())
    while i >= 0:
        beats.append(i)
        i = int(back[i])
    times = np.asarray(beats[::-1], dtype=np.float32) / rate
    tempo = _MINUTE / np.median(np.diff(times)) if times.size > 1 else _MINUTE * rate / np.float32(p)
    return times, float(tempo)


def downbeat_times(beats: np.ndarray, env: np.ndarray, rate: float, *, meter: int = 4) -> np.ndarray:
    """Beats on the metrical phase whose mean onset strength is greatest."""
    if meter < 1:
        raise ValueError("expected positive meter")
    beats = np.asarray(beats, dtype=np.float32)
    env = _mono(env)
    rate = np.float32(rate)
    if beats.size < meter:
        return beats[:1]
    idx = np.clip(np.round(beats * rate).astype(int), 0, env.size - 1)
    strength = env[idx]
    phase = int(np.argmax([strength[p::meter].mean() for p in range(meter)]))
    return beats[phase::meter]


def tempo_curve(beats: np.ndarray, times: np.ndarray, tempo: float) -> np.ndarray:
    """Instantaneous tempo interpolated from inter-beat intervals onto a time grid."""
    beats = np.asarray(beats, dtype=np.float32)
    times = np.asarray(times, dtype=np.float32)
    if beats.size < 2:
        return np.full(times.size, tempo, dtype=np.float32)
    d = np.diff(beats)
    if np.any(d <= 0):
        raise ValueError("beat times must increase")
    bpm = _MINUTE / d
    if bpm.size == 1:
        return np.full(times.size, bpm[0], dtype=np.float32)
    mid = beats[:-1] + d * np.float32(0.5)
    right = np.clip(np.searchsorted(mid, times), 1, mid.size - 1)
    left = right - 1
    fraction = (times - mid[left]) / (mid[right] - mid[left])
    return bpm[left] + np.clip(fraction, np.float32(0), np.float32(1)) * (bpm[right] - bpm[left])


def information_content(
    series: np.ndarray, *, rng: np.random.Generator, order: int = 3, n_bins: int = 16
) -> np.ndarray:
    """Causal information content of unit-peak onset strengths."""
    return surprisal(
        series,
        rng=rng,
        order=order,
        n_bins=n_bins,
        edges=np.arange(1, n_bins, dtype=np.float32) / np.float32(n_bins),
    )


def analyze_audio(
    y: np.ndarray,
    sr: int,
    *,
    rng: np.random.Generator,
    hop: int = 512,
    n_fft: int = 2048,
    meter: int = 4,
    order: int = 3,
    bands: np.ndarray | None = None,
    backend: Callable | None = None,
    **segment_kw: Any,
) -> AudioFeatures:
    """Analyze rhythm, sections and beat surprisal with optional sample-aligned envelopes."""
    y = _mono(y)
    bands = np.empty((0, y.size), dtype=np.float32) if bands is None else np.asarray(bands, dtype=np.float32)
    if bands.ndim != 2 or bands.shape[1] != y.size:
        raise ValueError("expected envelopes shaped (bands, samples)")
    spectrum = band_spectrogram(y, n_fft=n_fft, hop=hop)
    env = _onsets(y, sr, n_fft, hop, backend, spectrum)
    rate = np.float32(sr) / np.float32(hop)
    times = np.arange(env.size, dtype=np.float32) / rate
    beats, tempo = beat_track(env, rate)
    downs = downbeat_times(beats, env, rate, meter=meter)
    beat_idx = np.clip(np.round(beats * rate).astype(int), 0, env.size - 1)
    return AudioFeatures(
        sr=sr,
        duration=float(np.float32(y.size) / np.float32(sr)),
        rate=float(rate),
        tempo=tempo,
        times=times,
        beats=beats,
        downbeats=downs,
        tempo_curve=tempo_curve(beats, times, tempo),
        onset_strength=env,
        onset_ic=information_content(env[beat_idx], rng=rng, order=order),
        bands=bands,
        sections=segment(spectrum, rate, **segment_kw),
    )


def phrase_bars(sections: Sequence[Section], downbeats: np.ndarray) -> int:
    """Bars per phrase: the longest grid of whole bars that most section boundaries fall on.

    Each inner boundary is placed at its nearest downbeat; a phrase of ``p`` bars is a grid on
    which more than half of them lie, counted from the first downbeat. One bar always qualifies.
    """
    inner = np.array([s.start for s in sections[1:]], dtype=np.float32)
    if inner.size == 0 or np.size(downbeats) < 2:
        return 1
    marks = np.asarray(downbeats, dtype=np.float32)
    right = np.clip(np.searchsorted(marks, inner), 1, marks.size - 1)
    nearest = np.where(inner - marks[right - 1] <= marks[right] - inner, right - 1, right)
    counts = np.bincount(nearest)
    return next(p for p in range(marks.size - 1, 0, -1) if 2 * counts[::p].sum() > inner.size)


def phrases(sections: Sequence[Section], downbeats: np.ndarray, bars: int) -> tuple[Section, ...]:
    """Every section split at the phrase grid, keeping its label and destroy mark."""
    marks = np.asarray(downbeats, dtype=np.float32)[:: max(1, int(bars))]
    out = []
    for section in sections:
        cuts = marks[marks.searchsorted(section.start, side="right") : marks.searchsorted(section.end)]
        edges = [section.start, *cuts, section.end]
        out += [replace(section, start=float(a), end=float(b)) for a, b in zip(edges[:-1], edges[1:])]
    return tuple(out)
