"""A synthetic moving picture whose motion is known on every frame, made from a seed and nothing stored.

Default shots use tileable band-limited colour noise texture under drift, spin and zoom, a scrambled Sobol
point over :class:`Coverage`. Each frame's motion is scaled to a TI drawn afresh for it, so the picture's
TI is white about one level and every frame is an independent sample for the follow test; frame ``k``
depends on seed, raster and ``k``. Structured shots repeat a chart and its seeded motion,
with labelled stillness, reversal and post-cut decay.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from typing import Iterator

import numpy as np
from scipy import fft, linalg
from scipy.stats import qmc
from tqdm.auto import trange

#: BT.709 luma weights, for the colour each shot's chroma is built around.
KR, KB = np.float32(0.2126), np.float32(0.0722)
_TAU = np.float32(2) * np.float32(np.pi)
#: Sobol dimensions a shot draws: speed, direction, spin, zoom, wavelength, contrast, level, hue, saturation,
#: and how far its TI swings frame to frame.
DIMS = 10
#: Points in one cached block of a seed's Sobol sequence.
BLOCK = 1024


@dataclass(frozen=True)
class Coverage:
    """The ranges shots are drawn over, each ``(low, high)``, scales log-uniform.

    ``speed`` is drift in pixels a frame, ``spin`` radians and ``zoom`` log scale a frame either way:
    together a shot's mix of motion, which each frame scales to its TI. That TI is log-normal about the
    one the median drift gives the median texture (:meth:`ti`), ``swing`` its log deviation.
    ``wavelength`` is the texture's in pixels; the rest are fractions of full scale. ``tint`` weights a
    shot's hue against its chroma noise: at zero every frame spans every hue and the shot's hue is moot.
    """

    speed: tuple[float, float] = (0.25, 48.0)
    spin: float = 0.02
    zoom: float = 0.01
    wavelength: tuple[float, float] = (3.0, 256.0)
    contrast: tuple[float, float] = (0.1, 0.5)
    level: tuple[float, float] = (0.2, 0.8)
    saturation: tuple[float, float] = (0.0, 0.3)
    swing: tuple[float, float] = (0.25, 1.5)
    tint: float = 1.0

    def one_texture(self) -> Coverage:
        """These ranges with the texture's held at their middles: every shot alike but for its motion.

        A survival ratio depends on the picture as well as the setting, so a sweep whose settings each see
        their own texture measures texture as scatter; motion still varies frame to frame.
        """
        middle = float(np.sqrt(np.prod(self.wavelength, dtype=np.float32)))
        return replace(
            self,
            wavelength=(middle, middle),
            contrast=(float(np.mean(self.contrast, dtype=np.float32)),) * 2,
            level=(float(np.mean(self.level, dtype=np.float32)),) * 2,
            saturation=(float(np.mean(self.saturation, dtype=np.float32)),) * 2,
        )

    def monochrome(self) -> Coverage:
        """:meth:`one_texture` with no chroma: the same luma, black and white."""
        return replace(self.one_texture(), saturation=(0.0, 0.0))

    def full_colour(self) -> Coverage:
        """:meth:`one_texture` with untinted chroma noise as wide as the gamut holds at the mean level.

        With no tint every frame spans every hue, so no setting sees a hue another does not; the saturation
        puts three standard deviations of chroma, the luma's own span, on the BT.709 gamut's nearest edge.
        """
        held = self.one_texture()
        return replace(held, saturation=(gamut_saturation(held.level[0]),) * 2, tint=0.0)

    def ti(self) -> float:
        """The TI frames swing about: the median speed's drift over the median wavelength and contrast."""
        speed = np.sqrt(np.prod(self.speed, dtype=np.float32))
        wavelength = np.sqrt(np.prod(self.wavelength, dtype=np.float32))
        return float(_ti_scale(np.mean(self.contrast, dtype=np.float32), gradient_rms(wavelength)) * speed)


@dataclass(frozen=True)
class Shot:
    """One shot's texture, and its motion: a mix of rates scaled each frame to a TI drawn about ``ti``."""

    velocity: tuple[float, float]
    spin: float
    zoom: float
    wavelength: float
    contrast: float
    level: float
    hue: float
    saturation: float
    swing: float
    ti: float
    seed: int
    tint: float = 1.0


def _log_span(lo_hi: tuple[float, float], x: float) -> float:
    lo, hi = np.log(np.asarray(lo_hi, dtype=np.float32))
    return float(np.exp(lo + x * (hi - lo)))


def _span(lo_hi: tuple[float, float], x: float) -> float:
    lo, hi = map(np.float32, lo_hi)
    return float(lo + x * (hi - lo))


def phases(shot_frames: int, structured: int, phase: int) -> dict[str, list[int]]:
    """Half-open spans in one structured period, splitting motion around a reversal."""
    start, end = structured + phase, shot_frames - phase
    if min(structured, phase) < 1 or end - start < 2:
        raise ValueError("structured stimulus requires positive settle, still, forward, reverse and decay")
    middle = (start + end) // 2
    return {
        "settle": [0, structured],
        "still": [structured, start],
        "forward": [start, middle],
        "reverse": [middle, end],
        "decay": [end, shot_frames],
    }


@lru_cache(maxsize=16)
def _chart_path(seed: int, width: int, frames: int, settle: int, phase: int) -> np.ndarray:
    """Shuffle strides up to a coarse bar width and retrace, splitting one step for an odd length."""
    spans = phases(frames, settle, phase)
    start, middle = spans["forward"]
    end = spans["reverse"][1]
    strides = np.rint(
        np.linspace(np.float32(2), np.float32(max(3, width // 32)), middle - start, dtype=np.float32)
    ).astype(int)
    np.random.default_rng(seed).shuffle(strides)
    reverse = strides[::-1]
    if len(reverse) < end - middle:
        reverse = np.r_[1, reverse[0] - 1, reverse[1:]]
    path = np.zeros((frames, 4), dtype=np.float32)
    path[start:end, 0] = np.cumsum(np.r_[-strides, reverse])
    path.flags.writeable = False
    return path


@lru_cache(maxsize=4)
def _chart(seed: int, width: int, height: int, coverage: Coverage, decay: bool) -> np.ndarray:
    """Periodic test chart with silhouettes, a ramp, gratings and a fine checkerboard."""
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[:height, :width]
    u, v = x.astype(np.float32) / np.float32(width), y.astype(np.float32) / np.float32(height)
    disk = ((u - 0.25) * width) ** 2 + ((v - 0.25) * height) ** 2 < (
        np.float32(min(width, height)) / np.float32(5)
    ) ** 2
    coarse = (x // max(1, width // 32)) % 2
    fine = (x // 2 + y // 2) % 2
    signal = np.where(
        v < 0.5, np.where(u < 0.5, disk, 2 * u - 1), np.where(u < 0.5, coarse, fine).astype(np.float32)
    )
    diamond = abs(u - 0.38) + abs(v - 0.30)
    signal = np.where(diamond < 0.18, np.floor(diamond * 64) % 2, signal)
    signal = np.roll(signal, (rng.integers(height), rng.integers(width)), axis=(0, 1))
    level = np.sum(coverage.level, dtype=np.float32) / 2
    luma = level + (signal - 0.5) * np.sum(coverage.contrast, dtype=np.float32) * (-1 if decay else 1)
    hue = _TAU * (np.where(v < 0.5, np.floor(8 * u) / 8, u + v) + rng.random(dtype=np.float32))
    radius = np.minimum(luma, 1 - luma) * np.sum(coverage.saturation, dtype=np.float32) / 2
    red = luma + 2 * (1 - KR) * radius * np.sin(hue)
    blue = luma + 2 * (1 - KB) * radius * np.cos(hue)
    green = (luma - KR * red - KB * blue) / (1 - KR - KB)
    return (np.clip(np.stack([red, green, blue], axis=-1), 0, 1) * 255 + 0.5).astype(np.uint8)


@dataclass(frozen=True)
class Stimulus:
    """Shots of ``shot_frames`` frames at ``width`` by ``height``, drawn from ``seed`` over ``coverage``."""

    seed: int
    width: int
    height: int
    shot_frames: int = 90
    texture: int = 1024
    coverage: Coverage = field(default_factory=Coverage)

    structured: int = 0
    phase: int = 0
    repeat_shot: int | None = None

    def __post_init__(self) -> None:
        if self.repeat_shot is not None and (
            self.repeat_shot < 0 or self.structured or self.phase or self.shot_frames < 1
        ):
            raise ValueError(
                "repeat-shot needs a nonnegative shot index, positive length and no chart phases"
            )
        if self.structured or self.phase:
            phases(self.shot_frames, self.structured, self.phase)

    def key(self) -> dict:
        """Everything a frame depends on, JSON-ready."""
        spec = asdict(self)
        spec["renderer"] = "float32-v1"
        if self.repeat_shot is None:
            del spec["repeat_shot"]
        if self.structured:
            spans = phases(self.shot_frames, self.structured, self.phase)
            return {"stimulus": spec, "family": "structured-v1", "phases": spans}
        del spec["structured"], spec["phase"]
        if self.repeat_shot is not None:
            return {"stimulus": spec, "family": "fixed-v1"}
        return {"stimulus": spec}

    def shot(self, k: int) -> Shot:
        """Shot ``k``'s parameters; any integer ``k``, negative ones for a lead-in."""
        if self.repeat_shot is not None:
            k = self.repeat_shot
        u, cov = _sobol(self.seed, k), self.coverage
        speed, angle = np.float32(_log_span(cov.speed, u[0])), _TAU * u[1]
        return Shot(
            velocity=(speed * np.cos(angle), speed * np.sin(angle)),
            spin=cov.spin * (2 * u[2] - 1),
            zoom=cov.zoom * (2 * u[3] - 1),
            wavelength=_log_span(cov.wavelength, u[4]),
            contrast=_span(cov.contrast, u[5]),
            level=_span(cov.level, u[6]),
            hue=float(u[7]),
            saturation=_span(cov.saturation, u[8]),
            swing=_span(cov.swing, u[9]),
            ti=cov.ti(),
            seed=int(np.random.SeedSequence([self.seed, k % (1 << 32)]).generate_state(1)[0]),
            tint=cov.tint,
        )

    def placed(self, index: int) -> tuple[int, int]:
        """The shot frame ``index`` is in, and how far into it."""
        return index // self.shot_frames, index % self.shot_frames

    def path(self, k: int) -> np.ndarray:
        """Shot ``k``'s motion before each frame: ``(shot_frames, 4)`` of x, y, angle and log zoom."""
        if self.structured:
            return _chart_path(self.seed, self.width, self.shot_frames, self.structured, self.phase)
        return _path(self.shot(k), self.shot_frames, (self.width, self.height), self.texture)

    def transform(self, index: int) -> np.ndarray:
        """The 2x3 affine taking frame ``index``'s pixel ``(x, y, 1)`` to its point on the shot's texture."""
        k, i = self.placed(index)
        x, y, angle, zoom = self.path(k)[i]
        scale = np.exp(-zoom)
        c, s = np.cos(angle) * scale, np.sin(angle) * scale
        cx, cy = np.float32(self.width) / np.float32(2), np.float32(self.height) / np.float32(2)
        return np.array(
            [[c, -s, cx + x - (c * cx - s * cy)], [s, c, cy + y - (s * cx + c * cy)]], dtype=np.float32
        )

    def flow(self, index: int) -> np.ndarray:
        """Each pixel's displacement from frame ``index`` to the next, ``(height, width, 2)``, NaN at a cut.

        The texture point a pixel shows on this frame is where the next frame's inverse transform puts it.
        """
        following = self.placed(index)[1] + 1
        if following == self.shot_frames or (self.structured and following == self.shot_frames - self.phase):
            return np.full((self.height, self.width, 2), np.nan, dtype=np.float32)
        here, there = self.transform(index), self.transform(index + 1)
        # Solve for displacement directly to avoid subtracting large pixel coordinates.
        delta = linalg.solve(there[:, :2], here - there)
        x = np.arange(self.width, dtype=np.float32)
        y = np.arange(self.height, dtype=np.float32)
        return (x[:, None] * delta[:, 0] + delta[:, 2])[None, :, :] + (y[:, None] * delta[:, 1])[:, None, :]

    def frame(self, index: int) -> np.ndarray:
        """Frame ``index`` as ``uint8`` RGB at the raster."""
        import cv2  # pylint: disable=import-outside-toplevel,no-member

        if self.structured:
            k, i = self.placed(index)
            chart = _chart(
                self.seed, self.width, self.height, self.coverage, i >= self.shot_frames - self.phase
            )
            return np.roll(chart, -int(self.path(k)[i, 0]), axis=1)
        shot = self.shot(self.placed(index)[0])
        warped = cv2.warpAffine(  # pylint: disable=no-member
            _texture(self.texture, shot.wavelength, shot.seed),
            self.transform(index),
            (self.width, self.height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,  # pylint: disable=no-member
            borderMode=cv2.BORDER_WRAP,  # pylint: disable=no-member
        )
        return _colour(warped, shot)

    def frames(self, start: int, count: int) -> Iterator[np.ndarray]:
        """Frames ``start`` to ``start + count - 1`` in turn."""
        for index in trange(start, start + count, desc="stimulus", unit="frame", disable=None):
            yield self.frame(index)


def chroma_sigma(saturation: float) -> float:
    """Per-axis chroma standard deviation of an untinted shot at ``saturation`` (:func:`_colour`)."""
    return float(np.float32(saturation) / np.float32(6))


def gamut_saturation(level: float) -> float:
    """The saturation whose untinted chroma's three-sigma circle just meets the BT.709 gamut at ``level``.

    Chroma is ``saturation * noise / 6`` an axis (:func:`_colour`), so three sigmas reach half the
    saturation; R, B and G move along ``2 (1 - KR)``, ``2 (1 - KB)`` and the pair G takes from both.
    """
    kg = 1 - KR - KB
    gains = (2 * (1 - KR), 2 * (1 - KB), np.hypot(2 * KR * (1 - KR) / kg, 2 * KB * (1 - KB) / kg))
    level = np.float32(level)
    return float(2 * min(level, 1 - level) / max(gains))


def _ti_scale(contrast: float, gradient: float) -> float:
    """TI, in luma levels, of a texture-space displacement of one pixel over the whole frame.

    Luma is ``level + contrast * F / 3`` of full scale, so a displacement ``d`` moves it by
    ``255 * contrast / 3 * (grad F . d)``, whose spread over an isotropic ``F`` is ``gradient / sqrt(2)``.
    """
    return np.float32(85) * np.float32(contrast) * np.float32(gradient) / np.sqrt(np.float32(2))


@lru_cache(maxsize=256)
def gradient_rms(wavelength: float, size: int = 1024) -> float:
    """RMS gradient, per pixel, of the unit-variance noise band :func:`_texture` makes at ``wavelength``."""
    f, band = _band(size, wavelength)
    power = band * band
    return float(_TAU * np.sqrt((f**2 * power).sum() / power.sum()))


@lru_cache(maxsize=64)
def _path(shot: Shot, frames: int, raster: tuple[int, int], texture: int) -> np.ndarray:
    """Accumulated drift, spin and zoom before each frame, each frame's step the shot's mix of rates
    scaled to a TI of ``shot.ti * exp(swing * z - swing**2 / 2)``, ``z`` standard normal a frame.

    A step moves texture points by the drift, plus the spin and zoom times their distance from the
    centre in texture pixels, so its RMS over the raster is ``sqrt(|v|^2 + (w^2 + z^2) s^2 r^2)``, ``s`` the
    scale then and ``r^2`` the raster's mean square radius (:func:`_ti_scale` turns it to TI).
    """
    rng = np.random.default_rng(shot.seed)
    swing = np.float32(shot.swing)
    target = np.float32(shot.ti) * np.exp(
        swing * rng.standard_normal(frames, dtype=np.float32) - np.float32(0.5) * swing * swing
    )
    per_pixel = _ti_scale(shot.contrast, gradient_rms(shot.wavelength, texture))
    radius2 = np.float32(raster[0] ** 2 + raster[1] ** 2) / np.float32(12)
    rates = np.asarray([*shot.velocity, shot.spin, shot.zoom], dtype=np.float32)
    drift2, turn2 = rates[:2] @ rates[:2], rates[2:] @ rates[2:]
    out = np.zeros((frames, 4), dtype=np.float32)
    for t in range(frames - 1):
        scale2 = np.exp(np.float32(-2) * out[t, 3])
        rms = np.sqrt(drift2 + turn2 * scale2 * radius2) * per_pixel
        k = target[t] / rms if rms > 0 else 0.0
        out[t + 1] = out[t] + k * rates
    return out


def _sobol(seed: int, k: int) -> np.ndarray:
    """Point ``k`` of the seed's scrambled Sobol sequence, cached a block at a time."""
    return _sobol_block(seed, k // BLOCK)[k % BLOCK]


@lru_cache(maxsize=8)
def _sobol_block(seed: int, block: int) -> np.ndarray:
    """One block of the seed's scrambled Sobol points, each block its own scramble."""
    rng = np.random.default_rng([seed, block % (1 << 32)])
    engine = qmc.Sobol(DIMS, scramble=True, seed=rng, bits=24)
    return engine.integers(0, u_bounds=1 << 24, n=BLOCK).astype(np.float32) / np.float32(1 << 24)


def _band(size, wavelength):
    bins = np.arange(size, dtype=np.float32)
    freq = np.minimum(bins, np.float32(size) - bins) / np.float32(size)
    radius = np.hypot(freq[:, None], freq)
    with np.errstate(divide="ignore"):
        band = np.exp(np.float32(-0.5) * np.square(np.log2(radius * np.float32(wavelength))))
    return radius, band


@lru_cache(maxsize=4)
def _texture(size: int, wavelength: float, seed: int) -> np.ndarray:
    """Three tileable unit-variance noise fields, ``(size, size, 3)``, an octave-wide band at ``wavelength``.

    Random phases under a log-normal annulus in frequency: each holds one scale and wraps at its edges.
    """
    rng = np.random.default_rng(seed)
    _, band = _band(size, wavelength)
    angles = rng.random((3, size, size), dtype=np.float32)
    fields = np.real(fft.ifft2(band * np.exp(np.complex64(1j) * _TAU * angles)))
    fields /= fields.std(axis=(1, 2), keepdims=True)
    return np.ascontiguousarray(np.moveaxis(fields, 0, -1))


def _colour(fields: np.ndarray, shot: Shot) -> np.ndarray:
    """Noise fields as RGB: luma around the shot's level, chroma around its hue, clipped to full scale."""
    y = shot.level + shot.contrast * fields[..., 0] / 3
    hue = _TAU * np.float32(shot.hue)
    cb = shot.saturation * (shot.tint * np.cos(hue) + fields[..., 1] / 3) / 2
    cr = shot.saturation * (shot.tint * np.sin(hue) + fields[..., 2] / 3) / 2
    r = y + 2 * (1 - KR) * cr
    b = y + 2 * (1 - KB) * cb
    g = (y - KR * r - KB * b) / (1 - KR - KB)
    return (np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
