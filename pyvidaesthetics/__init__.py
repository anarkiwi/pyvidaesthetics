"""Perceptual video and audio metrics for NumPy arrays."""

from pyvidaesthetics.segmentation import Section, feature_novelty, novelty, segment, self_similarity
from pyvidaesthetics.channels import ChannelEnergy, gabor_energy, gabor_bank
from pyvidaesthetics.departure import DELTA_E_SPAN, Effect, delta_e, effect, ssim
from pyvidaesthetics.flicker import (
    TemporalSplit,
    flicker_ratio,
    temporal_split,
    usable_rate_hz,
)
from pyvidaesthetics.dynamics import (
    DynamicsResult,
    StabilityClass,
    analyze_dynamics,
    winding_number,
)
from pyvidaesthetics.levels import LevelStats, chroma_rms, level_stats, passthrough_distance
from pyvidaesthetics.motion import MotionStats, motion_stats
from pyvidaesthetics.safety import (
    FlashRisk,
    FlashSeries,
    dead_output,
    flash_risk,
    flash_series,
    mitigate_flashes,
    relative_luminance,
    series_risk,
    transitions,
)
from pyvidaesthetics.score import (
    ClipDescriptor,
    ScoreWeights,
    describe_clip,
    score_clip,
)
from pyvidaesthetics.spectrum import SpectralStats, spectral_stats
from pyvidaesthetics.structure import PointwiseFit, pointwise_fit, pointwise_r2
from pyvidaesthetics.survival import (
    LEADS,
    Survival,
    critical_z,
    effective_samples,
    follow_z,
    QUANTUM,
    information,
    live_floor,
    quantisation_si,
    quantisation_ti,
    spatial_information,
    survival_stats,
    temporal_information,
)
from pyvidaesthetics.surprisal import (
    SurprisalModel,
    entropy_rate,
    information_content,
)
from pyvidaesthetics.sync import SyncResult, av_correlation

__version__ = "0.4.0"

__all__ = [
    "Section",
    "feature_novelty",
    "novelty",
    "segment",
    "self_similarity",
    "DELTA_E_SPAN",
    "Effect",
    "delta_e",
    "effect",
    "ssim",
    "transitions",
    "ChannelEnergy",
    "ClipDescriptor",
    "DynamicsResult",
    "QUANTUM",
    "FlashRisk",
    "FlashSeries",
    "LevelStats",
    "MotionStats",
    "PointwiseFit",
    "ScoreWeights",
    "SpectralStats",
    "StabilityClass",
    "SurprisalModel",
    "Survival",
    "TemporalSplit",
    "SyncResult",
    "analyze_dynamics",
    "av_correlation",
    "critical_z",
    "LEADS",
    "dead_output",
    "describe_clip",
    "effective_samples",
    "entropy_rate",
    "flicker_ratio",
    "flash_risk",
    "flash_series",
    "series_risk",
    "follow_z",
    "gabor_bank",
    "gabor_energy",
    "information",
    "live_floor",
    "information_content",
    "chroma_rms",
    "level_stats",
    "mitigate_flashes",
    "motion_stats",
    "passthrough_distance",
    "pointwise_fit",
    "pointwise_r2",
    "quantisation_si",
    "quantisation_ti",
    "relative_luminance",
    "score_clip",
    "spatial_information",
    "spectral_stats",
    "survival_stats",
    "temporal_information",
    "temporal_split",
    "usable_rate_hz",
    "winding_number",
    "__version__",
]
