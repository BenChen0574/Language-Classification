"""Deterministic waveform preparation shared by training and new recordings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import threading

import librosa
import numpy as np
import soundfile as sf


SR = 16000
# libsndfile's MPEG backend has crashed during concurrent sf_open calls on the
# supported macOS runtime. Serialize decoder entry in a process; dataset jobs
# run in separate spawned processes rather than decoder threads.
_DECODE_LOCK = threading.Lock()


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = SR
    trim_top_db: float = 40.0
    trim_margin_seconds: float = 0.15
    minimum_seconds: float = 1.0
    maximum_seconds: float = 10.0
    trim_frame_length: int = 400
    trim_hop_length: int = 160
    resample_type: str = "soxr_hq"
    minimum_peak: float = 1e-5
    minimum_centered_rms: float = 1e-7
    clipping_level: float = 0.999
    clipping_warning_fraction: float = 0.001

    def validate(self) -> None:
        if self.sample_rate != SR:
            raise ValueError("The current model pipeline requires 16000 Hz audio.")
        for name in ("trim_top_db", "minimum_seconds", "maximum_seconds", "minimum_peak",
                     "minimum_centered_rms", "clipping_level"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.maximum_seconds < self.minimum_seconds:
            raise ValueError("maximum_seconds must be at least minimum_seconds.")
        if not math.isfinite(self.trim_margin_seconds) or self.trim_margin_seconds < 0:
            raise ValueError("trim_margin_seconds must be finite and nonnegative.")
        if self.trim_frame_length <= 0 or self.trim_hop_length <= 0:
            raise ValueError("Trim frame/hop lengths must be positive.")
        if not 0 <= self.clipping_warning_fraction <= 1:
            raise ValueError("clipping_warning_fraction must be between zero and one.")

    def to_dict(self) -> dict:
        return asdict(self)


class AudioRejected(ValueError):
    """A source file failed a deterministic waveform-quality requirement."""

    def __init__(self, reason: str, metrics: dict | None = None):
        self.reason = reason
        self.metrics = metrics or {}
        super().__init__(reason)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def process_audio(path: str | Path, config: AudioConfig | None = None) -> tuple[np.ndarray, dict]:
    """Return a validated mono float32 waveform plus QC/trim/crop measurements.

    No amplitude scaling, denoising, stretching, augmentation, or synthetic
    padding is applied. Energy thresholds detect near-zero/constant input,
    not speech semantics. Clipping is a warning rather than an exclusion.
    """
    config = config or AudioConfig()
    config.validate()
    metrics: dict = {}
    try:
        with _DECODE_LOCK:
            decoded, original_sr = sf.read(str(path), dtype="float32", always_2d=True)
    except (RuntimeError, OSError, ValueError) as exc:
        raise AudioRejected("decode_error") from exc
    if original_sr <= 0 or decoded.ndim != 2 or decoded.shape[1] < 1 or not len(decoded):
        raise AudioRejected("empty_audio")
    metrics.update(decoded_sample_rate=int(original_sr), decoded_channels=int(decoded.shape[1]),
                   decoded_samples=int(len(decoded)), decoded_duration=len(decoded) / original_sr)
    if not np.isfinite(decoded).all():
        raise AudioRejected("nonfinite_audio", metrics)
    metrics["decoded_peak"] = float(np.max(np.abs(decoded)))
    metrics["decoded_clipping_fraction"] = float(np.mean(np.abs(decoded) >= config.clipping_level))
    mono = decoded.mean(axis=1, dtype=np.float32)
    try:
        if original_sr != config.sample_rate:
            mono = librosa.resample(mono, orig_sr=original_sr, target_sr=config.sample_rate,
                                    res_type=config.resample_type)
    except (RuntimeError, ValueError, TypeError) as exc:
        raise AudioRejected("resample_error", metrics) from exc
    mono = np.asarray(mono, dtype=np.float32)
    if not np.isfinite(mono).all():
        raise AudioRejected("nonfinite_resampled_audio", metrics)
    if not len(mono):
        raise AudioRejected("empty_audio", metrics)
    metrics.update(sample_rate=config.sample_rate, resampled_samples=int(len(mono)),
                   resampled_duration=len(mono) / config.sample_rate,
                   mono_peak=float(np.max(np.abs(mono))), mono_rms=_rms(mono),
                   dc_offset=float(np.mean(mono, dtype=np.float64)))
    centered_rms = _rms(mono.astype(np.float64) - metrics["dc_offset"])
    metrics["centered_rms"] = centered_rms
    if metrics["mono_peak"] < config.minimum_peak:
        raise AudioRejected("near_silent_audio", metrics)
    if centered_rms < config.minimum_centered_rms:
        raise AudioRejected("constant_or_near_silent_audio", metrics)
    _, interval = librosa.effects.trim(mono, top_db=config.trim_top_db,
                                       frame_length=config.trim_frame_length,
                                       hop_length=config.trim_hop_length)
    margin = round(config.trim_margin_seconds * config.sample_rate)
    trim_start = max(0, int(interval[0]) - margin)
    trim_end = min(len(mono), int(interval[1]) + margin)
    trimmed = mono[trim_start:trim_end]
    metrics.update(trim_start_sample=trim_start, trim_end_sample=trim_end,
                   trim_start_seconds=trim_start / config.sample_rate,
                   trim_end_seconds=trim_end / config.sample_rate,
                   trimmed_duration=len(trimmed) / config.sample_rate)
    if len(trimmed) < math.ceil(config.minimum_seconds * config.sample_rate):
        raise AudioRejected("too_short_after_trim", metrics)
    max_samples = round(config.maximum_seconds * config.sample_rate)
    crop_start = max(0, (len(trimmed) - max_samples) // 2)
    waveform = np.ascontiguousarray(trimmed[crop_start:crop_start + max_samples], dtype=np.float32)
    metrics.update(crop_start_sample=crop_start, crop_start_seconds=crop_start / config.sample_rate,
                   input_start_sample=trim_start + crop_start,
                   input_end_sample=trim_start + crop_start + len(waveform),
                   prepared_samples=int(len(waveform)), model_input_duration=len(waveform) / config.sample_rate,
                   prepared_peak=float(np.max(np.abs(waveform))), prepared_rms=_rms(waveform))
    if (metrics["prepared_peak"] < config.minimum_peak or
            _rms(waveform.astype(np.float64) - float(waveform.mean())) < config.minimum_centered_rms):
        raise AudioRejected("no_usable_sound_in_crop", metrics)
    warnings = []
    if metrics["decoded_clipping_fraction"] > config.clipping_warning_fraction:
        warnings.append("clipping")
    if abs(metrics["dc_offset"]) > 0.05:
        warnings.append("dc_offset")
    metrics["warnings"] = warnings
    return waveform, metrics


def load_audio(path: str | Path) -> np.ndarray:
    """Compatibility entry point using the shared, validated baseline profile."""
    return process_audio(path)[0]


def crop(audio: np.ndarray, max_seconds: float = 10, random: bool = False) -> np.ndarray:
    """Compatibility crop helper; random cropping is an explicit training option."""
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("max_seconds must be finite and positive.")
    max_samples = round(max_seconds * SR)
    if len(audio) <= max_samples:
        return audio
    start = (int(np.random.randint(0, len(audio) - max_samples + 1)) if random else
             (len(audio) - max_samples) // 2)
    return audio[start:start + max_samples]
