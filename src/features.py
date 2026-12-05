"""MFCC representations shared by feature extraction and future prediction.

Waveforms supplied here must already have passed the shared audio preparation.
These functions do not trim, crop, resample, or normalize each clip.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import librosa
import numpy as np


@dataclass(frozen=True)
class MFCCConfig:
    sample_rate: int = 16000
    n_mfcc: int = 40
    n_fft: int = 400
    hop_length: int = 160
    delta_width: int = 9
    delta_mode: str = "nearest"

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT_MFCC_CONFIG = MFCCConfig()


def _waveform(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio)
    if audio.ndim != 1 or len(audio) < 400:
        raise ValueError("MFCC input must be a mono waveform with at least 400 samples.")
    if audio.dtype != np.float32 or not np.isfinite(audio).all():
        raise ValueError("MFCC input must contain finite float32 waveform samples.")
    return audio


def mfcc_frames(audio: np.ndarray, config: MFCCConfig = DEFAULT_MFCC_CONFIG) -> np.ndarray:
    """Return the unnormalized ``(time, 40)`` coefficient sequence as float32."""
    audio = _waveform(audio)
    frames = librosa.feature.mfcc(
        y=audio, sr=config.sample_rate, n_mfcc=config.n_mfcc,
        n_fft=config.n_fft, hop_length=config.hop_length,
    ).T.astype(np.float32, copy=False)
    if frames.ndim != 2 or frames.shape[1] != config.n_mfcc or not np.isfinite(frames).all():
        raise ValueError("MFCC extraction produced invalid frame features.")
    return frames


def extract_mfcc_features(audio: np.ndarray, config: MFCCConfig = DEFAULT_MFCC_CONFIG):
    """Return ``(pooled float32[160], raw frame float16[T,40])``.

    Pool the 40 coefficients and their first-order deltas before any sequence
    normalization. Applying BiLSTM's clip normalization here would remove the
    MFCC mean/std information intended for the KNN branch.
    """
    frames = mfcc_frames(audio, config)
    coefficients = frames.T
    deltas = librosa.feature.delta(coefficients, width=config.delta_width, mode=config.delta_mode)
    both = np.concatenate((coefficients, deltas), axis=0)
    pooled = np.concatenate((both.mean(axis=1), both.std(axis=1))).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        stored_frames = frames.astype(np.float16)
    if pooled.shape != (config.n_mfcc * 4,) or not np.isfinite(pooled).all():
        raise ValueError("MFCC extraction produced invalid pooled features.")
    if not np.isfinite(stored_frames).all():
        raise ValueError("Frame features overflowed float16 storage.")
    return pooled, stored_frames


def mfcc_pooled(audio: np.ndarray, config: MFCCConfig = DEFAULT_MFCC_CONFIG) -> np.ndarray:
    """Return the pooled MFCC/delta means and standard deviations as float32."""
    return extract_mfcc_features(audio, config)[0]
