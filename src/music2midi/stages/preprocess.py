"""Stage 1: Ingest, loudness normalization with silence/short guards, and tuning correction."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm as pyln

from music2midi.config import PreprocessConfig
from music2midi.utils.audio import (
    db_to_linear,
    highpass_filter,
    load_audio_normalized,
)

logger = logging.getLogger(__name__)

SILENCE_PEAK_THRESHOLD_DB = -80.0
MIN_LUFS_DURATION_SEC = 0.4


@dataclass
class PreprocessedAudio:
    """Output bundle of Stage 1 preprocessing preserving exact t=0.0s alignment."""

    stereo: np.ndarray  # original pitch, normalized (N, 2) float32
    mono: np.ndarray  # original pitch, normalized (N,) float32
    sample_rate: int
    original_sr: int
    original_channels: int
    duration_sec: float
    active_start_sec: float
    active_end_sec: float
    is_silent: bool
    tuning_offset_cents: float
    tuning_shifted: bool
    warnings: list[str] = field(default_factory=list)


def detect_active_region(
    mono: np.ndarray,
    sr: int,
    threshold_db: float = -60.0,
    frame_ms: float = 20.0,
) -> tuple[float, float]:
    """Detect [active_start_sec, active_end_sec] metadata without trimming audio."""
    duration = float(mono.shape[0]) / float(sr) if sr > 0 else 0.0
    if mono.size == 0:
        return 0.0, 0.0
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    thresh = db_to_linear(threshold_db)
    n_frames = int(np.ceil(mono.size / frame_len))
    first_idx: int | None = None
    last_idx: int | None = None
    for idx in range(n_frames):
        seg = mono[idx * frame_len : (idx + 1) * frame_len]
        if seg.size == 0:
            continue
        if float(np.sqrt(np.mean(np.square(seg)))) > thresh:
            if first_idx is None:
                first_idx = idx
            last_idx = idx
    if first_idx is None or last_idx is None:
        return 0.0, 0.0
    start_sec = float(first_idx * frame_len) / float(sr)
    end_sec = min(duration, float((last_idx + 1) * frame_len) / float(sr))
    return start_sec, end_sec


def estimate_tuning_cents(mono: np.ndarray, sr: int) -> float:
    """Estimate tuning deviation from A4=440 Hz in cents within [-50, +50]."""
    if mono.size < max(2048, int(sr * 0.2)):
        return 0.0
    try:
        analysis = mono
        max_len = sr * 45
        if analysis.shape[0] > max_len:
            offset = (analysis.shape[0] - max_len) // 2
            analysis = analysis[offset : offset + max_len]
        y_harm = librosa.effects.harmonic(analysis, margin=1.5)
        if float(np.max(np.abs(y_harm))) < 1e-6:
            y_harm = analysis
        bins_offset = float(librosa.estimate_tuning(y=y_harm, sr=sr, bins_per_octave=12))
        cents = float(np.clip(bins_offset * 100.0, -50.0, 50.0))
        if not np.isfinite(cents):
            return 0.0
        return cents
    except Exception as exc:
        logger.warning("Tuning estimation failed (%s); assuming 0.0 cents.", exc)
        return 0.0


def shift_pitch_preserve_length(audio: np.ndarray, sr: int, cents_shift: float) -> np.ndarray:
    """Pitch-shift audio by cents_shift without changing sample count N."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or abs(cents_shift) < 1e-3:
        return arr.copy()
    n_steps = float(cents_shift) / 100.0
    target_len = arr.shape[0]

    def _shift_1d(ch: np.ndarray) -> np.ndarray:
        shifted = librosa.effects.pitch_shift(ch, sr=sr, n_steps=n_steps)
        shifted = np.asarray(shifted, dtype=np.float32)
        if shifted.shape[0] > target_len:
            return shifted[:target_len]
        if shifted.shape[0] < target_len:
            return np.pad(shifted, (0, target_len - shifted.shape[0]), mode="constant")
        return shifted

    if arr.ndim == 1:
        out = _shift_1d(arr)
    else:
        cols = [_shift_1d(arr[:, c]) for c in range(arr.shape[1])]
        out = np.stack(cols, axis=1)

    if out.shape != arr.shape:
        raise RuntimeError(f"Pitch shift altered shape: expected {arr.shape}, got {out.shape}")
    return out.astype(np.float32, copy=False)


def normalize_loudness_safe(
    stereo: np.ndarray,
    sr: int,
    target_lufs: float = -14.0,
    true_peak_limit_db: float = -1.0,
) -> tuple[np.ndarray, bool, list[str]]:
    """Normalize loudness safely with silence (<-80 dBFS) and short (<0.4s) guards."""
    warnings: list[str] = []
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    silence_linear = db_to_linear(SILENCE_PEAK_THRESHOLD_DB)
    if peak < silence_linear:
        warnings.append(
            f"Input audio is effectively silent (peak < {SILENCE_PEAK_THRESHOLD_DB:.1f} dBFS); "
            "skipping loudness normalization and transcription."
        )
        return stereo.astype(np.float32, copy=True), True, warnings

    peak_limit = db_to_linear(true_peak_limit_db)
    duration_sec = float(stereo.shape[0]) / float(sr)

    if duration_sec < MIN_LUFS_DURATION_SEC:
        gain = peak_limit / peak
        norm = stereo * gain
        warnings.append(
            f"Audio duration ({duration_sec:.3f}s) is shorter than {MIN_LUFS_DURATION_SEC:.1f}s; "
            "using peak normalization instead of LUFS."
        )
        return np.clip(norm, -peak_limit, peak_limit).astype(np.float32), False, warnings

    try:
        meter = pyln.Meter(sr)
        loudness = float(meter.integrated_loudness(stereo.astype(np.float64)))
        if not np.isfinite(loudness):
            raise ValueError(f"Non-finite LUFS measurement: {loudness}")
        gain_db = target_lufs - loudness
        gain = db_to_linear(gain_db)
        norm = stereo * gain
        new_peak = float(np.max(np.abs(norm)))
        if new_peak > peak_limit:
            norm = norm * (peak_limit / new_peak)
        if not np.all(np.isfinite(norm)):
            raise ValueError("Non-finite samples produced during LUFS normalization.")
        return norm.astype(np.float32, copy=False), False, warnings
    except Exception as exc:
        logger.debug("LUFS normalization fallback to peak norm: %s", exc)
        gain = peak_limit / peak
        norm = stereo * gain
        warnings.append("LUFS normalization fell back to peak normalization.")
        return np.clip(norm, -peak_limit, peak_limit).astype(np.float32), False, warnings


def preprocess_audio(audio_path: Path, config: PreprocessConfig) -> PreprocessedAudio:
    """Execute Stage 1 preprocessing on input audio while strictly preserving t=0.0s."""
    loaded = load_audio_normalized(audio_path, target_sr=config.target_sr)
    warnings = list(loaded.warnings)

    peak_raw = float(np.max(np.abs(loaded.stereo))) if loaded.stereo.size else 0.0
    if peak_raw < db_to_linear(SILENCE_PEAK_THRESHOLD_DB):
        warnings.append(
            f"Input audio is effectively silent (peak < {SILENCE_PEAK_THRESHOLD_DB:.1f} dBFS); "
            "skipping loudness normalization and transcription."
        )
        return PreprocessedAudio(
            stereo=loaded.stereo.copy(),
            mono=loaded.mono.copy(),
            sample_rate=loaded.sample_rate,
            original_sr=loaded.original_sr,
            original_channels=loaded.original_channels,
            duration_sec=loaded.duration_sec,
            active_start_sec=0.0,
            active_end_sec=0.0,
            is_silent=True,
            tuning_offset_cents=0.0,
            tuning_shifted=False,
            warnings=warnings,
        )

    dc_clean = highpass_filter(loaded.stereo, loaded.sample_rate, cutoff_hz=20.0)
    norm_stereo, is_silent, norm_warnings = normalize_loudness_safe(
        dc_clean,
        loaded.sample_rate,
        target_lufs=config.normalize_lufs,
        true_peak_limit_db=config.true_peak_limit_db,
    )
    warnings.extend(norm_warnings)
    norm_mono = np.mean(norm_stereo, axis=1, dtype=np.float32)

    active_start, active_end = detect_active_region(norm_mono, loaded.sample_rate)
    tuning_cents = 0.0 if is_silent else estimate_tuning_cents(norm_mono, loaded.sample_rate)
    should_shift = (
        not is_silent
        and config.tuning_correction == "auto_shift"
        and abs(tuning_cents) > config.tuning_threshold_cents
    )

    return PreprocessedAudio(
        stereo=norm_stereo,
        mono=norm_mono,
        sample_rate=loaded.sample_rate,
        original_sr=loaded.original_sr,
        original_channels=loaded.original_channels,
        duration_sec=loaded.duration_sec,
        active_start_sec=active_start,
        active_end_sec=active_end,
        is_silent=is_silent,
        tuning_offset_cents=tuning_cents,
        tuning_shifted=should_shift,
        warnings=warnings,
    )
