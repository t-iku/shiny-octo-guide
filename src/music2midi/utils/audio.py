"""Audio I/O, channel normalization, resampling, and DSP helpers."""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy import signal

from music2midi.exceptions import AudioInputError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac"})
_SOUNDFILE_DIRECT_EXTS: frozenset[str] = frozenset({".wav", ".flac", ".ogg"})


@dataclass
class LoadedAudio:
    """Decoded and normalized internal audio representation."""

    stereo: np.ndarray  # shape (N, 2), float32
    mono: np.ndarray  # shape (N,), float32
    sample_rate: int
    original_sr: int
    original_channels: int
    duration_sec: float
    warnings: list[str]


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def linear_to_db(value: float, floor_db: float = -120.0) -> float:
    if value <= 0.0 or not np.isfinite(value):
        return floor_db
    return float(max(floor_db, 20.0 * np.log10(value)))


def rms_db(audio: np.ndarray, floor_db: float = -120.0) -> float:
    """Compute overall RMS level in dBFS."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return floor_db
    rms = float(np.sqrt(np.mean(np.square(arr))))
    return linear_to_db(rms, floor_db=floor_db)


def frame_voiced_ratio(
    audio: np.ndarray,
    sr: int,
    frame_ms: float = 50.0,
    threshold_db: float = -50.0,
) -> float:
    """Compute fraction of 50 ms frames exceeding threshold_db RMS."""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if mono.size == 0:
        return 0.0
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    n_frames = max(1, int(np.ceil(mono.size / frame_len)))
    thresh = db_to_linear(threshold_db)
    active = 0
    for idx in range(n_frames):
        seg = mono[idx * frame_len : (idx + 1) * frame_len]
        if seg.size == 0:
            continue
        rms = float(np.sqrt(np.mean(np.square(seg))))
        if rms > thresh:
            active += 1
    return float(active / n_frames)


def downmix_to_stereo_bs775(data: np.ndarray) -> np.ndarray:
    """Normalize arbitrary (N, C) audio to (N, 2) float32 using ITU-R BS.775 coefficients."""
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=1)
    channels = arr.shape[1]
    if channels == 1:
        return np.repeat(arr, 2, axis=1)
    if channels == 2:
        return arr
    # Standard surround order: FL, FR, FC, LFE, SL, SR, (RL, RR)
    left = arr[:, 0].copy()
    right = arr[:, 1].copy()
    if channels >= 3:
        center = arr[:, 2] * float(1.0 / np.sqrt(2.0))
        left += center
        right += center
    if channels >= 6:
        surr_gain = float(1.0 / np.sqrt(2.0))
        left += arr[:, 4] * surr_gain
        right += arr[:, 5] * surr_gain
    elif channels == 4:
        surr_gain = float(1.0 / np.sqrt(2.0))
        left += arr[:, 2] * surr_gain
        right += arr[:, 3] * surr_gain
    if channels >= 8:
        rear_gain = float(1.0 / np.sqrt(2.0))
        left += arr[:, 6] * rear_gain
        right += arr[:, 7] * rear_gain
    stacked = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stacked))) if stacked.size else 0.0
    if peak > 1.0:
        stacked /= peak
    return stacked.astype(np.float32, copy=False)


def _probe_audio_ffprobe(audio_path: Path) -> tuple[int, int] | None:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    try:
        return int(lines[0]), int(lines[1])
    except ValueError:
        return None


def _decode_with_ffmpeg(audio_path: Path, target_sr: int) -> tuple[np.ndarray, int, int]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioInputError(
            f"ffmpeg is required to decode '{audio_path.name}' but was not found on PATH."
        )
    probed = _probe_audio_ffprobe(audio_path)
    orig_sr = probed[0] if probed is not None else target_sr
    orig_ch = probed[1] if probed is not None else 2

    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise AudioInputError(f"Failed to decode audio '{audio_path.name}' via ffmpeg: {stderr}")
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    if raw.size == 0 or raw.size % 2 != 0:
        raise AudioInputError(f"Decoded audio '{audio_path.name}' contains no valid PCM frames.")
    stereo = raw.reshape(-1, 2).copy()
    return stereo, orig_sr, orig_ch


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality resampling using soxr VHQ."""
    if orig_sr == target_sr or audio.size == 0:
        return np.asarray(audio, dtype=np.float32)
    resampled = soxr.resample(
        np.asarray(audio, dtype=np.float32),
        in_rate=orig_sr,
        out_rate=target_sr,
        quality="VHQ",
    )
    return np.asarray(resampled, dtype=np.float32)


def load_audio_normalized(audio_path: Path, target_sr: int = 44100) -> LoadedAudio:
    """Decode any supported audio file to 44.1 kHz (or target_sr) float32 stereo & mono."""
    if not audio_path.is_file():
        raise AudioInputError(f"Audio file not found: {audio_path}")
    if audio_path.stat().st_size == 0:
        raise AudioInputError(f"Audio file is empty (0 bytes): {audio_path}")

    ext = audio_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise AudioInputError(f"Unsupported audio format '{ext}'. Supported: {supported}")

    warnings: list[str] = []
    stereo: np.ndarray | None = None
    orig_sr = target_sr
    orig_ch = 2

    if ext in _SOUNDFILE_DIRECT_EXTS:
        try:
            data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
            orig_sr = int(sr)
            orig_ch = int(data.shape[1])
            if data.shape[0] == 0:
                raise AudioInputError(f"Audio file has 0 samples: {audio_path}")
            if orig_ch > 2 and shutil.which("ffmpeg") is not None:
                stereo, orig_sr_p, orig_ch_p = _decode_with_ffmpeg(audio_path, target_sr)
                orig_sr = orig_sr_p or orig_sr
                orig_ch = orig_ch_p or orig_ch
            else:
                stereo = downmix_to_stereo_bs775(data)
                if orig_sr != target_sr:
                    stereo = resample_audio(stereo, orig_sr, target_sr)
        except AudioInputError:
            raise
        except Exception as exc:
            logger.debug("soundfile read failed for %s (%s); trying ffmpeg.", audio_path, exc)
            stereo = None

    if stereo is None:
        stereo, orig_sr, orig_ch = _decode_with_ffmpeg(audio_path, target_sr)

    if stereo.shape[0] == 0:
        raise AudioInputError(f"Decoded audio has 0 samples: {audio_path}")
    if not np.all(np.isfinite(stereo)):
        warnings.append("Input audio contained NaN/Inf samples; sanitized to 0.0.")
        stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0)

    if orig_sr < 16000:
        warnings.append(
            f"Input sample rate is {orig_sr} Hz (< 16000 Hz); high-frequency drum and cymbal "
            "features may be degraded."
        )

    mono = np.mean(stereo, axis=1, dtype=np.float32)
    duration_sec = float(stereo.shape[0]) / float(target_sr)
    return LoadedAudio(
        stereo=stereo.astype(np.float32, copy=False),
        mono=mono,
        sample_rate=target_sr,
        original_sr=orig_sr,
        original_channels=orig_ch,
        duration_sec=duration_sec,
        warnings=warnings,
    )


def highpass_filter(audio: np.ndarray, sr: int, cutoff_hz: float = 20.0) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth high-pass filter for DC offset removal."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.shape[0] <= 32 or cutoff_hz <= 0.0 or cutoff_hz >= sr * 0.49:
        return (arr - np.mean(arr, axis=0, keepdims=True)).astype(np.float32)
    sos = signal.butter(2, cutoff_hz, btype="highpass", fs=sr, output="sos")
    filtered = signal.sosfiltfilt(sos, arr, axis=0)
    return np.asarray(filtered, dtype=np.float32)


def bandpass_filter(
    audio: np.ndarray,
    sr: int,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter."""
    arr = np.asarray(audio, dtype=np.float32)
    nyq = sr * 0.5
    lo = max(1.0, low_hz)
    hi = min(nyq * 0.98, high_hz)
    if arr.shape[0] <= order * 6 or lo >= hi:
        return arr.copy()
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=sr, output="sos")
    filtered = signal.sosfiltfilt(sos, arr, axis=0)
    return np.asarray(filtered, dtype=np.float32)


def lowpass_filter(audio: np.ndarray, sr: int, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter."""
    arr = np.asarray(audio, dtype=np.float32)
    nyq = sr * 0.5
    fc = min(nyq * 0.98, max(1.0, cutoff_hz))
    if arr.shape[0] <= order * 6:
        return arr.copy()
    sos = signal.butter(order, fc, btype="lowpass", fs=sr, output="sos")
    filtered = signal.sosfiltfilt(sos, arr, axis=0)
    return np.asarray(filtered, dtype=np.float32)
