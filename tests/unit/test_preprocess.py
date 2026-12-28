"""Unit tests for Stage 1 audio ingest, guards, timeline preservation, and tuning shift."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from music2midi.config import PreprocessConfig
from music2midi.exceptions import AudioInputError
from music2midi.stages.preprocess import (
    estimate_tuning_cents,
    preprocess_audio,
    shift_pitch_preserve_length,
)
from music2midi.utils.audio import downmix_to_stereo_bs775, load_audio_normalized


def _sine(freq_hz: float, dur_sec: float, sr: int = 44100, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(round(dur_sec * sr)), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_invalid_audio_raises_audio_input_error(tmp_path: Path) -> None:
    with pytest.raises(AudioInputError):
        load_audio_normalized(tmp_path / "missing.wav")

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(AudioInputError):
        load_audio_normalized(empty)

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not audio", encoding="utf-8")
    with pytest.raises(AudioInputError):
        load_audio_normalized(bad_ext)


def test_silence_and_short_audio_guards(tmp_path: Path) -> None:
    sr = 44100
    silent_path = tmp_path / "silent.wav"
    sf.write(str(silent_path), np.zeros((sr, 2), dtype=np.float32), sr)
    prep_silent = preprocess_audio(silent_path, PreprocessConfig())
    assert prep_silent.is_silent is True
    assert np.all(np.isfinite(prep_silent.stereo))
    assert float(np.max(np.abs(prep_silent.stereo))) == 0.0
    assert any("silent" in w.lower() for w in prep_silent.warnings)

    short_path = tmp_path / "short.wav"
    sf.write(str(short_path), _sine(440.0, 0.15, sr=sr, amp=0.2), sr)
    prep_short = preprocess_audio(short_path, PreprocessConfig())
    assert prep_short.is_silent is False
    assert np.all(np.isfinite(prep_short.stereo))
    assert any("0.4" in w or "peak" in w.lower() for w in prep_short.warnings)


def test_leading_silence_not_trimmed_and_multichannel_downmix(tmp_path: Path) -> None:
    sr = 44100
    lead = np.zeros(int(0.5 * sr), dtype=np.float32)
    tone = _sine(440.0, 0.6, sr=sr, amp=0.4)
    wav = np.concatenate([lead, tone])
    mono_path = tmp_path / "lead_mono.wav"
    sf.write(str(mono_path), wav, sr)

    prep = preprocess_audio(mono_path, PreprocessConfig())
    assert prep.stereo.shape == (wav.shape[0], 2)
    assert np.allclose(prep.stereo[:, 0], prep.stereo[:, 1])
    assert 0.45 <= prep.active_start_sec <= 0.55
    assert prep.active_end_sec >= 1.05

    # 5.1ch downmix check
    six_ch = np.stack([wav * 0.5, wav * 0.3, wav * 0.2, wav * 0.05, wav * 0.1, wav * 0.1], axis=1)
    dm = downmix_to_stereo_bs775(six_ch)
    assert dm.shape == (wav.shape[0], 2)
    assert np.all(np.isfinite(dm))

    six_path = tmp_path / "surround.wav"
    sf.write(str(six_path), six_ch, sr)
    loaded_6 = load_audio_normalized(six_path, target_sr=sr)
    assert loaded_6.stereo.shape == (wav.shape[0], 2)
    assert loaded_6.original_channels == 6


def test_low_sample_rate_warning_and_mp3_ffmpeg_decode(tmp_path: Path) -> None:
    low_sr = 8000
    low_path = tmp_path / "low.wav"
    sf.write(str(low_path), _sine(440.0, 0.6, sr=low_sr), low_sr)
    loaded = load_audio_normalized(low_path, target_sr=44100)
    assert loaded.sample_rate == 44100
    assert any("16000" in w for w in loaded.warnings)

    if shutil.which("ffmpeg") is not None:
        mp3_path = tmp_path / "sample.mp3"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(low_path), "-ar", "44100", str(mp3_path)],
            capture_output=True,
            check=True,
        )
        loaded_mp3 = load_audio_normalized(mp3_path, target_sr=44100)
        assert loaded_mp3.stereo.shape[1] == 2
        assert loaded_mp3.duration_sec > 0.4


def test_tuning_estimation_and_length_invariant_pitch_shift() -> None:
    sr = 44100
    # A4 = 445 Hz => +19.56 cents
    mono = _sine(445.0, 2.0, sr=sr, amp=0.5)
    cents = estimate_tuning_cents(mono, sr)
    assert 12.0 <= cents <= 28.0

    stereo = np.stack([mono, mono], axis=1)
    shifted = shift_pitch_preserve_length(stereo, sr, -cents)
    assert shifted.shape == stereo.shape
    assert np.all(np.isfinite(shifted))
    new_cents = estimate_tuning_cents(shifted[:, 0], sr)
    assert abs(new_cents) < abs(cents)
