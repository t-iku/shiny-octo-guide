"""Unit tests for SpectralDrumTranscriber (simultaneous hits, HH choke, snare/tom, crash/ride)."""

from __future__ import annotations

import numpy as np

from music2midi.stages.transcribe.drums import (
    GM_CLOSED_HH,
    GM_CRASH,
    GM_HIGH_TOM,
    GM_KICK,
    GM_LOW_TOM,
    GM_MID_TOM,
    GM_OPEN_HH,
    GM_SNARE,
    SimpleThreeBandDrumTranscriber,
    SpectralDrumTranscriber,
)


def _add_at(buf: np.ndarray, sig: np.ndarray, start_sec: float, sr: int) -> None:
    i0 = int(round(start_sec * sr))
    i1 = min(buf.size, i0 + sig.size)
    if i1 > i0:
        buf[i0:i1] += sig[: i1 - i0]


def _synth_kick(sr: int, amp: float = 0.9) -> np.ndarray:
    t = np.arange(int(0.22 * sr), dtype=np.float32) / sr
    freq = 50.0 + 75.0 * np.exp(-t * 35.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    return (amp * np.sin(phase) * np.exp(-t * 14.0)).astype(np.float32)


def _synth_snare(sr: int, rng: np.random.Generator, amp: float = 0.7) -> np.ndarray:
    t = np.arange(int(0.18 * sr), dtype=np.float32) / sr
    body = 0.35 * np.sin(2.0 * np.pi * 195.0 * t) * np.exp(-t * 28.0)
    noise = 0.85 * rng.normal(0.0, 1.0, t.size).astype(np.float32) * np.exp(-t * 22.0)
    return (amp * (body + noise)).astype(np.float32)


def _synth_tom(sr: int, f0_hz: float, amp: float = 0.8) -> np.ndarray:
    t = np.arange(int(0.25 * sr), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * f0_hz * t) * np.exp(-t * 12.0)).astype(np.float32)


def _synth_hihat(
    sr: int, rng: np.random.Generator, decay_rate: float, amp: float = 0.5
) -> np.ndarray:
    from scipy import signal

    dur = 0.6 if decay_rate < 12.0 else 0.12
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    noise = rng.normal(0.0, 1.0, t.size).astype(np.float32)
    sos = signal.butter(4, [6500.0, 14500.0], btype="bandpass", fs=sr, output="sos")
    hf = signal.sosfilt(sos, noise).astype(np.float32)
    return (amp * hf * np.exp(-t * decay_rate)).astype(np.float32)


def _synth_crash(sr: int, rng: np.random.Generator, amp: float = 0.65) -> np.ndarray:
    from scipy import signal

    t = np.arange(int(1.2 * sr), dtype=np.float32) / sr
    noise = rng.normal(0.0, 1.0, t.size).astype(np.float32)
    sos = signal.butter(4, [2500.0, 14500.0], btype="bandpass", fs=sr, output="sos")
    bw = signal.sosfilt(sos, noise).astype(np.float32)
    return (amp * bw * np.exp(-t * 2.5)).astype(np.float32)


def test_simultaneous_kick_and_hihat_and_choke() -> None:
    sr = 44100
    rng = np.random.default_rng(42)
    buf = np.zeros(int(3.0 * sr), dtype=np.float32)

    # 0.2s: simultaneous Kick + Closed HH
    _add_at(buf, _synth_kick(sr), 0.20, sr)
    _add_at(buf, _synth_hihat(sr, rng, decay_rate=55.0), 0.20, sr)

    # 0.9s: Open HH choked at 1.15s by Closed HH
    _add_at(buf, _synth_hihat(sr, rng, decay_rate=6.0, amp=0.55), 0.90, sr)
    _add_at(buf, _synth_hihat(sr, rng, decay_rate=55.0, amp=0.55), 1.15, sr)

    # 1.8s: Snare
    _add_at(buf, _synth_snare(sr, rng), 1.80, sr)

    out = SpectralDrumTranscriber().transcribe_chunk(buf, sr, "drums")
    notes = out.notes
    kicks = [n for n in notes if n.pitch == GM_KICK]
    chh = [n for n in notes if n.pitch == GM_CLOSED_HH]
    ohh = [n for n in notes if n.pitch == GM_OPEN_HH]
    snares = [n for n in notes if n.pitch == GM_SNARE]

    assert any(abs(n.onset_sec - 0.20) < 0.04 for n in kicks)
    assert any(abs(n.onset_sec - 0.20) < 0.04 for n in chh)
    assert any(abs(n.onset_sec - 1.80) < 0.04 for n in snares)

    assert len(ohh) >= 1
    choked_ohh = next(n for n in ohh if abs(n.onset_sec - 0.90) < 0.05)
    closed_after = min(n.onset_sec for n in chh if n.onset_sec > 1.05)
    assert choked_ohh.offset_sec <= closed_after + 1e-4

    # Fallback 3-band transcriber works cleanly
    simple_out = SimpleThreeBandDrumTranscriber().transcribe_chunk(buf, sr, "drums")
    assert len(simple_out.notes) >= 3


def test_toms_and_crash_classification() -> None:
    sr = 44100
    rng = np.random.default_rng(7)
    buf = np.zeros(int(3.6 * sr), dtype=np.float32)

    _add_at(buf, _synth_tom(sr, 92.0), 0.20, sr)  # Low Tom (41)
    _add_at(buf, _synth_tom(sr, 140.0), 0.80, sr)  # Mid Tom (45)
    _add_at(buf, _synth_tom(sr, 210.0), 1.40, sr)  # High Tom (48)
    _add_at(buf, _synth_crash(sr, rng), 2.00, sr)  # Crash (49)

    out = SpectralDrumTranscriber().transcribe_chunk(buf, sr, "drums")
    pitches = {n.pitch for n in out.notes}
    assert GM_LOW_TOM in pitches
    assert GM_MID_TOM in pitches
    assert GM_HIGH_TOM in pitches
    assert GM_CRASH in pitches


def test_drum_full_track_processing_preserves_global_dynamics() -> None:
    """Regression test for P0-2: drum transcribers process full tracks without chunk drift."""
    sr = 22050
    buf = np.zeros(int(12.0 * sr), dtype=np.float32)

    # First half (0..6s): loud kicks (amp=0.95)
    for t_sec in (1.0, 2.0, 3.0, 4.0):
        _add_at(buf, _synth_kick(sr, amp=0.95), t_sec, sr)

    # Second half (6..12s): soft kicks (amp=0.28)
    for t_sec in (7.0, 8.0, 9.0, 10.0):
        _add_at(buf, _synth_kick(sr, amp=0.28), t_sec, sr)

    for transcriber in (SpectralDrumTranscriber(), SimpleThreeBandDrumTranscriber()):
        # Pass a short window_sec=5.0 that would split the two halves if chunking were active.
        out = transcriber.transcribe(
            buf,
            sr=sr,
            track_name="drums",
            window_sec=5.0,
            overlap_sec=1.0,
        )
        full_out = transcriber.transcribe_chunk(buf, sr=sr, track_name="drums")
        assert [(n.pitch, n.onset_sec, n.velocity) for n in out.notes] == [
            (n.pitch, n.onset_sec, n.velocity) for n in full_out.notes
        ]

        kicks = [n for n in out.notes if n.pitch == GM_KICK]
        loud_vels = [n.velocity for n in kicks if n.onset_sec < 5.5]
        soft_vels = [n.velocity for n in kicks if n.onset_sec > 6.5]
        assert len(loud_vels) == 4
        assert len(soft_vels) == 4
        # Global p10/p95 mapping keeps soft hits strictly quieter than loud hits.
        assert max(soft_vels) < min(loud_vels) - 10

