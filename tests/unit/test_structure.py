"""Unit tests for Stage 2 structure analysis, Auftakt Tick mapping, meter, and key."""

from __future__ import annotations

import numpy as np

from music2midi.config import StructureConfig
from music2midi.stages.structure import (
    analyze_structure,
    estimate_key_from_chroma,
    estimate_time_signature,
    recompute_beat_grid_tempo,
)
from music2midi.utils.midi import (
    TempoTickMapper,
    build_tempo_and_timesig_map,
    to_mido_key_signature,
)


def _make_click_track(
    bpm: float, num_beats: int, sr: int = 22050, offset_sec: float = 0.0
) -> np.ndarray:
    dur = offset_sec + num_beats * (60.0 / bpm) + 0.5
    y = np.zeros(int(dur * sr), dtype=np.float32)
    click_len = int(0.015 * sr)
    t = np.arange(click_len, dtype=np.float32) / float(sr)
    click = np.sin(2.0 * np.pi * 1000.0 * t) * np.exp(-t * 150.0)
    for b in range(num_beats):
        pos = int(round((offset_sec + b * (60.0 / bpm)) * sr))
        amp = 0.9 if b % 4 == 0 else 0.5
        if pos + click_len < y.size:
            y[pos : pos + click_len] += (amp * click).astype(np.float32)
    return y


def _synth_chord_progression(
    chords_midi: list[list[int]], dur_each: float = 1.0, sr: int = 22050
) -> np.ndarray:
    parts: list[np.ndarray] = []
    for notes in chords_midi:
        t = np.arange(int(dur_each * sr), dtype=np.float32) / float(sr)
        sig = np.zeros_like(t)
        for p in notes:
            hz = 440.0 * (2.0 ** ((p - 69) / 12.0))
            sig += np.sin(2.0 * np.pi * hz * t)
        sig /= max(1, len(notes))
        parts.append(sig.astype(np.float32))
    return np.concatenate(parts)


def test_auftakt_non_negative_monotonic_tick_mapping() -> None:
    # First downbeat at 0.5s (1 pickup beat at 120 BPM in 4/4 -> d1 lands on exact beat boundary).
    beats = [0.5 + 0.5 * i for i in range(12)]
    downbeats = [0.5, 2.5, 4.5]
    tempo_map, ts_events = build_tempo_and_timesig_map(
        beats_sec=beats,
        downbeats_sec=downbeats,
        numerator=4,
        denominator=4,
        tempo_mode="piecewise",
        ppq=480,
    )
    mapper = TempoTickMapper(tempo_map, ppq=480)
    assert mapper.sec_to_tick(0.0) == 0
    assert ts_events[0].tick == 0
    assert ts_events[0].numerator == 1  # 1-beat pickup measure
    assert ts_events[1].numerator == 4
    assert ts_events[1].tick == 480
    assert abs(mapper.sec_to_tick(0.5) - 480) <= 1

    prev_tk = -1
    for t in np.linspace(0.0, 8.0, 100):
        tk = mapper.sec_to_tick(float(t))
        assert tk >= 0
        assert tk >= prev_tk
        prev_tk = tk


def test_variable_tempo_modes_and_beatless_fallback() -> None:
    # First 4 beats at 100 BPM (0.6s), next 8 beats at 130 BPM (~0.4615s)
    beats = [0.0, 0.6, 1.2, 1.8, 2.4]
    for _ in range(8):
        beats.append(beats[-1] + 60.0 / 130.0)
    downbeats = [0.0, 2.4, beats[8]]

    t_const, _ = build_tempo_and_timesig_map(beats, downbeats, 4, 4, "constant", ppq=480)
    t_piece, _ = build_tempo_and_timesig_map(beats, downbeats, 4, 4, "piecewise", ppq=480)
    t_expr, _ = build_tempo_and_timesig_map(beats, downbeats, 4, 4, "expressive", ppq=480)
    assert len(t_const) == 1
    assert len(t_piece) >= 2
    assert len(t_expr) >= len(t_piece)

    # Beatless ambient / short signal fallback
    sr = 22050
    ambient = np.full(sr * 2, 0.01, dtype=np.float32) * np.sin(
        2.0 * np.pi * 220.0 * np.arange(sr * 2) / sr
    )
    grid, warnings = analyze_structure(
        ambient.astype(np.float32),
        sr=sr,
        duration_sec=2.0,
        tuning_offset_cents=0.0,
        tuning_shifted=False,
        config=StructureConfig(beat_model="librosa"),
    )
    assert grid.beat_fallback_used is True
    assert grid.tempo_map[0].bpm == 120.0
    assert any("120.0 BPM" in w for w in warnings)


def test_click_track_beat_tracking_and_key_estimation() -> None:
    sr = 22050
    clicks = _make_click_track(120.0, num_beats=16, sr=sr)
    grid, _ = analyze_structure(
        clicks,
        sr=sr,
        duration_sec=float(clicks.size) / sr,
        tuning_offset_cents=0.0,
        tuning_shifted=False,
        config=StructureConfig(beat_model="librosa", tempo_mode="piecewise"),
    )
    assert grid.beat_fallback_used is False
    assert len(grid.beats_sec) >= 8
    median_bpm = float(np.median([s.bpm for s in grid.tempo_map]))
    assert abs(median_bpm - 120.0) <= 6.0

    # Recompute tempo mode (preserves 1 lead-in segment when first downbeat > 0.02s)
    grid_const = recompute_beat_grid_tempo(grid, "constant")
    expected_len = 2 if (grid.downbeats_sec and grid.downbeats_sec[0] > 0.02) else 1
    assert len(grid_const.tempo_map) == expected_len

    # C major progression: C - F - G - C
    c_maj = _synth_chord_progression(
        [[60, 64, 67], [65, 69, 72], [67, 71, 74], [60, 64, 67]], sr=sr
    )
    grid_c, _ = analyze_structure(
        c_maj,
        sr=sr,
        duration_sec=float(c_maj.size) / sr,
        tuning_offset_cents=0.0,
        tuning_shifted=False,
        config=StructureConfig(beat_model="librosa"),
    )
    assert grid_c.estimated_key == "C major"
    assert to_mido_key_signature("C major") == "C"
    assert to_mido_key_signature("A minor") == "Am"

    # A minor chroma profile
    chroma_am = np.zeros((12, 10), dtype=np.float64)
    for pc, wt in ((9, 1.0), (0, 0.8), (4, 0.9), (2, 0.5), (5, 0.4), (7, 0.5)):
        chroma_am[pc, :] = wt
    assert estimate_key_from_chroma(chroma_am) == "A minor"


def test_time_signature_triplet_ratio_6_8() -> None:
    sr = 22050
    # 2 beats/bar with strong triplet (1/3 & 2/3) subdivisions -> 6/8
    bpm = 100.0
    beat_dur = 60.0 / bpm
    y = np.zeros(int(10.0 * sr), dtype=np.float32)
    pulse = (
        np.sin(2.0 * np.pi * 800.0 * np.arange(300) / sr) * np.exp(-np.arange(300) / 80.0)
    ).astype(np.float32)
    beats: list[float] = []
    downbeats: list[float] = []
    for b in range(12):
        t0 = b * beat_dur
        beats.append(t0)
        if b % 2 == 0:
            downbeats.append(t0)
        for sub in (0.0, 1.0 / 3.0, 2.0 / 3.0):
            idx = int(round((t0 + sub * beat_dur) * sr))
            if idx + 300 < y.size:
                y[idx : idx + 300] += pulse * (1.0 if sub == 0.0 else 0.7)
    num, den = estimate_time_signature(y, sr, beats, downbeats)
    assert (num, den) == (6, 8)


def test_piecewise_tempo_map_has_bounded_beat_drift() -> None:
    """Regression test for P0-1: piecewise mode must keep all 400 beats within < 1/16 beat."""
    ppq = 480
    rng = np.random.default_rng(42)

    # Case 1: Constant 120 BPM with +/- 8ms human timing jitter over 400 beats
    jitter_ibis = 0.5 + rng.normal(0.0, 0.008, size=399)
    beats_jitter = np.concatenate([[0.0], np.cumsum(jitter_ibis)]).tolist()
    downbeats_jitter = beats_jitter[::4]

    # Case 2: Gradual drift 120.0 -> 121.2 BPM (below 1.5 BPM threshold) over 400 beats
    ramp_bpms = np.linspace(120.0, 121.2, 399)
    beats_ramp = np.concatenate([[0.0], np.cumsum(60.0 / ramp_bpms)]).tolist()
    downbeats_ramp = beats_ramp[::4]

    for beats, downbeats in ((beats_jitter, downbeats_jitter), (beats_ramp, downbeats_ramp)):
        for mode in ("piecewise", "expressive"):
            tempo_map, _ = build_tempo_and_timesig_map(
                beats_sec=beats,
                downbeats_sec=downbeats,
                numerator=4,
                denominator=4,
                tempo_mode=mode,  # type: ignore[arg-type]
                ppq=ppq,
            )
            mapper = TempoTickMapper(tempo_map, ppq=ppq)
            errors_beats = [
                abs(mapper.sec_to_tick(t) - i * ppq) / float(ppq) for i, t in enumerate(beats)
            ]
            assert max(errors_beats) < 1.0 / 16.0, (
                f"mode={mode} max beat drift {max(errors_beats):.4f} >= 1/16 beat"
            )
            # Round-trip tick_to_sec consistency with sec_to_tick
            for t in beats[::25]:
                tk = mapper.sec_to_tick(t)
                assert abs(mapper.tick_to_sec(tk) - t) < 0.005

