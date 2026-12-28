"""Unit tests for Stage 5 post-processing, harmonic suppression, velocity, and quantization."""

from __future__ import annotations

import numpy as np

from music2midi.config import PostProcessConfig
from music2midi.schemas.ir import (
    BeatGrid,
    NoteEvent,
    PitchBendPoint,
    TempoSegment,
    TimeSignatureEvent,
    TrackIR,
)
from music2midi.stages.postprocess import (
    merge_fragments_and_trim_overlaps_sec,
    postprocess_track,
    recalibrate_velocity_from_audio,
    suppress_harmonic_ghosts,
)


def _grid(bpm: float = 120.0, key: str = "C major", fallback: bool = False) -> BeatGrid:
    return BeatGrid(
        duration_sec=8.0,
        tuning_offset_cents=0.0,
        tuning_shifted=False,
        beat_fallback_used=fallback,
        beats_sec=[i * (60.0 / bpm) for i in range(16)],
        downbeats_sec=[0.0, 2.0, 4.0, 6.0],
        tempo_map=[TempoSegment(time_sec=0.0, tick=0, bpm=bpm)],
        time_signatures=[TimeSignatureEvent(time_sec=0.0, tick=0, numerator=4, denominator=4)],
        estimated_key=key,
    )


def test_harmonic_ghost_suppression_protects_piano() -> None:
    fund = NoteEvent(
        pitch=48,
        onset_sec=0.50,
        offset_sec=1.00,
        velocity=100,
        confidence=0.9,
        instrument="guitar",
        gm_program=25,
        source_model="basic_pitch",
    )
    ghost_oct = fund.model_copy(
        update={"pitch": 60, "onset_sec": 0.51, "velocity": 35, "confidence": 0.5}
    )
    real_chord = fund.model_copy(
        update={"pitch": 55, "onset_sec": 0.50, "velocity": 95, "confidence": 0.9}
    )

    cleaned = suppress_harmonic_ghosts([fund, ghost_oct, real_chord], "guitar")
    assert {n.pitch for n in cleaned} == {48, 55}

    # Piano protects intentional octave playing.
    piano_kept = suppress_harmonic_ghosts(
        [
            fund.model_copy(update={"instrument": "piano", "gm_program": 0}),
            ghost_oct.model_copy(update={"instrument": "piano", "gm_program": 0}),
        ],
        "piano",
    )
    assert len(piano_kept) == 2


def test_fragment_merge_and_rms_velocity_recalibration() -> None:
    n1 = NoteEvent(
        pitch=60,
        onset_sec=0.0,
        offset_sec=0.40,
        velocity=70,
        confidence=0.9,
        instrument="guitar",
        gm_program=25,
        source_model="basic_pitch",
    )
    n2 = n1.model_copy(update={"onset_sec": 0.415, "offset_sec": 0.80, "confidence": 0.45})
    merged = merge_fragments_and_trim_overlaps_sec([n1, n2])
    assert len(merged) == 1 and merged[0].offset_sec == 0.80

    # Velocity recalibration restores quiet vs loud ratio.
    sr = 22050
    t = np.arange(sr, dtype=np.float32) / sr
    y = np.zeros(sr * 2, dtype=np.float32)
    y[:sr] = 0.1 * np.sin(2.0 * np.pi * 440.0 * t)
    y[sr:] = 0.8 * np.sin(2.0 * np.pi * 440.0 * t)
    quiet = NoteEvent(
        pitch=69,
        onset_sec=0.05,
        offset_sec=0.5,
        velocity=80,
        confidence=0.9,
        instrument="guitar",
        gm_program=25,
        source_model="basic_pitch",
    )
    loud = quiet.model_copy(update={"onset_sec": 1.05, "offset_sec": 1.5, "velocity": 80})
    recal = recalibrate_velocity_from_audio([quiet, loud], y, sr)
    assert recal[1].velocity > recal[0].velocity + 40


def test_adaptive_quantization_and_post_integrity_guards() -> None:
    # Two very close notes of identical pitch that collapse to the same quantized grid tick,
    # plus a short bent note.
    n1 = NoteEvent(
        pitch=64,
        onset_sec=0.502,
        offset_sec=0.560,
        velocity=95,
        confidence=0.9,
        instrument="guitar",
        gm_program=25,
        pitch_bends=[PitchBendPoint(rel_time_sec=0.02, cents=50.0)],
        source_model="basic_pitch",
    )
    n2 = n1.model_copy(
        update={"onset_sec": 0.508, "offset_sec": 0.580, "velocity": 60, "pitch_bends": []}
    )
    n3 = n1.model_copy(
        update={"pitch": 67, "onset_sec": 0.745, "offset_sec": 1.10, "pitch_bends": []}
    )
    # Out-of-scale short low-confidence note (C#4 in C major)
    oos = n1.model_copy(
        update={
            "pitch": 61,
            "onset_sec": 1.50,
            "offset_sec": 1.55,
            "confidence": 0.3,
            "pitch_bends": [],
        }
    )

    ir = TrackIR(
        track_name="guitar",
        gm_program=25,
        midi_channel=2,
        stem_rms_db=-18.0,
        voiced_ratio=0.8,
        source_model="basic_pitch",
        notes=[n1, n2, n3, oos],
    )
    proc = postprocess_track(
        ir,
        _grid(120.0, "C major"),
        PostProcessConfig(quantize_strength=1.0, quantize_grid="auto", scale_snap="soft"),
        ppq=480,
    )
    assert proc.out_of_scale_ratio > 0.0
    # Strict invariants: no zero-length notes, no same-pitch overlaps, bends inside note duration.
    by_pitch: dict[int, list[tuple[int, int]]] = {}
    for item in proc.notes:
        assert item.offset_tick > item.onset_tick
        dur = item.note.offset_sec - item.note.onset_sec
        for pb in item.note.pitch_bends:
            assert 0.0 <= pb.rel_time_sec <= dur + 1e-6
        by_pitch.setdefault(item.note.pitch, []).append((item.onset_tick, item.offset_tick))
    for intervals in by_pitch.values():
        intervals.sort()
        for (_, off_a), (on_b, _) in zip(intervals[:-1], intervals[1:], strict=False):
            assert off_a <= on_b
