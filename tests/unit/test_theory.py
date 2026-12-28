"""Unit and CLI integration tests for optional Step 1-3 music-theoretic post-processing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from music2midi.cli import app
from music2midi.config import (
    PipelineConfig,
    PostProcessConfig,
    TheoryConfig,
    parse_theory_steps_spec,
)
from music2midi.exceptions import ConfigurationError
from music2midi.registry import ModelRegistry, compute_upstream_hash
from music2midi.schemas.ir import (
    BeatGrid,
    ChordSegment,
    ControlEvent,
    NoteEvent,
    TempoSegment,
    TimeSignatureEvent,
    TrackIR,
    TrackKind,
)
from music2midi.stages.postprocess import postprocess_ensemble, postprocess_track
from music2midi.stages.theory import estimate_local_swing_ratio

runner = CliRunner()


def _make_grid(
    bpm: float = 120.0,
    key: str = "C major",
    bars: int = 4,
    chords: list[ChordSegment] | None = None,
) -> BeatGrid:
    beat_dur = 60.0 / bpm
    bar_dur = 4.0 * beat_dur
    total_dur = bars * bar_dur
    return BeatGrid(
        duration_sec=total_dur,
        tuning_offset_cents=0.0,
        tuning_shifted=False,
        beat_fallback_used=False,
        beats_sec=[i * beat_dur for i in range(bars * 4)],
        downbeats_sec=[b * bar_dur for b in range(bars)],
        tempo_map=[TempoSegment(time_sec=0.0, tick=0, bpm=bpm)],
        time_signatures=[TimeSignatureEvent(time_sec=0.0, tick=0, numerator=4, denominator=4)],
        estimated_key=key,
        chords=chords or [],
    )


def _note(
    pitch: int,
    onset: float,
    offset: float,
    instrument: TrackKind = "guitar",
    conf: float = 0.85,
    vel: int = 90,
    is_drum: bool = False,
) -> NoteEvent:
    gm_map: dict[TrackKind, int] = {
        "piano": 0,
        "bass": 33,
        "guitar": 25,
        "vocals": 52,
        "other": 48,
        "drums": 0,
    }
    return NoteEvent(
        pitch=pitch,
        onset_sec=onset,
        offset_sec=offset,
        velocity=vel,
        confidence=conf,
        instrument=instrument,
        gm_program=gm_map[instrument],
        is_drum=is_drum,
        source_model="transkun_v2" if instrument == "piano" else "basic_pitch",
    )


def _track_ir(
    name: TrackKind,
    notes: list[NoteEvent],
    controls: list[ControlEvent] | None = None,
) -> TrackIR:
    ch_map: dict[TrackKind, int] = {
        "piano": 0,
        "bass": 1,
        "guitar": 2,
        "vocals": 3,
        "other": 4,
        "drums": 9,
    }
    gm_map: dict[TrackKind, int] = {
        "piano": 0,
        "bass": 33,
        "guitar": 25,
        "vocals": 52,
        "other": 48,
        "drums": 0,
    }
    return TrackIR(
        track_name=name,
        gm_program=gm_map[name],
        midi_channel=ch_map[name],
        is_drum=(name == "drums"),
        active=True,
        stem_rms_db=-16.0,
        voiced_ratio=0.75,
        source_model="transkun_v2" if name == "piano" else "basic_pitch",
        notes=notes,
        controls=controls or [],
    )


def test_theory_config_defaults_and_upstream_hash_invariance() -> None:
    default_cfg = TheoryConfig()
    assert default_cfg.any_enabled is False
    assert default_cfg.enabled_step_names == []

    assert parse_theory_steps_spec("all") == {
        "step1_harmony": True,
        "step2_idiom": True,
        "step3_groove": True,
    }
    assert parse_theory_steps_spec("none") == {
        "step1_harmony": False,
        "step2_idiom": False,
        "step3_groove": False,
    }
    assert parse_theory_steps_spec("1,3") == {
        "step1_harmony": True,
        "step2_idiom": False,
        "step3_groove": True,
    }
    assert parse_theory_steps_spec("idiom") == {
        "step1_harmony": False,
        "step2_idiom": True,
        "step3_groove": False,
    }
    with pytest.raises(ConfigurationError):
        parse_theory_steps_spec("1,invalid_step")

    # Enabling theory Steps 1-3 must NOT invalidate Stage 1-4 upstream IR cache hash.
    reg = ModelRegistry.from_default()
    base = PipelineConfig.from_preset("balanced")
    with_theory = PipelineConfig.from_preset(
        "balanced",
        overrides={
            "postprocessing": {
                "theory": {"step1_harmony": True, "step2_idiom": True, "step3_groove": True}
            }
        },
    )
    assert with_theory.postprocessing.theory.enabled_step_names == [
        "step1_harmony",
        "step2_idiom",
        "step3_groove",
    ]
    assert compute_upstream_hash(base, reg.resolve_plan(base)) == compute_upstream_hash(
        with_theory, reg.resolve_plan(with_theory)
    )


def test_step1_hybrid_harmony_pitch_hierarchy_and_chord_bleed_trim() -> None:
    # 2 bars @ 120 BPM (bar 1: [0.0, 2.0) = G7, bar 2: [2.0, 4.0) = C)
    grid = _make_grid(bpm=120.0, key="C major", bars=2)

    # Piano & Bass clearly establish G7 in bar 1 and C major in bar 2.
    # Piano holds B3 (59) & F4 (65) spilling 0.4s into bar 2 (C major), plus CC64 held across 2.0s.
    piano_notes = [
        _note(55, 0.0, 1.95, "piano", conf=0.92),  # G3
        _note(59, 0.0, 2.40, "piano", conf=0.60),  # B3 reverb bleed across chord change -> trim!
        _note(62, 0.0, 1.95, "piano", conf=0.92),  # D4
        _note(65, 0.0, 2.35, "piano", conf=0.58),  # F4 reverb bleed across chord change -> trim!
        _note(60, 2.0, 3.90, "piano", conf=0.95),  # C4
        _note(64, 2.0, 3.90, "piano", conf=0.95),  # E4
        _note(67, 2.0, 3.90, "piano", conf=0.95),  # G4
    ]
    piano_ctrls = [
        ControlEvent(time_sec=0.0, cc_number=64, value=127),
        ControlEvent(time_sec=3.95, cc_number=64, value=0),
    ]
    bass_notes = [
        _note(43, 0.0, 1.95, "bass", conf=0.92),  # G2 root
        _note(36, 2.0, 3.90, "bass", conf=0.94),  # C2 root
    ]

    # Guitar in bar 2 (C major) contains:
    # 1) High-confidence expressive chromatic blue note Eb4 (63, conf=0.90) -> PROTECTED!
    # 2) Off-beat stepwise passing tone C#4 (61, conf=0.48) between C4 (60) and D4 (62) -> KEPT!
    # 3) Isolated low-confidence strong-beat clash C#5 (73, conf=0.42) after C5 (72) -> SNAPPED!
    # 4) Ultra-low-confidence simultaneous semitone ghost F4 (65, conf=0.28) clashing with E4 (64)
    #    -> DROPPED!
    guitar_notes = [
        _note(63, 2.00, 2.20, "guitar", conf=0.90),  # Protected high-conf blue note
        _note(60, 2.25, 2.45, "guitar", conf=0.88),  # C4
        _note(61, 2.48, 2.60, "guitar", conf=0.48),  # C#4 stepwise passing tone (off-beat)
        _note(62, 2.62, 2.85, "guitar", conf=0.88),  # D4 resolution
        _note(72, 2.88, 2.98, "guitar", conf=0.88),  # C5
        _note(73, 3.00, 3.30, "guitar", conf=0.42),  # C#5 strong-beat isolated error -> snap to C5
        _note(64, 3.50, 3.85, "guitar", conf=0.91),  # E4 chord tone
        _note(65, 3.50, 3.70, "guitar", conf=0.28),  # Simultaneous F4 ghost -> drop
    ]

    pp_cfg = PostProcessConfig(
        quantize_strength=0.0,
        harmonic_suppression=False,
        recalibrate_velocity_from_audio=False,
        theory=TheoryConfig(step1_harmony=True),
    )
    res = postprocess_ensemble(
        [
            _track_ir("piano", piano_notes, controls=piano_ctrls),
            _track_ir("bass", bass_notes),
            _track_ir("guitar", guitar_notes),
        ],
        beat_grid=grid,
        config=pp_cfg,
        ppq=480,
    )

    assert "step1_harmony" in res.theory_diagnostics.applied_steps
    assert [c.chord for c in res.beat_grid.chords] == ["G7", "C"]

    by_name = {t.track_ir.track_name: t for t in res.tracks}
    piano_out = by_name["piano"]
    # B3 (59) and F4 (65) spillover into bar 2 (t=2.0s) must be trimmed at chord boundary!
    for pn in piano_out.notes:
        if pn.note.pitch in (59, 65):
            assert pn.note.offset_sec <= 2.01
    # Piano sustain pedal should have a re-pedal lift (value 0) near t=2.0s
    assert any(
        c.control.cc_number == 64 and c.control.value == 0 and 1.95 <= c.control.time_sec <= 2.02
        for c in piano_out.controls
    )

    guitar_pitches = [gn.note.pitch for gn in by_name["guitar"].notes]
    assert 63 in guitar_pitches  # High-confidence blue note preserved
    assert 61 in guitar_pitches  # Stepwise off-beat passing tone preserved
    assert 73 not in guitar_pitches  # Isolated strong-beat C#5 snapped into harmony
    assert 65 not in guitar_pitches  # Low-confidence simultaneous F4 ghost dropped
    assert res.theory_diagnostics.stats.get("pitches_snapped", 0) >= 1
    assert res.theory_diagnostics.stats.get("dissonant_ghosts_dropped", 0) >= 1
    assert res.theory_diagnostics.stats.get("chord_bleeds_trimmed", 0) >= 2


def test_step2_guitar_idiom_drum_four_limbs_and_melodic_leap_viterbi() -> None:
    grid = _make_grid(bpm=120.0, key="C major", bars=2)

    # 1. Guitar: 8 simultaneous notes (exceeds 6 strings + wide impossible fret span ghosts)
    guitar_cluster = [
        _note(40, 0.50, 1.20, "guitar", conf=0.92, vel=100),  # E2 open
        _note(47, 0.50, 1.20, "guitar", conf=0.90, vel=95),  # B2 (A string fret 2)
        _note(52, 0.50, 1.20, "guitar", conf=0.90, vel=95),  # E3 (D string fret 2)
        _note(56, 0.50, 1.20, "guitar", conf=0.88, vel=92),  # G#3 (G string fret 1)
        _note(59, 0.50, 1.20, "guitar", conf=0.88, vel=90),  # B3 open
        _note(64, 0.50, 1.20, "guitar", conf=0.88, vel=90),  # E4 open
        _note(78, 0.51, 1.10, "guitar", conf=0.45, vel=55),  # F#5 fret-14 ghost (7th note)
        _note(83, 0.51, 1.10, "guitar", conf=0.40, vel=50),  # B5 fret-19 ghost (8th note)
    ]

    # 2. Drums: Simultaneous Kick(36) + ClosedHH(42) + OpenHH(46) + Snare(38) + Tom(45) + Crash(49)
    drum_cluster = [
        _note(36, 0.00, 0.05, "drums", conf=0.95, vel=115, is_drum=True),  # Kick (foot)
        _note(49, 0.00, 0.40, "drums", conf=0.88, vel=110, is_drum=True),  # Crash (hand 1)
        _note(38, 0.005, 0.05, "drums", conf=0.84, vel=105, is_drum=True),  # Snare (hand 2)
        _note(42, 0.004, 0.05, "drums", conf=0.50, vel=65, is_drum=True),  # Closed HH bleed
        _note(46, 0.004, 0.25, "drums", conf=0.48, vel=60, is_drum=True),  # Open HH conflict
        _note(45, 0.006, 0.05, "drums", conf=0.42, vel=55, is_drum=True),  # Mid Tom bleed
    ]

    # 3. Vocals: Stepwise C4 -> D4 -> E5 (+12 octave harmonic error, conf=0.44) -> F4,
    # followed later by a real high-confidence octave jump C5 (conf=0.91).
    vocal_line = [
        _note(60, 0.00, 0.38, "vocals", conf=0.90),  # C4
        _note(62, 0.40, 0.78, "vocals", conf=0.90),  # D4
        _note(76, 0.80, 1.18, "vocals", conf=0.44),  # E5 octave spike -> should fold to E4 (64)
        _note(65, 1.20, 1.58, "vocals", conf=0.90),  # F4
        _note(77, 1.60, 1.98, "vocals", conf=0.91),  # F5 intentional high-conf jump -> protected!
    ]

    pp_cfg = PostProcessConfig(
        quantize_strength=0.0,
        harmonic_suppression=False,
        recalibrate_velocity_from_audio=False,
        theory=TheoryConfig(step2_idiom=True),
    )
    res = postprocess_ensemble(
        [
            _track_ir("guitar", guitar_cluster),
            _track_ir("drums", drum_cluster),
            _track_ir("vocals", vocal_line),
        ],
        beat_grid=grid,
        config=pp_cfg,
        ppq=480,
    )
    by_name = {t.track_ir.track_name: t for t in res.tracks}

    assert len(by_name["guitar"].notes) == 6
    assert {n.note.pitch for n in by_name["guitar"].notes} == {40, 47, 52, 56, 59, 64}

    drum_pitches = {n.note.pitch for n in by_name["drums"].notes}
    # 1 foot (36) + top 2 hands (49, 38) = 3 hits; HH conflict & extra bleed pruned
    assert drum_pitches == {36, 38, 49}

    vocal_pitches = [n.note.pitch for n in by_name["vocals"].notes]
    assert vocal_pitches == [60, 62, 64, 65, 77]
    assert res.theory_diagnostics.stats["guitar_idiom_pruned"] == 2
    assert res.theory_diagnostics.stats["drum_limb_pruned"] >= 3
    assert res.theory_diagnostics.stats["melodic_leaps_smoothed"] == 1


def test_step3_kick_bass_lock_swing_preservation_and_duration_velocity() -> None:
    # 4 bars @ 120 BPM (1 beat = 0.5s = 480 ticks)
    grid = _make_grid(bpm=120.0, key="C major", bars=4)

    # Kick at exact beats 0.000, 0.500, 1.000; Bass lags by ~20ms (0.020, 0.518, 1.022)
    drums_notes = [
        _note(36, 0.000, 0.050, "drums", conf=0.95, vel=110, is_drum=True),
        _note(36, 0.500, 0.050 + 0.500, "drums", conf=0.95, vel=108, is_drum=True),
        _note(36, 1.000, 0.050 + 1.000, "drums", conf=0.95, vel=110, is_drum=True),
    ]
    bass_notes = [
        _note(36, 0.020, 0.460, "bass", conf=0.62, vel=85),
        _note(38, 0.518, 0.960, "bass", conf=0.60, vel=84),
        _note(40, 1.022, 1.460, "bass", conf=0.60, vel=86),
    ]

    # Swung guitar phrase: off-beat 8ths at 2/3 of a beat (~0.333s within each 0.5s beat -> ~66.6%)
    # Plus one weak-subdivision low-confidence velocity spike (vel=126 amidst ~75)
    swung_onsets = [
        0.00,
        0.332,
        0.50,
        0.834,
        1.00,
        1.331,
        1.50,
        1.835,
    ]
    guitar_notes = [
        _note(
            60 + (i % 4),
            t,
            t + 0.14,
            "guitar",
            conf=0.45 if i == 3 else 0.85,
            vel=126 if i == 3 else 75,
        )
        for i, t in enumerate(swung_onsets)
    ]

    # Check swing estimator directly on tick values
    swing_ticks = [int(round(t * 2.0 * 480)) for t in swung_onsets]
    est_swing = estimate_local_swing_ratio(swing_ticks, ppq=480)
    assert 0.63 <= est_swing <= 0.68

    pp_cfg = PostProcessConfig(
        quantize_strength=1.0,
        quantize_grid="16th",
        harmonic_suppression=False,
        recalibrate_velocity_from_audio=False,
        theory=TheoryConfig(step3_groove=True),
    )
    res = postprocess_ensemble(
        [
            _track_ir("drums", drums_notes),
            _track_ir("bass", bass_notes),
            _track_ir("guitar", guitar_notes),
        ],
        beat_grid=grid,
        config=pp_cfg,
        ppq=480,
    )
    by_name = {t.track_ir.track_name: t for t in res.tracks}

    # Kick & Bass locked tightly before quantization and land on identical beat ticks (0, 480, 960)
    assert res.theory_diagnostics.stats.get("kick_bass_locked", 0) == 3
    bass_out = by_name["bass"].notes
    assert [n.onset_tick for n in bass_out] == [0, 480, 960]
    # Legato micro-gap normalization bridges bass notes (460 -> 480, 960 -> 960) cleanly!
    assert bass_out[0].offset_tick == 480
    assert bass_out[1].offset_tick == 960

    # Swung off-beats must NOT be flattened to straight 8th (240 ticks); they stay around ~320 ticks
    g_out = by_name["guitar"].notes
    first_offbeat_phase = g_out[1].onset_tick % 480
    assert 295 <= first_offbeat_phase <= 335
    # Low-confidence weak-beat velocity spike (126) is damped closer to the phrase median (75)
    assert g_out[3].note.velocity < 120


def test_single_track_postprocess_with_theory_and_cli_flags(tmp_path: Path) -> None:
    # Verify postprocess_track standalone helper honors TheoryConfig too
    grid = _make_grid(bpm=120.0, key="C major", bars=1)
    ir = _track_ir(
        "vocals",
        [
            _note(60, 0.0, 0.45, "vocals", conf=0.9),
            _note(74, 0.5, 0.95, "vocals", conf=0.42),  # D5 octave jump -> D4 (62)
            _note(64, 1.0, 1.45, "vocals", conf=0.9),
        ],
    )
    proc = postprocess_track(
        ir,
        grid,
        PostProcessConfig(
            quantize_strength=0.5,
            theory=TheoryConfig(step2_idiom=True, step3_groove=True),
        ),
    )
    assert [n.note.pitch for n in proc.notes] == [60, 62, 64]

    # End-to-end CLI test with --theory-steps on transcribe & refine
    sr = 22050
    t = np.arange(int(2.5 * sr), dtype=np.float32) / sr
    y = np.zeros_like(t)
    for b in range(5):
        pos = int(b * 0.5 * sr)
        tk = np.arange(int(0.12 * sr), dtype=np.float32) / sr
        kick = 0.65 * np.sin(2.0 * np.pi * 60.0 * tk) * np.exp(-tk * 18.0)
        end = min(y.size, pos + kick.size)
        y[pos:end] += kick[: end - pos]
    wav_path = tmp_path / "drums.wav"
    sf.write(str(wav_path), np.stack([y, y], axis=1), sr)

    cache_dir = tmp_path / "cache"
    out_mid = tmp_path / "out.mid"
    r1 = runner.invoke(
        app,
        [
            "transcribe",
            str(wav_path),
            "-o",
            str(out_mid),
            "--preset",
            "solo-drums",
            "--beat-model",
            "librosa",
            "--theory-steps",
            "1,2,3",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert r1.exit_code == 0, r1.output
    rep_data = json.loads((tmp_path / "out.report.json").read_text(encoding="utf-8"))
    assert rep_data["theory_applied_steps"] == ["step1_harmony", "step2_idiom", "step3_groove"]

    # CLI refine toggling individual --theory-step2 flag
    ref_mid = tmp_path / "refined.mid"
    r2 = runner.invoke(
        app,
        [
            "refine",
            str(wav_path),
            "-o",
            str(ref_mid),
            "--theory-step2",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert r2.exit_code == 0, r2.output
    rep2_data = json.loads((tmp_path / "refined.report.json").read_text(encoding="utf-8"))
    assert rep2_data["theory_applied_steps"] == ["step2_idiom"]

    # Invalid --theory-steps fails gracefully with exit code 1
    r_bad = runner.invoke(
        app,
        [
            "refine",
            str(wav_path),
            "-o",
            str(ref_mid),
            "--theory-steps",
            "99",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert r_bad.exit_code == 1
