"""Unit tests for Stage 3 separation gating/cascade and Stage 4 chunking/model helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from music2midi.config import SeparationConfig
from music2midi.registry import ModelRegistry
from music2midi.schemas.ir import ControlEvent, NoteEvent, PitchBendPoint, TrackKind
from music2midi.stages.separate import BaseSeparator, evaluate_stem_activity, separate_audio
from music2midi.stages.transcribe.base import (
    BaseTranscriber,
    TranscriptionOutput,
    stitch_chunk_outputs,
    transcribe_track_with_fallback,
)
from music2midi.stages.transcribe.bass import correct_bass_octaves, monophonize_notes
from music2midi.stages.transcribe.piano import convert_transkun_events
from music2midi.stages.transcribe.vocal import attach_f0_pitch_bends, segment_notes_from_pyin


class _DummyCascadeSeparator(BaseSeparator):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def separate(
        self, stereo: np.ndarray, sr: int, model_id: str, device: str
    ) -> dict[TrackKind, np.ndarray]:
        self.calls.append(model_id)
        zeros = np.zeros_like(stereo)
        if model_id == "htdemucs_ft":
            return {"vocals": stereo * 0.6, "drums": zeros, "bass": zeros, "other": stereo * 0.4}
        # Pass 2 returns a dummy residual vocals stem that MUST be discarded!
        return {
            "vocals": np.full_like(stereo, 0.99),
            "piano": stereo * 0.2,
            "drums": zeros,
            "bass": zeros,
            "guitar": zeros,
            "other": zeros,
        }


def test_ultra_cascade_discards_pass2_residual_vocals_and_inactive_stems() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr
    tone = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([tone, tone], axis=1)

    sep = _DummyCascadeSeparator()
    cfg = SeparationConfig(
        enabled=True,
        cascade_vocal_first=True,
        vocal_first_model="htdemucs_ft",
        stem_model="htdemucs_6s",
    )
    from music2midi.config import PipelineConfig

    pipe_cfg = PipelineConfig.from_preset("ultra", license_policy="commercial_safe")
    plan = ModelRegistry.from_default().resolve_plan(pipe_cfg)
    res = separate_audio(
        stereo=stereo,
        sr=sr,
        config=cfg,
        tracks=["vocals", "piano", "bass", "drums", "guitar", "other"],
        resolved_plan=plan,
        separator_override=sep,
    )
    assert sep.calls == ["htdemucs_ft", "htdemucs_6s"]
    # Pass 1 vocals retained (0.6x tone), NOT Pass 2 residual 0.99 DC!
    assert np.allclose(res.stems["vocals"].audio, stereo * 0.6, atol=1e-5)
    assert res.stems["vocals"].active is True
    assert res.stems["piano"].active is True
    assert res.stems["drums"].active is False
    assert res.stems["bass"].active is False

    active, level_db, ratio = evaluate_stem_activity(np.zeros((sr, 2), dtype=np.float32), sr)
    assert active is False and level_db < -80.0 and ratio == 0.0


def test_sliding_window_stitching_and_cc64_reconciliation() -> None:
    n_chunk0 = NoteEvent(
        pitch=60,
        onset_sec=8.0,
        offset_sec=10.5,
        velocity=90,
        confidence=0.8,
        instrument="piano",
        gm_program=0,
        pitch_bends=[PitchBendPoint(rel_time_sec=0.5, cents=10.0)],
        source_model="test",
    )
    n_chunk1 = NoteEvent(
        pitch=60,
        onset_sec=10.0,
        offset_sec=12.0,
        velocity=90,
        confidence=0.9,
        instrument="piano",
        gm_program=0,
        pitch_bends=[PitchBendPoint(rel_time_sec=0.5, cents=20.0)],
        source_model="test",
    )
    c_chunk0 = [ControlEvent(time_sec=7.0, cc_number=64, value=127)]
    c_chunk1 = [ControlEvent(time_sec=11.0, cc_number=64, value=0)]

    # Chunk 0: [0, 12], Chunk 1: [8, 20] -> t_mid = 10.0
    notes, controls = stitch_chunk_outputs(
        [
            (0.0, 12.0, [n_chunk0], c_chunk0),
            (8.0, 20.0, [n_chunk1], c_chunk1),
        ],
        is_drum=False,
    )
    assert len(notes) == 1
    assert notes[0].onset_sec == 8.0
    assert notes[0].offset_sec == 12.0
    assert len(notes[0].pitch_bends) == 2
    assert controls[0].value == 127 and controls[1].value == 0


class _FailingTranscriber(BaseTranscriber):
    model_id = "failing"

    def transcribe_chunk(
        self, audio: np.ndarray, sr: int, track_name: TrackKind, device: str = "cpu"
    ) -> TranscriptionOutput:
        raise RuntimeError("boom")


class _OkTranscriber(BaseTranscriber):
    model_id = "fallback_ok"

    def transcribe_chunk(
        self, audio: np.ndarray, sr: int, track_name: TrackKind, device: str = "cpu"
    ) -> TranscriptionOutput:
        return TranscriptionOutput(notes=[], source_model=self.model_id)


def test_transcribe_fallback_and_helpers() -> None:
    ir, _, warnings = transcribe_track_with_fallback(
        primary=_FailingTranscriber(),
        fallback=_OkTranscriber(),
        audio=np.zeros((1024, 2), dtype=np.float32),
        sr=44100,
        track_name="piano",
        stem_rms_db=-20.0,
        voiced_ratio=0.5,
    )
    assert ir.fallback_used is True
    assert ir.source_model == "fallback_ok"
    assert warnings

    # Transkun conversion (note + CC64)
    raw = [
        SimpleNamespace(pitch=60, start=0.1, end=0.6, velocity=85),
        SimpleNamespace(pitch=-64, start=0.1, end=0.8, velocity=127),
    ]
    notes, ccs = convert_transkun_events(raw)
    assert len(notes) == 1 and notes[0].pitch == 60
    assert len(ccs) == 2 and ccs[0].cc_number == 64 and ccs[0].value == 127 and ccs[1].value == 0

    # Bass CQT octave-down correction (synthesize E2=82.4Hz fundamental, pretend detected E3=52)
    sr = 22050
    t = np.arange(sr, dtype=np.float32) / sr
    e2_hz = 440.0 * (2.0 ** ((40 - 69) / 12.0))
    bass_sig = (
        0.7 * np.sin(2.0 * np.pi * e2_hz * t) + 0.3 * np.sin(2.0 * np.pi * (2 * e2_hz) * t)
    ).astype(np.float32)
    wrong_note = NoteEvent(
        pitch=52,
        onset_sec=0.1,
        offset_sec=0.8,
        velocity=90,
        confidence=0.8,
        instrument="bass",
        gm_program=33,
        source_model="basic_pitch_bass",
    )
    fixed = correct_bass_octaves([wrong_note], bass_sig, sr, energy_ratio_threshold=0.35)
    assert fixed[0].pitch == 40

    # Monophonize overlaps
    mono = monophonize_notes(
        [
            wrong_note.model_copy(update={"onset_sec": 0.0, "offset_sec": 1.0, "pitch": 40}),
            wrong_note.model_copy(update={"onset_sec": 0.5, "offset_sec": 1.2, "pitch": 43}),
        ]
    )
    assert len(mono) == 2 and mono[0].offset_sec == 0.5

    # Vocal pyin segmentation + pitch bends
    times = np.linspace(0.0, 1.0, 101, dtype=np.float32)
    f0 = 440.0 * (2.0 ** ((0.25 * np.sin(2.0 * np.pi * 5.0 * times)) / 12.0))
    vp = np.ones_like(times) * 0.9
    seg = segment_notes_from_pyin(times, f0.astype(np.float32), vp)
    assert len(seg) == 1 and seg[0].pitch == 69
    bent = attach_f0_pitch_bends(seg, times, f0.astype(np.float32), vp)
    assert len(bent[0].pitch_bends) > 0
