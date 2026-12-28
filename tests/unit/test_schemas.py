"""Unit tests for Pydantic IR, PianoRoll, Report, and Event schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from music2midi.exceptions import JobCancelledError
from music2midi.schemas import (
    BeatGrid,
    CancellationToken,
    ChordSegment,
    ControlEvent,
    JobArtifacts,
    JobSummary,
    ModelLicenseAudit,
    NoteEvent,
    PianoRollNote,
    PianoRollPayload,
    PianoRollTrack,
    PitchBendPoint,
    ProgressEvent,
    TempoSegment,
    TimeSignatureEvent,
    TrackIR,
    TranscriptionReport,
    TranscriptionResult,
)


def test_note_event_duration_validation() -> None:
    note = NoteEvent(
        pitch=60,
        onset_sec=0.5,
        offset_sec=1.0,
        velocity=90,
        confidence=0.85,
        instrument="piano",
        gm_program=0,
        pitch_bends=[PitchBendPoint(rel_time_sec=0.1, cents=25.0)],
        source_model="transkun_v2",
    )
    reloaded = NoteEvent.model_validate_json(note.model_dump_json())
    assert reloaded == note

    with pytest.raises(ValidationError):
        NoteEvent(
            pitch=60,
            onset_sec=1.0,
            offset_sec=1.0,
            velocity=90,
            confidence=0.8,
            instrument="piano",
            gm_program=0,
            source_model="transkun_v2",
        )

    with pytest.raises(ValidationError):
        NoteEvent(
            pitch=60,
            onset_sec=1.2,
            offset_sec=0.8,
            velocity=90,
            confidence=0.8,
            instrument="piano",
            gm_program=0,
            source_model="transkun_v2",
        )


def test_ir_pianoroll_report_roundtrip() -> None:
    track_ir = TrackIR(
        track_name="vocals",
        gm_program=52,
        midi_channel=3,
        is_drum=False,
        active=True,
        stem_rms_db=-18.5,
        voiced_ratio=0.72,
        source_model="basic_pitch_vocal",
        notes=[
            NoteEvent(
                pitch=64,
                onset_sec=0.2,
                offset_sec=0.8,
                velocity=88,
                confidence=0.9,
                instrument="vocals",
                gm_program=52,
                source_model="basic_pitch_vocal",
            )
        ],
        controls=[ControlEvent(time_sec=0.2, cc_number=11, value=100)],
    )
    assert TrackIR.model_validate_json(track_ir.model_dump_json()) == track_ir

    grid = BeatGrid(
        duration_sec=10.0,
        tuning_offset_cents=5.0,
        tuning_shifted=False,
        beats_sec=[0.0, 0.5, 1.0, 1.5],
        downbeats_sec=[0.0, 2.0],
        tempo_map=[TempoSegment(time_sec=0.0, tick=0, bpm=120.0)],
        time_signatures=[TimeSignatureEvent(time_sec=0.0, tick=0, numerator=4, denominator=4)],
        estimated_key="C major",
        chords=[ChordSegment(start_sec=0.0, end_sec=2.0, chord="C")],
    )
    assert BeatGrid.model_validate_json(grid.model_dump_json()) == grid

    pr = PianoRollPayload(
        job_id="abc_def",
        ppq=480,
        duration_sec=10.0,
        tempo_map=grid.tempo_map,
        time_signatures=grid.time_signatures,
        bar_lines_sec=[0.0, 2.0],
        tracks=[
            PianoRollTrack(
                name="vocals",
                midi_channel=3,
                gm_program=52,
                is_drum=False,
                notes=[
                    PianoRollNote(
                        pitch=64,
                        onset_sec=0.2,
                        offset_sec=0.8,
                        onset_tick=192,
                        offset_tick=768,
                        velocity=88,
                        confidence=0.9,
                    )
                ],
            )
        ],
    )
    assert PianoRollPayload.model_validate_json(pr.model_dump_json()) == pr

    rep = TranscriptionReport(
        job_id="abc_def",
        preset="balanced",
        license_policy="commercial_safe",
        duration_sec=10.0,
        median_bpm=120.0,
        estimated_key="C major",
        tuning_offset_cents=0.0,
        stage_timings_sec={"preprocess": 0.1},
        track_note_counts={"vocals": 1},
        models_audit=[
            ModelLicenseAudit(
                role="beat",
                requested_model_id="beat_this",
                resolved_model_id="beat_this",
                code_license="MIT",
                weights_license="MIT",
                commercial_safe=True,
            )
        ],
    )
    assert TranscriptionReport.model_validate_json(rep.model_dump_json()) == rep

    ev = ProgressEvent(
        job_id="abc_def",
        stage="preprocess",
        progress=0.1,
        stage_progress=0.5,
        message="ok",
        elapsed_sec=0.2,
    )
    assert ProgressEvent.model_validate_json(ev.model_dump_json()) == ev

    artifacts = JobArtifacts(
        job_id="abc_def",
        midi_path=Path("out.mid"),
        report_json_path=Path("out.report.json"),
    )
    res = TranscriptionResult(job_id="abc_def", artifacts=artifacts, report=rep)
    assert TranscriptionResult.model_validate_json(res.model_dump_json()).job_id == "abc_def"

    summary = JobSummary(
        job_id="abc_def",
        source_audio_name="song.wav",
        audio_sha256="0" * 64,
        preset="balanced",
        license_policy="commercial_safe",
        status="completed",
        created_at=datetime.now(UTC),
        cache_size_bytes=1234,
    )
    assert JobSummary.model_validate_json(summary.model_dump_json()).cache_size_bytes == 1234


def test_cancellation_token() -> None:
    token = CancellationToken()
    assert not token.is_cancelled
    token.raise_if_cancelled()
    token.cancel()
    assert token.is_cancelled
    with pytest.raises(JobCancelledError):
        token.raise_if_cancelled()
