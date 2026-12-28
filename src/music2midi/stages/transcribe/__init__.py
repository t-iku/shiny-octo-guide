"""Stage 4 transcriber factory and public exports."""

from __future__ import annotations

from pathlib import Path

from music2midi.config import TranscriptionConfig
from music2midi.schemas.ir import TrackKind
from music2midi.stages.transcribe.base import (
    BaseTranscriber,
    TranscriptionOutput,
    stitch_chunk_outputs,
    transcribe_track_with_fallback,
)
from music2midi.stages.transcribe.bass import (
    BassTranscriber,
    correct_bass_octaves,
    monophonize_notes,
)
from music2midi.stages.transcribe.drums import (
    SimpleThreeBandDrumTranscriber,
    SpectralDrumTranscriber,
)
from music2midi.stages.transcribe.piano import TranskunPianoTranscriber
from music2midi.stages.transcribe.poly import BasicPitchPolyTranscriber
from music2midi.stages.transcribe.vocal import VocalTranscriber


def build_transcribers(
    track_name: TrackKind,
    resolved_model_id: str,
    config: TranscriptionConfig,
    model_dir: Path | None = None,
) -> tuple[BaseTranscriber, BaseTranscriber | None]:
    """Instantiate (primary, commercial_safe_fallback) transcriber pair for a track."""
    if track_name == "piano":
        fallback = BasicPitchPolyTranscriber(
            onset_thresh=0.50,
            frame_thresh=0.30,
            min_note_len_ms=35.0,
            pitch_range=(21, 108),
            include_pitch_bends=False,
            model_dir=model_dir,
        )
        if resolved_model_id == "transkun_v2":
            return TranskunPianoTranscriber(), fallback
        return fallback, None

    if track_name == "vocals":
        primary = VocalTranscriber(
            include_pitch_bends=config.vocal_pitch_bend,
            model_dir=model_dir,
        )
        fallback = BasicPitchPolyTranscriber(
            onset_thresh=0.45,
            frame_thresh=0.30,
            min_note_len_ms=60.0,
            pitch_range=(36, 84),
            include_pitch_bends=False,
            model_dir=model_dir,
        )
        return primary, fallback

    if track_name == "drums":
        if resolved_model_id == "simple_drum_3band":
            return SimpleThreeBandDrumTranscriber(), None
        return SpectralDrumTranscriber(), SimpleThreeBandDrumTranscriber()

    if track_name == "bass":
        fallback = BasicPitchPolyTranscriber(
            onset_thresh=0.50,
            frame_thresh=0.30,
            min_note_len_ms=50.0,
            pitch_range=(28, 67),
            include_pitch_bends=False,
            model_dir=model_dir,
        )
        return BassTranscriber(model_dir=model_dir), fallback

    if track_name == "guitar":
        return (
            BasicPitchPolyTranscriber(
                onset_thresh=0.55,
                frame_thresh=0.30,
                min_note_len_ms=40.0,
                pitch_range=(40, 88),
                include_pitch_bends=config.guitar_pitch_bend,
                model_dir=model_dir,
            ),
            None,
        )

    # other
    return (
        BasicPitchPolyTranscriber(
            onset_thresh=0.50,
            frame_thresh=0.30,
            min_note_len_ms=40.0,
            pitch_range=(24, 96),
            include_pitch_bends=False,
            model_dir=model_dir,
        ),
        None,
    )


__all__ = [
    "BaseTranscriber",
    "BasicPitchPolyTranscriber",
    "BassTranscriber",
    "SimpleThreeBandDrumTranscriber",
    "SpectralDrumTranscriber",
    "TranscriptionOutput",
    "TranskunPianoTranscriber",
    "VocalTranscriber",
    "build_transcribers",
    "correct_bass_octaves",
    "monophonize_notes",
    "stitch_chunk_outputs",
    "transcribe_track_with_fallback",
]
