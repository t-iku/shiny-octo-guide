"""Web UI piano-roll JSON payload schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field

from music2midi.schemas.ir import ControlEvent, TempoSegment, TimeSignatureEvent, TrackKind


class PianoRollNote(BaseModel):
    """Note representation with both second and MIDI tick coordinates."""

    pitch: int = Field(ge=0, le=127)
    onset_sec: float = Field(ge=0.0)
    offset_sec: float = Field(gt=0.0)
    onset_tick: int = Field(ge=0)
    offset_tick: int = Field(gt=0)
    velocity: int = Field(ge=1, le=127)
    confidence: float = Field(ge=0.0, le=1.0)


class PianoRollTrack(BaseModel):
    """Track entry in PianoRollPayload."""

    name: TrackKind
    midi_channel: int = Field(ge=0, le=15)
    gm_program: int = Field(ge=0, le=127)
    is_drum: bool
    stem_audio_path: str | None = None
    notes: list[PianoRollNote] = Field(default_factory=list)
    controls: list[ControlEvent] = Field(default_factory=list)


class PianoRollPayload(BaseModel):
    """Contract exported for Web UI visualization and synchronized playback."""

    schema_version: str = "1.0"
    job_id: str
    ppq: int
    duration_sec: float
    tempo_map: list[TempoSegment]
    time_signatures: list[TimeSignatureEvent]
    bar_lines_sec: list[float]
    tracks: list[PianoRollTrack]
