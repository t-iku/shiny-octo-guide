"""Intermediate representation (IR) Pydantic schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

TrackKind = Literal["piano", "vocals", "drums", "bass", "guitar", "other"]
LicensePolicy = Literal["commercial_safe", "strict_commercial", "all"]
TempoMode = Literal["constant", "piecewise", "expressive"]


class PitchBendPoint(BaseModel):
    """Pitch bend point relative to a note's onset time."""

    rel_time_sec: float = Field(ge=0.0)
    cents: float = Field(ge=-2400.0, le=2400.0)


class NoteEvent(BaseModel):
    """Single musical note event in seconds."""

    pitch: int = Field(ge=0, le=127)
    onset_sec: float = Field(ge=0.0)
    offset_sec: float = Field(gt=0.0)
    velocity: int = Field(ge=1, le=127)
    confidence: float = Field(ge=0.0, le=1.0)
    instrument: TrackKind
    gm_program: int = Field(ge=0, le=127)
    is_drum: bool = False
    pitch_bends: list[PitchBendPoint] = Field(default_factory=list)
    source_model: str

    @model_validator(mode="after")
    def _validate_duration(self) -> NoteEvent:
        if self.offset_sec <= self.onset_sec:
            raise ValueError("offset_sec must be strictly greater than onset_sec")
        return self


class ControlEvent(BaseModel):
    """MIDI control change event (e.g., CC64 sustain pedal, CC11 expression)."""

    time_sec: float = Field(ge=0.0)
    cc_number: int = Field(ge=0, le=127)
    value: int = Field(ge=0, le=127)


class TrackIR(BaseModel):
    """Intermediate representation for a single instrument track."""

    track_name: TrackKind
    gm_program: int = Field(ge=0, le=127)
    midi_channel: int = Field(ge=0, le=15)
    is_drum: bool = False
    active: bool = True
    stem_rms_db: float
    voiced_ratio: float = Field(ge=0.0, le=1.0)
    source_model: str
    fallback_used: bool = False
    notes: list[NoteEvent] = Field(default_factory=list)
    controls: list[ControlEvent] = Field(default_factory=list)


class TempoSegment(BaseModel):
    """Tempo map segment anchored at time_sec and MIDI tick."""

    time_sec: float = Field(ge=0.0)
    tick: int = Field(ge=0)
    bpm: float = Field(gt=0.0, le=400.0)


class TimeSignatureEvent(BaseModel):
    """Time signature meta event anchored at time_sec and MIDI tick."""

    time_sec: float = Field(ge=0.0)
    tick: int = Field(ge=0)
    numerator: int = Field(ge=1, le=32)
    denominator: Literal[2, 4, 8, 16]


class ChordSegment(BaseModel):
    """Rough chord estimate over a bar or segment."""

    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    chord: str


class BeatGrid(BaseModel):
    """Stage 2 global musical structure representation."""

    duration_sec: float = Field(gt=0.0)
    tuning_offset_cents: float
    tuning_shifted: bool
    beat_fallback_used: bool = False
    beats_sec: list[float] = Field(default_factory=list)
    downbeats_sec: list[float] = Field(default_factory=list)
    tempo_map: list[TempoSegment]
    time_signatures: list[TimeSignatureEvent]
    estimated_key: str
    chords: list[ChordSegment] = Field(default_factory=list)
