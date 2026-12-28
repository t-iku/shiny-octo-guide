"""music2midi: High-accuracy multi-track Audio-to-MIDI conversion library."""

from music2midi.config import PipelineConfig, PostProcessConfig, TheoryConfig
from music2midi.exceptions import (
    AudioInputError,
    ConfigurationError,
    JobCancelledError,
    JobNotFoundError,
    LicensePolicyViolationError,
    ModelLoadError,
    Music2MidiError,
)
from music2midi.registry import ModelRegistry, ModelSpec, ResolvedPlan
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
from music2midi.service import TranscriptionService

__version__ = "0.1.0"

__all__ = [
    "AudioInputError",
    "BeatGrid",
    "CancellationToken",
    "ChordSegment",
    "ConfigurationError",
    "ControlEvent",
    "JobArtifacts",
    "JobCancelledError",
    "JobNotFoundError",
    "JobSummary",
    "LicensePolicyViolationError",
    "ModelLicenseAudit",
    "ModelLoadError",
    "ModelRegistry",
    "ModelSpec",
    "Music2MidiError",
    "NoteEvent",
    "PianoRollNote",
    "PianoRollPayload",
    "PianoRollTrack",
    "PipelineConfig",
    "PitchBendPoint",
    "PostProcessConfig",
    "ProgressEvent",
    "ResolvedPlan",
    "TempoSegment",
    "TheoryConfig",
    "TimeSignatureEvent",
    "TrackIR",
    "TranscriptionReport",
    "TranscriptionResult",
    "TranscriptionService",
    "__version__",
]
