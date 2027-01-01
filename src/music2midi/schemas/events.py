"""Service event, cancellation, and job summary schemas."""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from music2midi.exceptions import JobCancelledError
from music2midi.schemas.ir import LicensePolicy
from music2midi.schemas.report import TranscriptionReport

StageName = Literal[
    "preprocess",
    "structure",
    "separate",
    "transcribe",
    "postprocess",
    "export",
    "completed",
    "failed",
    "cancelled",
]


class CancellationToken:
    """Thread-safe job cancellation token backed by threading.Event."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        """Request cancellation of the active job."""
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        """Return True if cancellation has been requested."""
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        """Raise JobCancelledError if cancellation was requested."""
        if self._event.is_set():
            raise JobCancelledError("Job cancelled by CancellationToken.")


class ProgressEvent(BaseModel):
    """Structured progress update emitted by the pipeline."""

    job_id: str
    stage: StageName
    progress: float = Field(ge=0.0, le=1.0)
    stage_progress: float = Field(ge=0.0, le=1.0)
    message: str
    elapsed_sec: float = Field(ge=0.0)


class JobArtifacts(BaseModel):
    """Paths to all output and cached artifacts for a job."""

    job_id: str
    midi_path: Path
    split_midi_paths: dict[str, Path] = Field(default_factory=dict)
    stem_paths: dict[str, Path] = Field(default_factory=dict)
    audit_wav_path: Path | None = None
    ab_mix_wav_path: Path | None = None
    pianoroll_json_path: Path | None = None
    pianoroll_png_path: Path | None = None
    report_json_path: Path
    intermediates_dir: Path | None = None


class JobSummary(BaseModel):
    """Summary metadata for a cached or running job."""

    job_id: str
    source_audio_name: str
    audio_sha256: str
    preset: str
    license_policy: LicensePolicy
    status: Literal["running", "completed", "failed", "cancelled"]
    created_at: datetime
    cache_size_bytes: int = Field(ge=0)


class TranscriptionResult(BaseModel):
    """Return value of TranscriptionService.transcribe and refine."""

    job_id: str
    artifacts: JobArtifacts
    report: TranscriptionReport
