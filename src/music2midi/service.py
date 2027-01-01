"""Web UI-ready TranscriptionService facade."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from music2midi.cache import JobCacheStore
from music2midi.config import PipelineConfig, PostProcessConfig
from music2midi.pipeline import Pipeline
from music2midi.schemas.events import (
    CancellationToken,
    JobArtifacts,
    JobSummary,
    ProgressEvent,
    TranscriptionResult,
)
from music2midi.schemas.ir import TempoMode
from music2midi.schemas.pianoroll import PianoRollPayload


class TranscriptionService:
    """Unified Python API used by CLI, Colab notebooks, and future Web UI."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        pipeline: Pipeline | None = None,
    ) -> None:
        self._default_cache_dir = cache_dir
        self._pipeline = pipeline or Pipeline()

    def _cache(self, explicit_dir: Path | None = None) -> JobCacheStore:
        return JobCacheStore(explicit_dir or self._default_cache_dir)

    def transcribe(
        self,
        audio_path: Path,
        output_midi: Path,
        config: PipelineConfig | None = None,
        on_progress: Callable[[ProgressEvent], None] | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> TranscriptionResult:
        """Convert an audio file into a synchronized multi-track MIDI file."""
        cfg = config or PipelineConfig.from_preset("balanced", license_policy="commercial_safe")
        cache = self._cache(cfg.cache.cache_dir)
        return self._pipeline.run(
            audio_path=Path(audio_path),
            output_midi=Path(output_midi),
            config=cfg,
            cache=cache,
            on_progress=on_progress,
            cancel_token=cancel_token,
        )

    def refine(
        self,
        job_id_or_audio: str | Path,
        output_midi: Path,
        postprocess_config: PostProcessConfig | None = None,
        enabled_tracks: list[str] | None = None,
        tempo_mode: TempoMode | None = None,
        render_audit: bool = False,
        export_intermediates: bool = False,
        intermediates_dir: Path | None = None,
    ) -> TranscriptionResult:
        """Regenerate MIDI in < 1s from cached IR without rerunning ML models."""
        cache = self._cache()
        return self._pipeline.refine(
            job_id_or_audio=job_id_or_audio,
            output_midi=Path(output_midi),
            cache=cache,
            postprocess_config=postprocess_config,
            enabled_tracks=enabled_tracks,
            tempo_mode=tempo_mode,
            render_audit=render_audit,
            export_intermediates=export_intermediates,
            intermediates_dir=intermediates_dir,
        )

    def get_job(self, job_id: str) -> JobSummary:
        """Return JobSummary metadata for a cached job."""
        return self._cache().get_summary(job_id)

    def get_job_artifacts(self, job_id: str) -> JobArtifacts:
        """Return JobArtifacts paths for a completed job."""
        return self._cache().load_artifacts(job_id)

    def get_pianoroll_payload(self, job_id: str) -> PianoRollPayload:
        """Return PianoRollPayload JSON schema for Web UI rendering."""
        return self._cache().load_pianoroll(job_id)

    def list_jobs(self) -> list[JobSummary]:
        """List all cached jobs ordered newest first."""
        return self._cache().list_jobs()

    def delete_job(self, job_id: str) -> None:
        """Delete a cached job directory and remove it from the index."""
        self._cache().delete_job(job_id)
