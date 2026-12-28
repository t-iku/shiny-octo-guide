"""Conversion report and model license audit schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field

from music2midi.schemas.ir import LicensePolicy


class ModelLicenseAudit(BaseModel):
    """License audit entry for a single resolved model role."""

    role: str
    requested_model_id: str
    resolved_model_id: str
    fallback_reason: str | None = None
    code_license: str
    weights_license: str
    commercial_safe: bool
    license_notes: str = ""


class TranscriptionReport(BaseModel):
    """Structured report written to report.json after conversion."""

    job_id: str
    preset: str
    license_policy: LicensePolicy
    duration_sec: float
    median_bpm: float
    estimated_key: str
    tuning_offset_cents: float
    stage_timings_sec: dict[str, float]
    track_note_counts: dict[str, int]
    models_audit: list[ModelLicenseAudit]
    warnings: list[str] = Field(default_factory=list)
    out_of_scale_ratio: dict[str, float] = Field(default_factory=dict)
    theory_applied_steps: list[str] = Field(default_factory=list)
    theory_stats: dict[str, int] = Field(default_factory=dict)
