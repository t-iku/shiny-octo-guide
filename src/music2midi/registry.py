"""Model registry, license policy resolver, checksum-verified downloader, and upstream hash."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.request
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from music2midi._version import __version__
from music2midi.config import PipelineConfig, _load_yaml_resource
from music2midi.exceptions import (
    ConfigurationError,
    LicensePolicyViolationError,
    ModelLoadError,
)
from music2midi.schemas.ir import LicensePolicy
from music2midi.schemas.report import ModelLicenseAudit

logger = logging.getLogger(__name__)

# Increment the corresponding stage number whenever Stage 1-4 algorithms change
# in a way that affects cached IR outputs (structure.json, stems, raw_transcription).
STAGE_ALGO_VERSIONS: dict[str, int] = {
    "preprocess": 1,
    "structure": 2,
    "separate": 1,
    "transcribe": 2,
}


class ModelSpec(BaseModel):
    """Metadata and license declaration for a registered model."""

    model_id: str
    role: str
    version: str = "1.0.0"
    code_license: str
    weights_license: str
    commercial_safe: bool
    license_notes: str = ""
    fallback_model_id: str | None = None
    urls: list[str] = Field(default_factory=list)
    sha256: str | None = None
    filename: str | None = None
    phase: int = 1


class ResolvedModel(BaseModel):
    """Single resolved model choice with license audit metadata."""

    role: str
    requested_model_id: str
    spec: ModelSpec
    audit: ModelLicenseAudit


class ResolvedPlan(BaseModel):
    """Resolved model plan for all pipeline stages."""

    license_policy: LicensePolicy
    models: dict[str, ResolvedModel]

    def audits(self) -> list[ModelLicenseAudit]:
        """Return ordered license audit entries for report.json."""
        return [self.models[key].audit for key in sorted(self.models)]


def get_default_model_dir(explicit: Path | None = None) -> Path:
    """Resolve model cache directory from config, env var, or home default."""
    if explicit is not None:
        return explicit.expanduser().resolve()
    env_val = os.environ.get("MUSIC2MIDI_MODEL_DIR")
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (Path.home() / ".cache" / "music2midi" / "models").resolve()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    """Loads models.yaml and enforces license policies prior to download or loading."""

    def __init__(self, models: dict[str, ModelSpec]) -> None:
        self._models = dict(models)

    @classmethod
    def from_default(cls) -> ModelRegistry:
        """Load registry from repository configs/models.yaml or bundled copy."""
        data = _load_yaml_resource("models.yaml")
        return cls._from_mapping(data)

    @classmethod
    def from_yaml(cls, path: Path) -> ModelRegistry:
        """Load registry from an explicit YAML file."""
        if not path.is_file():
            raise ConfigurationError(f"Registry YAML not found: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigurationError(f"Registry YAML must be a mapping: {path}")
        return cls._from_mapping(raw)

    @classmethod
    def _from_mapping(cls, data: dict[str, Any]) -> ModelRegistry:
        entries = data.get("models", {})
        if not isinstance(entries, dict):
            raise ConfigurationError("models.yaml must contain a 'models' mapping.")
        parsed: dict[str, ModelSpec] = {}
        for model_id, body in entries.items():
            if not isinstance(body, dict):
                raise ConfigurationError(f"Invalid model entry for '{model_id}'.")
            parsed[model_id] = ModelSpec(model_id=model_id, **body)
        return cls(parsed)

    def list_models(self) -> list[ModelSpec]:
        """Return all registered models sorted by role and ID."""
        return sorted(self._models.values(), key=lambda m: (m.role, m.model_id))

    def get(self, model_id: str) -> ModelSpec:
        """Fetch a registered ModelSpec or raise ConfigurationError."""
        spec = self._models.get(model_id)
        if spec is None:
            raise ConfigurationError(f"Unknown model_id '{model_id}' in registry.")
        return spec

    def resolve_model(
        self,
        role: str,
        requested_model_id: str,
        license_policy: LicensePolicy = "commercial_safe",
        allow_phase2_plugins: bool = False,
    ) -> ResolvedModel:
        """Resolve a model respecting license policy and Phase 2 availability."""
        requested = self.get(requested_model_id)
        current = requested
        reasons: list[str] = []
        visited: set[str] = set()

        while True:
            if current.model_id in visited:
                raise ConfigurationError(
                    f"Circular fallback chain detected involving '{current.model_id}'."
                )
            visited.add(current.model_id)

            needs_license_fallback = not current.commercial_safe
            if needs_license_fallback and license_policy == "strict_commercial":
                raise LicensePolicyViolationError(
                    f"Model '{current.model_id}' (role={role}) is not commercial-safe "
                    f"(code={current.code_license}, weights={current.weights_license}) "
                    "and license_policy='strict_commercial'."
                )

            if needs_license_fallback and license_policy == "commercial_safe":
                if current.fallback_model_id is None:
                    raise LicensePolicyViolationError(
                        f"Model '{current.model_id}' is not commercial-safe and has no fallback."
                    )
                reasons.append(
                    f"license_policy=commercial_safe blocked '{current.model_id}' "
                    f"({current.weights_license})"
                )
                current = self.get(current.fallback_model_id)
                continue

            if current.phase > 1 and not allow_phase2_plugins:
                if current.fallback_model_id is None:
                    raise ModelLoadError(
                        f"Phase {current.phase} plugin '{current.model_id}' is unavailable "
                        "and has no fallback."
                    )
                reasons.append(
                    f"Phase {current.phase} plugin '{current.model_id}' not installed; "
                    f"falling back to '{current.fallback_model_id}'"
                )
                current = self.get(current.fallback_model_id)
                continue

            break

        audit = ModelLicenseAudit(
            role=role,
            requested_model_id=requested.model_id,
            resolved_model_id=current.model_id,
            fallback_reason="; ".join(reasons) if reasons else None,
            code_license=current.code_license,
            weights_license=current.weights_license,
            commercial_safe=current.commercial_safe,
            license_notes=current.license_notes,
        )
        return ResolvedModel(
            role=role, requested_model_id=requested.model_id, spec=current, audit=audit
        )

    def resolve_plan(self, config: PipelineConfig) -> ResolvedPlan:
        """Resolve all models required by the given PipelineConfig."""
        models: dict[str, ResolvedModel] = {}
        policy = config.license_policy

        models["beat"] = self.resolve_model("beat", config.structure.beat_model, policy)

        if config.separation.enabled:
            if config.separation.cascade_vocal_first:
                models["separation_vocal_first"] = self.resolve_model(
                    "separation_vocal_first",
                    config.separation.vocal_first_model,
                    policy,
                )
            models["separation"] = self.resolve_model(
                "separation",
                config.separation.stem_model,
                policy,
            )
            if config.separation.de_reverb_stems:
                models["dereverb"] = self.resolve_model("dereverb", "uvr_dereverb", policy)

        for track in config.transcription.tracks:
            default_id = {
                "piano": "transkun_v2",
                "vocals": "basic_pitch_vocal",
                "drums": "spectral_drum",
                "bass": "basic_pitch_bass",
                "guitar": "basic_pitch",
                "other": "basic_pitch",
            }[track]
            req_id = config.transcription.models.get(track, default_id)
            models[f"transcribe:{track}"] = self.resolve_model(
                f"transcribe:{track}", req_id, policy
            )

        return ResolvedPlan(license_policy=policy, models=models)

    def download_weights(
        self,
        model_id: str,
        license_policy: LicensePolicy = "commercial_safe",
        model_dir: Path | None = None,
        timeout_sec: float = 60.0,
    ) -> Path | None:
        """Download and SHA-256 verify model weights after enforcing license policy."""
        resolved = self.resolve_model(
            role=self.get(model_id).role,
            requested_model_id=model_id,
            license_policy=license_policy,
        )
        spec = resolved.spec
        if not spec.urls:
            logger.info("Model '%s' has no direct download URLs; skipping fetch.", spec.model_id)
            return None

        base_dir = get_default_model_dir(model_dir)
        target_dir = base_dir / spec.model_id
        target_dir.mkdir(parents=True, exist_ok=True)
        filename = (
            spec.filename or Path(spec.urls[0].split("?", 1)[0]).name or f"{spec.model_id}.bin"
        )
        dest = target_dir / filename

        if dest.is_file():
            if spec.sha256 is None or _sha256_file(dest).lower() == spec.sha256.lower():
                return dest
            logger.warning("Cached weight checksum mismatch for %s; re-downloading.", dest)
            dest.unlink()

        part = dest.with_suffix(dest.suffix + ".part")
        errors: list[str] = []
        for url in spec.urls:
            try:
                logger.info("Downloading '%s' from %s", spec.model_id, url)
                req = urllib.request.Request(
                    url, headers={"User-Agent": f"music2midi/{__version__}"}
                )
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    if getattr(resp, "status", 200) >= 400:
                        raise ModelLoadError(f"HTTP {resp.status} for {url}")
                    with part.open("wb") as out:
                        for chunk in iter(lambda: resp.read(1024 * 1024), b""):
                            out.write(chunk)

                if spec.sha256 is not None:
                    actual = _sha256_file(part).lower()
                    expected = spec.sha256.lower()
                    if actual != expected:
                        part.unlink(missing_ok=True)
                        raise ModelLoadError(
                            f"SHA-256 mismatch for '{spec.model_id}' from {url}: "
                            f"expected {expected}, got {actual}"
                        )
                part.replace(dest)
                return dest
            except Exception as exc:
                part.unlink(missing_ok=True)
                errors.append(f"{url}: {exc}")
                logger.warning("Failed downloading '%s' from %s: %s", spec.model_id, url, exc)

        raise ModelLoadError(
            f"All mirror URLs failed for model '{spec.model_id}': " + " | ".join(errors)
        )


def compute_upstream_hash(config: PipelineConfig, resolved_plan: ResolvedPlan) -> str:
    """Compute SHA-256 over Stage 1-4 config, code/algo versions, and resolved model versions.

    Excludes Stage 5 postprocessing and Stage 6 output settings so IR caches are
    reused whenever only quantization, filtering, or export flags change, while
    automatically invalidating stale caches when package or stage algorithm versions change.
    """
    payload = {
        "package_version": __version__,
        "algo_versions": dict(STAGE_ALGO_VERSIONS),
        "preset": config.preset,
        "license_policy": config.license_policy,
        "preprocessing": config.preprocessing.model_dump(mode="json"),
        "structure": {
            "beat_model": config.structure.beat_model,
            "tempo_change_threshold_bpm": config.structure.tempo_change_threshold_bpm,
        },
        "separation": config.separation.model_dump(mode="json"),
        "transcription": config.transcription.model_dump(mode="json"),
        "resolved_models": [
            {
                "role": k,
                "model_id": v.spec.model_id,
                "version": v.spec.version,
            }
            for k, v in sorted(resolved_plan.models.items())
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
