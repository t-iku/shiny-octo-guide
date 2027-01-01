"""Configuration models and preset loading for music2midi."""

from __future__ import annotations

from copy import deepcopy
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from music2midi.exceptions import ConfigurationError
from music2midi.schemas.ir import LicensePolicy, TempoMode, TrackKind

VALID_PRESETS: tuple[str, ...] = (
    "fast",
    "balanced",
    "ultra",
    "solo-piano",
    "solo-vocal",
    "solo-guitar",
    "solo-bass",
    "solo-drums",
    "solo-other",
)

ALL_TRACKS: tuple[TrackKind, ...] = ("vocals", "piano", "bass", "drums", "guitar", "other")


class PreprocessConfig(BaseModel):
    """Stage 1 preprocessing configuration."""

    target_sr: int = Field(default=44100, ge=8000, le=192000)
    normalize_lufs: float = -14.0
    true_peak_limit_db: float = -1.0
    tuning_correction: Literal["auto_shift", "passthrough"] = "auto_shift"
    tuning_threshold_cents: float = Field(default=15.0, ge=0.0, le=50.0)


class StructureConfig(BaseModel):
    """Stage 2 global musical structure configuration."""

    beat_model: Literal["beat_this", "librosa"] = "beat_this"
    tempo_mode: TempoMode = "piecewise"
    tempo_change_threshold_bpm: float = Field(default=1.5, ge=0.0)


class SeparationConfig(BaseModel):
    """Stage 3 source separation configuration."""

    enabled: bool = True
    cascade_vocal_first: bool = False
    vocal_first_model: str = "htdemucs_ft"
    stem_model: str = "htdemucs_6s"
    drum_sub_separation: bool = False
    de_reverb_stems: list[TrackKind] = Field(default_factory=list)
    min_stem_rms_db: float = -45.0
    min_voiced_ratio: float = Field(default=0.01, ge=0.0, le=1.0)


class TranscriptionConfig(BaseModel):
    """Stage 4 instrument-specialized transcription configuration."""

    tracks: list[TrackKind] = Field(default_factory=lambda: list(ALL_TRACKS))
    models: dict[str, str] = Field(
        default_factory=lambda: {
            "piano": "transkun_v2",
            "vocals": "basic_pitch_vocal",
            "drums": "spectral_drum",
            "bass": "basic_pitch_bass",
            "guitar": "basic_pitch",
            "other": "basic_pitch",
        }
    )
    vocal_pitch_bend: bool = True
    guitar_pitch_bend: bool = True
    chunk_window_sec: float = Field(default=25.0, gt=2.0)
    chunk_overlap_sec: float = Field(default=4.0, ge=0.0)


class TheoryConfig(BaseModel):
    """Optional music-theoretic post-processing configuration (Steps 1-3)."""

    # Step 1: Hybrid Viterbi harmony, local key, voice-leading pitch snap & chord-boundary trim
    step1_harmony: bool = False
    harmony_viterbi_smooth: bool = True
    local_key_window_bars: int = Field(default=4, ge=1, le=32)
    protect_confidence_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    snap_confidence_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    drop_dissonant_ghosts: bool = True
    chord_boundary_trim: bool = True
    chord_boundary_pedal_reset: bool = True

    # Step 2: Instrument idiom & physical playing constraints
    step2_idiom: bool = False
    guitar_max_polyphony: int = Field(default=6, ge=1, le=12)
    guitar_max_fret_span: int = Field(default=5, ge=3, le=12)
    drums_four_limb_limit: bool = True
    melodic_leap_smoothing: bool = True

    # Step 3: Ensemble sync, metrical hierarchy groove quantize & musical duration normalization
    step3_groove: bool = False
    kick_bass_lock_ms: float = Field(default=30.0, ge=0.0, le=80.0)
    metrical_hierarchy_quantize: bool = True
    preserve_swing: bool = True
    normalize_note_durations: bool = True
    metrical_velocity_smoothing: bool = True

    @property
    def any_enabled(self) -> bool:
        """Return True if at least one music-theory refinement step is active."""
        return self.step1_harmony or self.step2_idiom or self.step3_groove

    @property
    def enabled_step_names(self) -> list[str]:
        """Return ordered identifiers of enabled music-theory steps."""
        names: list[str] = []
        if self.step1_harmony:
            names.append("step1_harmony")
        if self.step2_idiom:
            names.append("step2_idiom")
        if self.step3_groove:
            names.append("step3_groove")
        return names


def parse_theory_steps_spec(raw: str) -> dict[str, bool]:
    """Parse CLI/config theory step selector (e.g. 'all', 'none', '1,2', 'step1,step3')."""
    cleaned = raw.strip().lower()
    if not cleaned or cleaned in ("none", "off", "false", "0"):
        return {"step1_harmony": False, "step2_idiom": False, "step3_groove": False}
    if cleaned == "all":
        return {"step1_harmony": True, "step2_idiom": True, "step3_groove": True}

    flags = {"step1_harmony": False, "step2_idiom": False, "step3_groove": False}
    token_map = {
        "1": "step1_harmony",
        "step1": "step1_harmony",
        "step1_harmony": "step1_harmony",
        "harmony": "step1_harmony",
        "2": "step2_idiom",
        "step2": "step2_idiom",
        "step2_idiom": "step2_idiom",
        "idiom": "step2_idiom",
        "3": "step3_groove",
        "step3": "step3_groove",
        "step3_groove": "step3_groove",
        "groove": "step3_groove",
    }
    for part in cleaned.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok not in token_map:
            raise ConfigurationError(
                f"Invalid theory step '{tok}'. Expected 'all', 'none', or comma-separated 1,2,3."
            )
        flags[token_map[tok]] = True
    return flags


class PostProcessConfig(BaseModel):
    """Stage 5 musical post-processing configuration."""

    quantize_strength: float = Field(default=0.5, ge=0.0, le=1.0)
    quantize_grid: Literal["auto", "16th", "32nd", "triplet"] = "auto"
    quantize_max_window_ratio: float = Field(default=0.40, ge=0.0, le=0.5)
    harmonic_suppression: bool = True
    recalibrate_velocity_from_audio: bool = True
    scale_snap: Literal["none", "soft"] = "none"
    poly_bend_policy: Literal["monophonic_only", "dominant_note", "off"] = "monophonic_only"
    min_note_duration_ms: dict[str, float] = Field(
        default_factory=lambda: {
            "piano": 35.0,
            "vocals": 60.0,
            "bass": 50.0,
            "guitar": 40.0,
            "other": 40.0,
        }
    )
    theory: TheoryConfig = Field(default_factory=TheoryConfig)


class OutputConfig(BaseModel):
    """Stage 6 output and audio audit configuration."""

    ppq: Literal[480, 960] = 480
    split_tracks: bool = False
    render_audit_wav: bool = False
    audit_mix_mode: Literal["stereo_split", "mix_50_50"] = "stereo_split"
    soundfont_path: Path | None = None
    export_pianoroll_json: bool = True
    export_pianoroll_png: bool = False
    export_intermediates: bool = False
    intermediates_dir: Path | None = None


class CacheConfig(BaseModel):
    """IR cache and model storage configuration."""

    enabled: bool = True
    stem_cache_format: Literal["flac", "wav"] = "flac"
    keep_preprocessed_wav: bool = False
    max_cache_size_gb: float = Field(default=10.0, gt=0.0)
    cache_dir: Path | None = None
    model_dir: Path | None = None


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = deepcopy(val)
    return result


def normalize_preset_name(preset: str) -> str:
    """Normalize preset name (e.g. 'solo_piano' -> 'solo-piano')."""
    normalized = preset.strip().lower().replace("_", "-")
    if normalized not in VALID_PRESETS:
        raise ConfigurationError(
            f"Unknown preset '{preset}'. Valid presets: {', '.join(VALID_PRESETS)}"
        )
    return normalized


def _find_repo_configs_dir() -> Path | None:
    cwd_cfg = Path.cwd() / "configs"
    if cwd_cfg.is_dir():
        return cwd_cfg
    module_root = Path(__file__).resolve().parents[2] / "configs"
    if module_root.is_dir():
        return module_root
    return None


def _load_yaml_resource(rel_path: str) -> dict[str, Any]:
    repo_dir = _find_repo_configs_dir()
    if repo_dir is not None:
        candidate = repo_dir / rel_path
        if candidate.is_file():
            data = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}

    bundled = resources.files("music2midi").joinpath("_bundled_configs", *rel_path.split("/"))
    if bundled.is_file():
        data = yaml.safe_load(bundled.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}

    raise ConfigurationError(f"Configuration file not found: {rel_path}")


class PipelineConfig(BaseModel):
    """Top-level pipeline configuration."""

    preset: str = "balanced"
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    license_policy: LicensePolicy = "commercial_safe"
    preprocessing: PreprocessConfig = Field(default_factory=PreprocessConfig)
    structure: StructureConfig = Field(default_factory=StructureConfig)
    separation: SeparationConfig = Field(default_factory=SeparationConfig)
    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    postprocessing: PostProcessConfig = Field(default_factory=PostProcessConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)

    @classmethod
    def from_preset(
        cls,
        preset: str = "balanced",
        license_policy: LicensePolicy = "commercial_safe",
        overrides: dict[str, Any] | None = None,
    ) -> PipelineConfig:
        """Load a named preset and apply optional overrides and policy-aware defaults."""
        norm = normalize_preset_name(preset)
        filename = f"presets/{norm.replace('-', '_')}.yaml"
        preset_data = _load_yaml_resource(filename)
        preset_data["preset"] = norm
        preset_data["license_policy"] = license_policy

        override_sep = (overrides or {}).get("separation", {})
        if license_policy == "all":
            if norm == "balanced" and "stem_model" not in override_sep:
                sep = preset_data.setdefault("separation", {})
                sep["stem_model"] = "bs_roformer_6s"
            elif norm == "ultra":
                sep = preset_data.setdefault("separation", {})
                if "vocal_first_model" not in override_sep:
                    sep["vocal_first_model"] = "mel_band_roformer"
                if "stem_model" not in override_sep:
                    sep["stem_model"] = "bs_roformer_6s"
                if "de_reverb_stems" not in override_sep:
                    sep["de_reverb_stems"] = ["vocals", "piano"]

        merged = _deep_merge(preset_data, overrides or {})
        return cls.model_validate(merged)

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        overrides: dict[str, Any] | None = None,
    ) -> PipelineConfig:
        """Load configuration from an explicit YAML file with optional overrides."""
        if not path.is_file():
            raise ConfigurationError(f"Config YAML not found: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ConfigurationError(f"Config YAML must be a mapping: {path}")
        merged = _deep_merge(raw, overrides or {})
        return cls.model_validate(merged)
