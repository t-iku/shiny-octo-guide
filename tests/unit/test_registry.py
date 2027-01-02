"""Unit tests for config presets, ModelRegistry license policy, downloader, and upstream hash."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from unittest.mock import patch

import pytest

from music2midi.config import VALID_PRESETS, PipelineConfig
from music2midi.exceptions import (
    ConfigurationError,
    LicensePolicyViolationError,
    ModelLoadError,
)
from music2midi.registry import ModelRegistry, compute_upstream_hash


def test_all_presets_load_commercial_safe_by_default() -> None:
    for preset in VALID_PRESETS:
        cfg = PipelineConfig.from_preset(preset)
        assert cfg.license_policy == "commercial_safe"
        plan = ModelRegistry.from_default().resolve_plan(cfg)
        for audit in plan.audits():
            assert audit.commercial_safe is True


def test_solo_preset_underscore_normalization_and_unknown_error() -> None:
    cfg = PipelineConfig.from_preset("solo_piano")
    assert cfg.preset == "solo-piano"
    assert cfg.separation.enabled is False
    assert cfg.transcription.tracks == ["piano"]

    with pytest.raises(ConfigurationError):
        PipelineConfig.from_preset("nonexistent-preset")


def test_yaml_config_loading(tmp_path: Path) -> None:
    cfg_path = tmp_path / "custom.yaml"
    cfg_path.write_text(
        "preset: fast\nlicense_policy: all\npostprocessing:\n  quantize_strength: 0.9\n",
        encoding="utf-8",
    )
    cfg = PipelineConfig.from_yaml(cfg_path, overrides={"postprocessing": {"scale_snap": "soft"}})
    assert cfg.preset == "fast"
    assert cfg.license_policy == "all"
    assert cfg.postprocessing.quantize_strength == 0.9
    assert cfg.postprocessing.scale_snap == "soft"


def test_commercial_safe_fallback_and_strict_commercial_violation() -> None:
    reg = ModelRegistry.from_default()

    # commercial_safe blocks non-commercial/unspecified weights and falls back automatically.
    resolved_sep = reg.resolve_model("separation", "bs_roformer_6s", "commercial_safe")
    assert resolved_sep.spec.model_id == "htdemucs_6s"
    assert resolved_sep.audit.commercial_safe is True
    assert resolved_sep.audit.fallback_reason is not None

    resolved_voc = reg.resolve_model("vocals", "rosvot", "commercial_safe")
    assert resolved_voc.spec.model_id == "basic_pitch_vocal"
    assert resolved_voc.audit.fallback_reason is not None

    resolved_drm = reg.resolve_model("drums", "larsnet_onset", "commercial_safe")
    assert resolved_drm.spec.model_id == "spectral_drum"

    resolved_other = reg.resolve_model("other", "yourmt3_plus", "commercial_safe")
    assert resolved_other.spec.model_id == "basic_pitch"

    resolved_derev = reg.resolve_model("dereverb", "uvr_dereverb", "commercial_safe")
    assert resolved_derev.spec.model_id == "none"

    # strict_commercial must raise LicensePolicyViolationError.
    for role, model_id in (
        ("separation", "bs_roformer_6s"),
        ("separation_vocal_first", "mel_band_roformer"),
        ("dereverb", "uvr_dereverb"),
        ("vocals", "rosvot"),
        ("drums", "larsnet_onset"),
        ("other", "yourmt3_plus"),
    ):
        with pytest.raises(LicensePolicyViolationError):
            reg.resolve_model(role, model_id, "strict_commercial")

    # all allows Phase 1 non-commercial RoFormer models directly.
    roformer_all = reg.resolve_model("separation", "bs_roformer_6s", "all")
    assert roformer_all.spec.model_id == "bs_roformer_6s"
    assert roformer_all.audit.commercial_safe is False

    # balanced / ultra under policy='all' pick RoFormer defaults.
    ultra_all = PipelineConfig.from_preset("ultra", license_policy="all")
    assert ultra_all.separation.vocal_first_model == "mel_band_roformer"
    assert ultra_all.separation.stem_model == "bs_roformer_6s"
    assert ultra_all.separation.de_reverb_stems == ["vocals", "piano"]


def test_upstream_hash_excludes_postprocess_and_output() -> None:
    reg = ModelRegistry.from_default()
    cfg_a = PipelineConfig.from_preset("balanced")
    cfg_b = cfg_a.model_copy(
        update={
            "postprocessing": cfg_a.postprocessing.model_copy(
                update={"quantize_strength": 0.95, "harmonic_suppression": False}
            ),
            "output": cfg_a.output.model_copy(
                update={"split_tracks": True, "render_audit_wav": True}
            ),
        }
    )
    cfg_c = cfg_a.model_copy(
        update={"separation": cfg_a.separation.model_copy(update={"stem_model": "htdemucs"})}
    )
    h_a = compute_upstream_hash(cfg_a, reg.resolve_plan(cfg_a))
    h_b = compute_upstream_hash(cfg_b, reg.resolve_plan(cfg_b))
    h_c = compute_upstream_hash(cfg_c, reg.resolve_plan(cfg_c))
    assert h_a == h_b
    assert h_a != h_c


def test_upstream_hash_changes_on_code_or_algo_version_bump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import music2midi.registry as reg_mod

    reg = ModelRegistry.from_default()
    cfg = PipelineConfig.from_preset("balanced")
    plan = reg.resolve_plan(cfg)
    h_base = compute_upstream_hash(cfg, plan)

    monkeypatch.setattr(reg_mod, "__version__", "9.9.9")
    h_pkg = compute_upstream_hash(cfg, plan)
    assert h_pkg != h_base

    monkeypatch.undo()
    bumped_algos = dict(reg_mod.STAGE_ALGO_VERSIONS)
    bumped_algos["structure"] = bumped_algos["structure"] + 1
    monkeypatch.setattr(reg_mod, "STAGE_ALGO_VERSIONS", bumped_algos)
    h_algo = compute_upstream_hash(cfg, plan)
    assert h_algo != h_base


def test_download_weights_mirror_and_sha256_verification(tmp_path: Path) -> None:
    payload = b"valid-model-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    yaml_path = tmp_path / "models.yaml"
    yaml_path.write_text(
        f"""
models:
  dummy:
    role: poly
    version: "1.0"
    code_license: MIT
    weights_license: MIT
    commercial_safe: true
    urls:
      - "https://broken.example/model.bin"
      - "https://mirror.example/model.bin"
    sha256: "{digest}"
    filename: "model.bin"
    phase: 1
""",
        encoding="utf-8",
    )
    reg = ModelRegistry.from_yaml(yaml_path)

    class _FakeResp(io.BytesIO):
        status = 200

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    def _fake_open(req: object, timeout: float = 60.0) -> _FakeResp:
        url = req.full_url  # type: ignore[attr-defined]
        if "broken" in url:
            raise OSError("404 Not Found")
        return _FakeResp(payload)

    with patch("urllib.request.urlopen", side_effect=_fake_open):
        dest = reg.download_weights("dummy", model_dir=tmp_path / "cache")
    assert dest is not None and dest.read_bytes() == payload

    # Verify checksum mismatch rejects and cleans .part file.
    bad_dir = tmp_path / "bad_cache"

    def _fake_bad(req: object, timeout: float = 60.0) -> _FakeResp:
        return _FakeResp(b"corrupted-bytes")

    with patch("urllib.request.urlopen", side_effect=_fake_bad):
        with pytest.raises(ModelLoadError):
            reg.download_weights("dummy", model_dir=bad_dir)
    assert not list(bad_dir.rglob("*.part"))
