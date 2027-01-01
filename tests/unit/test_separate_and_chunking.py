"""Unit tests for Stage 3 separation gating/cascade and Stage 4 chunking/model helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from music2midi.config import SeparationConfig
from music2midi.registry import ModelRegistry
from music2midi.schemas.ir import ControlEvent, NoteEvent, PitchBendPoint, TrackKind
from music2midi.stages.separate import BaseSeparator, evaluate_stem_activity, separate_audio
from music2midi.stages.transcribe.base import (
    BaseTranscriber,
    TranscriptionOutput,
    stitch_chunk_outputs,
    transcribe_track_with_fallback,
)
from music2midi.stages.transcribe.bass import correct_bass_octaves, monophonize_notes
from music2midi.stages.transcribe.piano import convert_transkun_events
from music2midi.stages.transcribe.vocal import attach_f0_pitch_bends, segment_notes_from_pyin


class _DummyCascadeSeparator(BaseSeparator):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def separate(
        self, stereo: np.ndarray, sr: int, model_id: str, device: str
    ) -> dict[TrackKind, np.ndarray]:
        self.calls.append(model_id)
        zeros = np.zeros_like(stereo)
        if model_id == "htdemucs_ft":
            return {"vocals": stereo * 0.6, "drums": zeros, "bass": zeros, "other": stereo * 0.4}
        # Pass 2 returns a dummy residual vocals stem that MUST be discarded!
        return {
            "vocals": np.full_like(stereo, 0.99),
            "piano": stereo * 0.2,
            "drums": zeros,
            "bass": zeros,
            "guitar": zeros,
            "other": zeros,
        }


def test_ultra_cascade_discards_pass2_residual_vocals_and_inactive_stems() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr
    tone = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([tone, tone], axis=1)

    sep = _DummyCascadeSeparator()
    cfg = SeparationConfig(
        enabled=True,
        cascade_vocal_first=True,
        vocal_first_model="htdemucs_ft",
        stem_model="htdemucs_6s",
    )
    from music2midi.config import PipelineConfig

    pipe_cfg = PipelineConfig.from_preset("ultra", license_policy="commercial_safe")
    plan = ModelRegistry.from_default().resolve_plan(pipe_cfg)
    res = separate_audio(
        stereo=stereo,
        sr=sr,
        config=cfg,
        tracks=["vocals", "piano", "bass", "drums", "guitar", "other"],
        resolved_plan=plan,
        separator_override=sep,
    )
    assert sep.calls == ["htdemucs_ft", "htdemucs_6s"]
    # Pass 1 vocals retained (0.6x tone), NOT Pass 2 residual 0.99 DC!
    assert np.allclose(res.stems["vocals"].audio, stereo * 0.6, atol=1e-5)
    assert res.stems["vocals"].active is True
    assert res.stems["piano"].active is True
    assert res.stems["drums"].active is False
    assert res.stems["bass"].active is False

    active, level_db, ratio = evaluate_stem_activity(np.zeros((sr, 2), dtype=np.float32), sr)
    assert active is False and level_db < -80.0 and ratio == 0.0


def test_sliding_window_stitching_and_cc64_reconciliation() -> None:
    n_chunk0 = NoteEvent(
        pitch=60,
        onset_sec=8.0,
        offset_sec=10.5,
        velocity=90,
        confidence=0.8,
        instrument="piano",
        gm_program=0,
        pitch_bends=[PitchBendPoint(rel_time_sec=0.5, cents=10.0)],
        source_model="test",
    )
    n_chunk1 = NoteEvent(
        pitch=60,
        onset_sec=10.0,
        offset_sec=12.0,
        velocity=90,
        confidence=0.9,
        instrument="piano",
        gm_program=0,
        pitch_bends=[PitchBendPoint(rel_time_sec=0.5, cents=20.0)],
        source_model="test",
    )
    c_chunk0 = [ControlEvent(time_sec=7.0, cc_number=64, value=127)]
    c_chunk1 = [ControlEvent(time_sec=11.0, cc_number=64, value=0)]

    # Chunk 0: [0, 12], Chunk 1: [8, 20] -> t_mid = 10.0
    notes, controls = stitch_chunk_outputs(
        [
            (0.0, 12.0, [n_chunk0], c_chunk0),
            (8.0, 20.0, [n_chunk1], c_chunk1),
        ],
        is_drum=False,
    )
    assert len(notes) == 1
    assert notes[0].onset_sec == 8.0
    assert notes[0].offset_sec == 12.0
    assert len(notes[0].pitch_bends) == 2
    assert controls[0].value == 127 and controls[1].value == 0


class _FailingTranscriber(BaseTranscriber):
    model_id = "failing"

    def transcribe_chunk(
        self, audio: np.ndarray, sr: int, track_name: TrackKind, device: str = "cpu"
    ) -> TranscriptionOutput:
        raise RuntimeError("boom")


class _OkTranscriber(BaseTranscriber):
    model_id = "fallback_ok"

    def transcribe_chunk(
        self, audio: np.ndarray, sr: int, track_name: TrackKind, device: str = "cpu"
    ) -> TranscriptionOutput:
        return TranscriptionOutput(notes=[], source_model=self.model_id)


def test_transcribe_fallback_and_helpers() -> None:
    ir, _, warnings = transcribe_track_with_fallback(
        primary=_FailingTranscriber(),
        fallback=_OkTranscriber(),
        audio=np.zeros((1024, 2), dtype=np.float32),
        sr=44100,
        track_name="piano",
        stem_rms_db=-20.0,
        voiced_ratio=0.5,
    )
    assert ir.fallback_used is True
    assert ir.source_model == "fallback_ok"
    assert warnings

    # Transkun conversion (note + CC64)
    raw = [
        SimpleNamespace(pitch=60, start=0.1, end=0.6, velocity=85),
        SimpleNamespace(pitch=-64, start=0.1, end=0.8, velocity=127),
    ]
    notes, ccs = convert_transkun_events(raw)
    assert len(notes) == 1 and notes[0].pitch == 60
    assert len(ccs) == 2 and ccs[0].cc_number == 64 and ccs[0].value == 127 and ccs[1].value == 0

    # Bass CQT octave-down correction (synthesize E2=82.4Hz fundamental, pretend detected E3=52)
    sr = 22050
    t = np.arange(sr, dtype=np.float32) / sr
    e2_hz = 440.0 * (2.0 ** ((40 - 69) / 12.0))
    bass_sig = (
        0.7 * np.sin(2.0 * np.pi * e2_hz * t) + 0.3 * np.sin(2.0 * np.pi * (2 * e2_hz) * t)
    ).astype(np.float32)
    wrong_note = NoteEvent(
        pitch=52,
        onset_sec=0.1,
        offset_sec=0.8,
        velocity=90,
        confidence=0.8,
        instrument="bass",
        gm_program=33,
        source_model="basic_pitch_bass",
    )
    fixed = correct_bass_octaves([wrong_note], bass_sig, sr, energy_ratio_threshold=0.35)
    assert fixed[0].pitch == 40

    # Monophonize overlaps
    mono = monophonize_notes(
        [
            wrong_note.model_copy(update={"onset_sec": 0.0, "offset_sec": 1.0, "pitch": 40}),
            wrong_note.model_copy(update={"onset_sec": 0.5, "offset_sec": 1.2, "pitch": 43}),
        ]
    )
    assert len(mono) == 2 and mono[0].offset_sec == 0.5

    # Vocal pyin segmentation + pitch bends
    times = np.linspace(0.0, 1.0, 101, dtype=np.float32)
    f0 = 440.0 * (2.0 ** ((0.25 * np.sin(2.0 * np.pi * 5.0 * times)) / 12.0))
    vp = np.ones_like(times) * 0.9
    seg = segment_notes_from_pyin(times, f0.astype(np.float32), vp)
    assert len(seg) == 1 and seg[0].pitch == 69
    bent = attach_f0_pitch_bends(seg, times, f0.astype(np.float32), vp)
    assert len(bent[0].pitch_bends) > 0


def _selective_import_module(overrides: dict[str, object]) -> object:
    import importlib as _real_importlib

    real_import = _real_importlib.import_module

    def _fake(name: str, package: str | None = None) -> object:
        if name in overrides:
            return overrides[name]
        return real_import(name, package)

    return _fake


def _make_tone(sr: int = 22050, dur: float = 0.5, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    mono = 0.3 * np.sin(2.0 * np.pi * freq * t)
    return np.stack([mono, mono], axis=1)


def test_pass2_roformer_failure_falls_back_to_htdemucs_6s() -> None:
    from unittest.mock import patch

    from music2midi.config import PipelineConfig
    from music2midi.stages.separate import (
        AudioSeparatorAdapter,
        HTDemucsSeparator,
        SpectralFallbackSeparator,
    )

    sr = 22050
    stereo = _make_tone(sr=sr)
    pipe_cfg = PipelineConfig.from_preset("ultra", license_policy="all")
    plan = ModelRegistry.from_default().resolve_plan(pipe_cfg)
    ht_calls: list[str] = []

    def _fake_roformer(
        self: AudioSeparatorAdapter, audio: np.ndarray, sample_rate: int, model_id: str, device: str
    ) -> dict[TrackKind, np.ndarray]:
        if model_id == "mel_band_roformer":
            return {"vocals": audio * 0.4, "other": audio * 0.6}
        raise ValueError("Model file BS-Roformer-SW.ckpt not found in supported model files")

    def _fake_htdemucs(
        self: HTDemucsSeparator, audio: np.ndarray, sample_rate: int, model_id: str, device: str
    ) -> dict[TrackKind, np.ndarray]:
        ht_calls.append(model_id)
        return {
            "vocals": audio * 0.1,
            "drums": audio * 0.2,
            "bass": audio * 0.2,
            "piano": audio * 0.25,
            "guitar": audio * 0.15,
            "other": audio * 0.1,
        }

    def _fail_spectral(*args: object, **kwargs: object) -> dict[TrackKind, np.ndarray]:
        raise AssertionError("SpectralFallbackSeparator should not be called when HTDemucs works")

    with (
        patch(
            "music2midi.stages.separate.importlib.import_module",
            side_effect=_selective_import_module({"audio_separator.separator": object()}),
        ),
        patch.object(AudioSeparatorAdapter, "separate", _fake_roformer),
        patch.object(AudioSeparatorAdapter, "dereverb", lambda self, a, s, d: a),
        patch.object(HTDemucsSeparator, "separate", _fake_htdemucs),
        patch.object(SpectralFallbackSeparator, "separate", _fail_spectral),
    ):
        res = separate_audio(
            stereo=stereo,
            sr=sr,
            config=pipe_cfg.separation,
            tracks=["vocals", "piano", "bass", "drums", "guitar", "other"],
            resolved_plan=plan,
        )

    assert ht_calls == ["htdemucs_6s"]
    assert res.stems["piano"].active is True
    assert res.stems["guitar"].active is True
    assert res.runtime_fallbacks["separation"][0] == "htdemucs_6s"
    assert any("bs_roformer_6s" in w and "htdemucs_6s" in w for w in res.warnings)


def test_roformer_and_htdemucs_failure_falls_back_to_spectral_with_both_reasons() -> None:
    from unittest.mock import patch

    from music2midi.config import PipelineConfig
    from music2midi.stages.separate import AudioSeparatorAdapter, HTDemucsSeparator

    sr = 22050
    stereo = _make_tone(sr=sr)
    pipe_cfg = PipelineConfig.from_preset(
        "balanced",
        license_policy="all",
        overrides={"separation": {"de_reverb_stems": []}},
    )
    plan = ModelRegistry.from_default().resolve_plan(pipe_cfg)

    def _fail_roformer(
        self: AudioSeparatorAdapter, audio: np.ndarray, sample_rate: int, model_id: str, device: str
    ) -> dict[TrackKind, np.ndarray]:
        raise RuntimeError("roformer_missing_ckpt")

    def _fail_htdemucs(
        self: HTDemucsSeparator, audio: np.ndarray, sample_rate: int, model_id: str, device: str
    ) -> dict[TrackKind, np.ndarray]:
        raise RuntimeError("htdemucs_boom")

    with (
        patch(
            "music2midi.stages.separate.importlib.import_module",
            side_effect=_selective_import_module({"audio_separator.separator": object()}),
        ),
        patch.object(AudioSeparatorAdapter, "separate", _fail_roformer),
        patch.object(HTDemucsSeparator, "separate", _fail_htdemucs),
    ):
        res = separate_audio(
            stereo=stereo,
            sr=sr,
            config=pipe_cfg.separation,
            tracks=["vocals", "piano", "bass", "drums", "guitar", "other"],
            resolved_plan=plan,
        )

    assert res.runtime_fallbacks["separation"][0] == "spectral_fallback"
    assert any("roformer_missing_ckpt" in w and "htdemucs_boom" in w for w in res.warnings)


def test_dereverb_skips_inactive_stems_and_runs_active_stems() -> None:
    from unittest.mock import patch

    from music2midi.config import PipelineConfig
    from music2midi.stages.separate import AudioSeparatorAdapter

    sr = 22050
    stereo = _make_tone(sr=sr)
    pipe_cfg = PipelineConfig.from_preset("ultra", license_policy="all")
    plan = ModelRegistry.from_default().resolve_plan(pipe_cfg)
    dereverb_calls: list[float] = []

    def _fake_sep(
        self: AudioSeparatorAdapter, audio: np.ndarray, sample_rate: int, model_id: str, device: str
    ) -> dict[TrackKind, np.ndarray]:
        zeros = np.zeros_like(audio)
        if model_id == "mel_band_roformer":
            return {"vocals": stereo * 0.5, "other": stereo * 0.5}
        return {
            "drums": zeros,
            "bass": zeros,
            "piano": zeros,  # silent stem -> de-reverb MUST be skipped
            "guitar": zeros,
            "other": stereo * 0.5,
        }

    def _fake_dereverb(
        self: AudioSeparatorAdapter, audio: np.ndarray, sample_rate: int, device: str
    ) -> np.ndarray:
        dereverb_calls.append(float(np.max(np.abs(audio))))
        return audio

    with (
        patch(
            "music2midi.stages.separate.importlib.import_module",
            side_effect=_selective_import_module({"audio_separator.separator": object()}),
        ),
        patch.object(AudioSeparatorAdapter, "separate", _fake_sep),
        patch.object(AudioSeparatorAdapter, "dereverb", _fake_dereverb),
    ):
        res = separate_audio(
            stereo=stereo,
            sr=sr,
            config=pipe_cfg.separation,
            tracks=["vocals", "piano", "bass", "drums", "guitar", "other"],
            resolved_plan=plan,
        )

    assert len(dereverb_calls) == 1
    assert res.stems["vocals"].active is True
    assert res.stems["piano"].active is False


def test_audio_separator_adapter_uses_music2midi_model_dir(
    tmp_path: object, monkeypatch: object
) -> None:
    from pathlib import Path
    from unittest.mock import patch

    import soundfile as sf

    from music2midi.stages.separate import AudioSeparatorAdapter

    assert isinstance(tmp_path, Path)
    custom_models = tmp_path / "custom_models"
    monkeypatch.setenv("MUSIC2MIDI_MODEL_DIR", str(custom_models))  # type: ignore[attr-defined]
    captured: dict[str, object] = {}

    class _FakeSeparator:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def load_model(self, model_filename: str) -> None:
            captured["model_filename"] = model_filename

        def separate(self, in_wav: str) -> list[str]:
            out_dir = Path(str(captured["output_dir"]))
            out_file = out_dir / "input_(vocals)_test.wav"
            data, file_sr = sf.read(in_wav, dtype="float32", always_2d=True)
            sf.write(str(out_file), data, file_sr, subtype="FLOAT")
            return [str(out_file)]

    fake_mod = SimpleNamespace(Separator=_FakeSeparator)
    with patch(
        "music2midi.stages.separate.importlib.import_module",
        side_effect=_selective_import_module({"audio_separator.separator": fake_mod}),
    ):
        out = AudioSeparatorAdapter().separate(_make_tone(), 22050, "mel_band_roformer", "cpu")

    assert captured["model_file_dir"] == str(custom_models.resolve())
    assert custom_models.is_dir()
    assert "vocals" in out and "other" in out


def test_pipeline_updates_models_audit_on_runtime_separation_fallback(tmp_path: object) -> None:
    from pathlib import Path
    from unittest.mock import patch

    import soundfile as sf

    from music2midi.cache import JobCacheStore
    from music2midi.config import PipelineConfig
    from music2midi.pipeline import Pipeline
    from music2midi.stages.separate import AudioSeparatorAdapter, HTDemucsSeparator

    assert isinstance(tmp_path, Path)
    sr = 22050
    audio_path = tmp_path / "song.wav"
    sf.write(str(audio_path), _make_tone(sr=sr, dur=1.0), sr)
    out_midi = tmp_path / "out.mid"

    cfg = PipelineConfig.from_preset(
        "ultra",
        license_policy="all",
        overrides={
            "structure": {"beat_model": "librosa"},
            "cache": {"cache_dir": str(tmp_path / "cache")},
        },
    )
    stub_tr = _OkTranscriber()
    overrides: dict[TrackKind, BaseTranscriber] = {
        tr: stub_tr for tr in ("vocals", "piano", "bass", "drums", "guitar", "other")
    }

    def _fake_roformer(
        self: AudioSeparatorAdapter, audio: np.ndarray, sample_rate: int, model_id: str, device: str
    ) -> dict[TrackKind, np.ndarray]:
        if model_id == "mel_band_roformer":
            return {"vocals": audio * 0.4, "other": audio * 0.6}
        raise ValueError("BS-Roformer-SW.ckpt not found")

    def _fake_htdemucs(
        self: HTDemucsSeparator, audio: np.ndarray, sample_rate: int, model_id: str, device: str
    ) -> dict[TrackKind, np.ndarray]:
        return {
            "vocals": audio * 0.1,
            "drums": audio * 0.2,
            "bass": audio * 0.2,
            "piano": audio * 0.2,
            "guitar": audio * 0.2,
            "other": audio * 0.1,
        }

    with (
        patch(
            "music2midi.stages.separate.importlib.import_module",
            side_effect=_selective_import_module({"audio_separator.separator": object()}),
        ),
        patch.object(AudioSeparatorAdapter, "separate", _fake_roformer),
        patch.object(AudioSeparatorAdapter, "dereverb", lambda self, a, s, d: a),
        patch.object(HTDemucsSeparator, "separate", _fake_htdemucs),
    ):
        res = Pipeline(transcriber_overrides=overrides).run(
            audio_path=audio_path,
            output_midi=out_midi,
            config=cfg,
            cache=JobCacheStore(tmp_path / "cache"),
        )

    sep_audits = [a for a in res.report.models_audit if a.role == "separation"]
    assert len(sep_audits) == 1
    assert sep_audits[0].requested_model_id == "bs_roformer_6s"
    assert sep_audits[0].resolved_model_id == "htdemucs_6s"
    assert sep_audits[0].commercial_safe is True
    assert sep_audits[0].fallback_reason and "bs_roformer_6s" in sep_audits[0].fallback_reason
