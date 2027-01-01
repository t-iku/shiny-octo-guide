"""Unit and CLI tests for stage-by-stage intermediate output export."""

from __future__ import annotations

import json
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from typer.testing import CliRunner

from music2midi.cli import app
from music2midi.config import PipelineConfig, PostProcessConfig, TheoryConfig
from music2midi.pipeline import Pipeline
from music2midi.schemas.ir import BeatGrid, NoteEvent, TrackKind
from music2midi.service import TranscriptionService
from music2midi.stages.separate import BaseSeparator
from music2midi.stages.transcribe.base import BaseTranscriber, TranscriptionOutput

runner = CliRunner()


class _MockSeparator(BaseSeparator):
    def separate(
        self, stereo: np.ndarray, sr: int, model_id: str, device: str
    ) -> dict[TrackKind, np.ndarray]:
        return {
            "piano": stereo * 0.5,
            "bass": stereo * 0.25,
            "drums": stereo * 0.25,
            "vocals": np.zeros_like(stereo),
            "guitar": np.zeros_like(stereo),
            "other": np.zeros_like(stereo),
        }


class _MockTranscriber(BaseTranscriber):
    model_id = "mock_model"

    def transcribe_chunk(
        self, audio: np.ndarray, sr: int, track_name: TrackKind, device: str = "cpu"
    ) -> TranscriptionOutput:
        notes_by_track: dict[TrackKind, list[NoteEvent]] = {
            "piano": [
                NoteEvent(
                    pitch=p,
                    onset_sec=0.1,
                    offset_sec=0.8,
                    velocity=90,
                    confidence=0.9,
                    instrument="piano",
                    gm_program=0,
                    is_drum=False,
                    source_model=self.model_id,
                )
                for p in (60, 64, 67)
            ],
            "bass": [
                NoteEvent(
                    pitch=48,
                    onset_sec=0.1,
                    offset_sec=0.7,
                    velocity=95,
                    confidence=0.9,
                    instrument="bass",
                    gm_program=33,
                    is_drum=False,
                    source_model=self.model_id,
                )
            ],
            "drums": [
                NoteEvent(
                    pitch=36,
                    onset_sec=0.11,
                    offset_sec=0.2,
                    velocity=100,
                    confidence=0.95,
                    instrument="drums",
                    gm_program=0,
                    is_drum=True,
                    source_model=self.model_id,
                )
            ],
        }
        return TranscriptionOutput(
            notes=notes_by_track.get(track_name, []),
            source_model=self.model_id,
        )


def _write_test_wav(path: Path, dur_sec: float = 2.0, sr: int = 22050) -> None:
    t = np.arange(int(dur_sec * sr), dtype=np.float32) / sr
    y = (0.35 * np.sin(2.0 * np.pi * 261.63 * t)).astype(np.float32)
    sf.write(str(path), np.stack([y, y], axis=1), sr)


def _make_service(cache_dir: Path) -> TranscriptionService:
    mock_tr = _MockTranscriber()
    pipe = Pipeline(
        separator_override=_MockSeparator(),
        transcriber_overrides={"piano": mock_tr, "bass": mock_tr, "drums": mock_tr},
    )
    return TranscriptionService(cache_dir=cache_dir, pipeline=pipe)


def test_default_does_not_export_intermediates(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    _write_test_wav(audio)
    cache_dir = tmp_path / "cache"
    out_mid = tmp_path / "out.mid"
    cfg = PipelineConfig.from_preset(
        "balanced",
        overrides={
            "structure": {"beat_model": "librosa"},
            "preprocessing": {"target_sr": 22050},
            "cache": {"cache_dir": str(cache_dir)},
        },
    )
    res = _make_service(cache_dir).transcribe(audio, out_mid, config=cfg)
    assert res.artifacts.intermediates_dir is None
    assert not (tmp_path / "out_intermediates").exists()


def test_transcribe_export_intermediates_default_dir_and_theory_snapshots(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    _write_test_wav(audio)
    cache_dir = tmp_path / "cache"
    out_mid = tmp_path / "out.mid"
    cfg = PipelineConfig.from_preset(
        "balanced",
        overrides={
            "structure": {"beat_model": "librosa"},
            "preprocessing": {"target_sr": 22050},
            "postprocessing": {
                "theory": {
                    "step1_harmony": True,
                    "step2_idiom": True,
                    "step3_groove": True,
                }
            },
            "output": {"export_intermediates": True},
            "cache": {"cache_dir": str(cache_dir)},
        },
    )
    svc = _make_service(cache_dir)
    res = svc.transcribe(audio, out_mid, config=cfg)
    idir = tmp_path / "out_intermediates"
    assert res.artifacts.intermediates_dir == idir
    assert idir.is_dir()

    manifest = json.loads((idir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["job_id"] == res.job_id
    for rel in manifest["files"]:
        assert (idir / rel).is_file(), f"Missing intermediate listed in manifest: {rel}"

    assert (idir / "01_preprocess" / "preprocessed.wav").is_file()
    struct = BeatGrid.model_validate_json(
        (idir / "02_structure" / "structure.json").read_text(encoding="utf-8")
    )
    assert struct.duration_sec > 0.0
    assert (idir / "03_stems" / "piano.flac").is_file()
    assert (idir / "04_raw_transcription" / "piano.json").is_file()
    assert (idir / "04_raw_transcription" / "raw.mid").is_file()
    assert (idir / "05_postprocess" / "preclean.mid").is_file()
    assert (idir / "05_postprocess" / "theory_step2.mid").is_file()
    assert (idir / "05_postprocess" / "theory_step1.mid").is_file()
    assert (idir / "05_postprocess" / "final.mid").is_file()

    for mid_name in ("preclean.mid", "theory_step2.mid", "theory_step1.mid", "final.mid"):
        mid = mido.MidiFile(str(idir / "05_postprocess" / mid_name))
        assert mid.type == 1

    # Refine with custom intermediates_dir and no theory steps should omit theory_step*.mid
    refine_dir = tmp_path / "custom_refine_intermediates"
    refined = svc.refine(
        job_id_or_audio=res.job_id,
        output_midi=tmp_path / "refined.mid",
        postprocess_config=PostProcessConfig(quantize_strength=0.8, theory=TheoryConfig()),
        export_intermediates=True,
        intermediates_dir=refine_dir,
    )
    assert refined.artifacts.intermediates_dir == refine_dir
    assert (refine_dir / "04_raw_transcription" / "raw.mid").is_file()
    assert (refine_dir / "05_postprocess" / "preclean.mid").is_file()
    assert (refine_dir / "05_postprocess" / "final.mid").is_file()
    assert not (refine_dir / "05_postprocess" / "theory_step1.mid").exists()
    assert not (refine_dir / "05_postprocess" / "theory_step2.mid").exists()


def test_cli_save_intermediates_and_custom_dir(tmp_path: Path) -> None:
    audio = tmp_path / "mix.wav"
    _write_test_wav(audio)
    cache_dir = tmp_path / "cache"
    out_mid = tmp_path / "drums.mid"
    custom_dir = tmp_path / "cli_inter"

    r_tr = runner.invoke(
        app,
        [
            "transcribe",
            str(audio),
            "-o",
            str(out_mid),
            "--preset",
            "solo-drums",
            "--beat-model",
            "librosa",
            "--intermediates-dir",
            str(custom_dir),
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert r_tr.exit_code == 0, r_tr.output
    assert (custom_dir / "manifest.json").is_file()
    assert (custom_dir / "01_preprocess" / "preprocessed.wav").is_file()
    assert (custom_dir / "02_structure" / "structure.json").is_file()
    assert (custom_dir / "04_raw_transcription" / "raw.mid").is_file()
    assert (custom_dir / "05_postprocess" / "final.mid").is_file()

    refined_mid = tmp_path / "drums_ref.mid"
    r_ref = runner.invoke(
        app,
        [
            "refine",
            str(audio),
            "-o",
            str(refined_mid),
            "--save-intermediates",
            "--theory-steps",
            "1,2",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert r_ref.exit_code == 0, r_ref.output
    ref_idir = tmp_path / "drums_ref_intermediates"
    assert (ref_idir / "manifest.json").is_file()
    assert (ref_idir / "05_postprocess" / "theory_step2.mid").is_file()
    assert (ref_idir / "05_postprocess" / "theory_step1.mid").is_file()

    # Batch with --save-intermediates
    in_dir = tmp_path / "batch_in"
    in_dir.mkdir()
    _write_test_wav(in_dir / "track1.wav")
    batch_out = tmp_path / "batch_out"
    r_batch = runner.invoke(
        app,
        [
            "batch",
            str(in_dir),
            "--out-dir",
            str(batch_out),
            "--preset",
            "solo-drums",
            "--save-intermediates",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert r_batch.exit_code == 0, r_batch.output
    assert (batch_out / "track1.mid").is_file()
    assert (batch_out / "track1_intermediates" / "manifest.json").is_file()
