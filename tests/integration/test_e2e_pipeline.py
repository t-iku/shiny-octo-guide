"""End-to-end integration tests for full pipeline, CLI subcommands, benchmark, and notebook."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import mido
import numpy as np
import pretty_midi
import soundfile as sf
from typer.testing import CliRunner

from music2midi.cli import app
from music2midi.config import PipelineConfig
from music2midi.service import TranscriptionService

_EVAL_PATH = Path(__file__).resolve().parents[1] / "benchmark" / "eval_mir.py"
_SPEC = importlib.util.spec_from_file_location("eval_mir", _EVAL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_EVAL_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_EVAL_MOD)
evaluate_beats = _EVAL_MOD.evaluate_beats
evaluate_midi_pair = _EVAL_MOD.evaluate_midi_pair

runner = CliRunner()


def _synth_full_mix(path: Path, sr: int = 22050) -> None:
    dur = 3.0
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    y = np.zeros_like(t)
    # 120 BPM kicks + simple C major melody
    for b in range(6):
        pos = int(b * 0.5 * sr)
        tk = np.arange(int(0.15 * sr), dtype=np.float32) / sr
        kick = (
            0.6 * np.sin(2.0 * np.pi * (55.0 + 60.0 * np.exp(-tk * 30.0)) * tk) * np.exp(-tk * 15.0)
        )
        end = min(y.size, pos + kick.size)
        y[pos:end] += kick[: end - pos]
    for i, hz in enumerate((261.63, 329.63, 392.0, 523.25)):
        i0 = int(i * 0.7 * sr)
        i1 = min(y.size, i0 + int(0.6 * sr))
        tt = np.arange(i1 - i0, dtype=np.float32) / sr
        y[i0:i1] += 0.25 * np.sin(2.0 * np.pi * hz * tt)
    sf.write(str(path), np.stack([y, y], axis=1), sr)


def test_e2e_silent_audio_produces_valid_track0_midi(tmp_path: Path) -> None:
    silent = tmp_path / "silent.wav"
    sf.write(str(silent), np.zeros((22050, 2), dtype=np.float32), 22050)
    out_mid = tmp_path / "empty.mid"

    cfg = PipelineConfig.from_preset(
        "balanced",
        overrides={
            "structure": {"beat_model": "librosa"},
            "cache": {"cache_dir": str(tmp_path / "cache")},
        },
    )
    res = TranscriptionService().transcribe(silent, out_mid, config=cfg)
    assert res.artifacts.midi_path.is_file()
    mid = mido.MidiFile(str(out_mid))
    assert mid.type == 1 and len(mid.tracks) == 1
    assert any("silent" in w.lower() for w in res.report.warnings)


def test_e2e_solo_drums_and_cli_subcommands(tmp_path: Path) -> None:
    audio = tmp_path / "mix.wav"
    _synth_full_mix(audio)
    cache_dir = tmp_path / "cache"
    out_mid = tmp_path / "drums.mid"

    # CLI transcribe solo-drums (zero external ML weights required!)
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
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert r_tr.exit_code == 0, r_tr.output
    assert out_mid.is_file()
    mid = mido.MidiFile(str(out_mid))
    assert mid.type == 1
    pm = pretty_midi.PrettyMIDI(str(out_mid))
    assert any(inst.is_drum and len(inst.notes) >= 4 for inst in pm.instruments)

    # CLI refine
    refined_mid = tmp_path / "drums_tight.mid"
    r_ref = runner.invoke(
        app,
        [
            "refine",
            str(audio),
            "-o",
            str(refined_mid),
            "--quantize",
            "0.8",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert r_ref.exit_code == 0, r_ref.output
    assert refined_mid.is_file()

    # CLI batch
    in_dir = tmp_path / "batch_in"
    in_dir.mkdir()
    _synth_full_mix(in_dir / "a.wav")
    (in_dir / "bad.wav").write_bytes(b"")
    out_dir = tmp_path / "batch_out"
    r_batch = runner.invoke(
        app,
        [
            "batch",
            str(in_dir),
            "--out-dir",
            str(out_dir),
            "--preset",
            "solo-drums",
            "--continue-on-error",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert r_batch.exit_code == 0, r_batch.output
    assert (out_dir / "a.mid").is_file()

    # CLI models list, cache list/clean, doctor
    assert runner.invoke(app, ["models", "list"]).exit_code == 0
    assert runner.invoke(app, ["cache", "list", "--cache-dir", str(cache_dir)]).exit_code == 0
    assert (
        runner.invoke(app, ["cache", "clean", "--all", "--cache-dir", str(cache_dir)]).exit_code
        == 0
    )
    r_doc = runner.invoke(app, ["doctor", "--cache-dir", str(cache_dir)])
    assert r_doc.exit_code == 0
    assert "CLEAN" in r_doc.output  # TensorFlow not installed!
    assert importlib.util.find_spec("tensorflow") is None

    # mir_eval benchmark helper check
    scores = evaluate_midi_pair(out_mid, refined_mid, drums=True)
    assert "onset_f1" in scores
    beat_scores = evaluate_beats([0.0, 0.5, 1.0, 1.5], [0.01, 0.51, 0.99, 1.50])
    assert beat_scores["beat_f1"] >= 0.99


def test_colab_notebook_json_and_python_syntax() -> None:
    notebooks = [
        ("notebooks/colab_quickstart_python.ipynb", "python"),
        ("notebooks/colab_quickstart_cli.ipynb", "cli"),
    ]
    assert not Path("notebooks/colab_quickstart.ipynb").exists()

    for rel_path, mode in notebooks:
        nb_path = Path(rel_path)
        assert nb_path.is_file(), f"Missing notebook: {rel_path}"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] >= 4

        markdown_src = "\n".join(
            "".join(c["source"]) for c in data["cells"] if c["cell_type"] == "markdown"
        )
        assert rel_path in markdown_src, f"{rel_path} should reference itself in Colab badge"

        code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 5
        install_idx: int | None = None
        env_idx: int | None = None
        all_src_parts: list[str] = []
        for idx, cell in enumerate(code_cells):
            assert cell.get("outputs", []) == [], f"{rel_path} cell_{idx} contains stale outputs"
            src = "".join(cell["source"])
            all_src_parts.append(src)
            assert "numpy>=1.26,<2" not in src, "Obsolete numpy<2 pin should be removed"
            if "music2midi[colab,audit]" in src and install_idx is None:
                install_idx = idx
            if "MUSIC2MIDI_MODEL_DIR" in src and env_idx is None:
                env_idx = idx
            cleaned = "\n".join(
                ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))
            )
            ast.parse(cleaned, filename=f"{nb_path.name}:cell_{idx}.py")
        full_src = "\n".join(all_src_parts)
        assert install_idx is not None and env_idx is not None and install_idx < env_idx
        assert "TORCH_HOME" in full_src
        assert "MUSIC2MIDI_MODEL_DIR" in full_src
        assert "AUDIO_SEPARATOR_MODEL_DIR" in full_src
        if mode == "python":
            assert "TranscriptionService" in full_src
            assert "!music2midi transcribe" not in full_src
        else:
            assert "!music2midi transcribe" in full_src
            assert "!music2midi refine" in full_src
            assert "TranscriptionService" not in full_src
