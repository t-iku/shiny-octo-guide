"""Unit tests for the P0-5 quantitative benchmark harness (eval_mir + run_suite)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pretty_midi

_BENCH_DIR = str(Path(__file__).resolve().parents[1] / "benchmark")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from eval_mir import (  # noqa: E402
    evaluate_beats_and_downbeats,
    evaluate_drum_classes,
    evaluate_multitrack_midi,
)
from run_suite import (  # noqa: E402
    check_regression,
    evaluate_suite,
    format_markdown_report,
    generate_synthetic_suite,
    load_manifest,
)


def _write_multitrack_midi(
    path: Path,
    piano_notes: list[tuple[int, float, float, int]],
    bass_notes: list[tuple[int, float, float, int]],
    drum_notes: list[tuple[int, float, float, int]],
) -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    piano = pretty_midi.Instrument(program=0, is_drum=False, name="piano")
    for p, s, e, v in piano_notes:
        piano.notes.append(pretty_midi.Note(velocity=v, pitch=p, start=s, end=e))
    bass = pretty_midi.Instrument(program=33, is_drum=False, name="bass")
    for p, s, e, v in bass_notes:
        bass.notes.append(pretty_midi.Note(velocity=v, pitch=p, start=s, end=e))
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
    for p, s, e, v in drum_notes:
        drums.notes.append(pretty_midi.Note(velocity=v, pitch=p, start=s, end=e))
    pm.instruments.extend([piano, bass, drums])
    pm.write(str(path))


def test_multitrack_and_drum_class_evaluation(tmp_path: Path) -> None:
    ref_path = tmp_path / "ref.mid"
    est_exact_path = tmp_path / "est_exact.mid"
    est_swapped_drums_path = tmp_path / "est_swapped_drums.mid"

    piano = [(60, 0.5, 1.0, 90), (64, 1.0, 1.5, 85)]
    bass = [(40, 0.5, 1.5, 100)]
    drums_ref = [(36, 0.5, 0.6, 100), (38, 1.0, 1.1, 95), (42, 0.5, 0.55, 80)]
    # Same onset times as ref, but Kick (36) and Snare (38) are swapped!
    drums_swapped = [(38, 0.5, 0.6, 100), (36, 1.0, 1.1, 95), (42, 0.5, 0.55, 80)]

    _write_multitrack_midi(ref_path, piano, bass, drums_ref)
    _write_multitrack_midi(est_exact_path, piano, bass, drums_ref)
    _write_multitrack_midi(est_swapped_drums_path, piano, bass, drums_swapped)

    exact = evaluate_multitrack_midi(ref_path, est_exact_path)
    assert exact["per_track"]["piano"]["onset_f1"] == 1.0
    assert exact["per_track"]["piano"]["onset_offset_velocity_f1"] == 1.0
    assert exact["per_track"]["bass"]["onset_f1"] == 1.0
    assert exact["drums"]["macro_f1"] == 1.0
    assert exact["mean_track_onset_f1"] == 1.0

    # Swapped kick/snare must yield 0.0 F1 for kick and snare classes despite 1.0 class-agnostic F1
    swapped_drums = evaluate_drum_classes(ref_path, est_swapped_drums_path)
    assert swapped_drums["class_agnostic_onset_f1"] == 1.0
    assert swapped_drums["per_class"]["kick"]["f1"] == 0.0
    assert swapped_drums["per_class"]["snare"]["f1"] == 0.0
    assert swapped_drums["per_class"]["closed_hh"]["f1"] == 1.0
    assert swapped_drums["macro_f1"] < 0.5


def test_beats_and_downbeats_and_regression_gate(tmp_path: Path) -> None:
    beats = [0.5 + 0.5 * i for i in range(16)]
    downbeats = beats[::4]
    scores = evaluate_beats_and_downbeats(beats, beats, downbeats, downbeats)
    assert scores["beat_f1"] == 1.0
    assert scores["downbeat_f1"] == 1.0

    baseline = {"summary": {"slakh": {"mean_track_onset_f1": 0.75, "elapsed_sec": 30.0}}}
    ok_cur = {"summary": {"slakh": {"mean_track_onset_f1": 0.74, "elapsed_sec": 35.0}}}
    bad_cur = {"summary": {"slakh": {"mean_track_onset_f1": 0.70, "elapsed_sec": 25.0}}}
    assert check_regression(ok_cur, baseline, max_regression=0.02) == []
    failures = check_regression(bad_cur, baseline, max_regression=0.02)
    assert len(failures) == 1 and "slakh.mean_track_onset_f1" in failures[0]

    # Manifest round-trip + synthetic CI benchmark execution
    items = generate_synthetic_suite(tmp_path / "synth")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": items[0].item_id,
                        "dataset": items[0].dataset,
                        "audio_path": str(items[0].audio_path),
                        "preset": items[0].preset,
                        "ref_midi": str(items[0].ref_midi),
                        "ref_beats_json": str(items[0].ref_beats_json),
                        "mode": items[0].mode,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = load_manifest(manifest_path)
    assert len(loaded) == 1

    report = evaluate_suite(loaded, out_dir=tmp_path / "out", device="cpu")
    assert "synthetic_ci" in report["summary"]
    assert report["summary"]["synthetic_ci"]["drum_macro_f1"] >= 0.85
    md = format_markdown_report(report)
    assert "synthetic_ci" in md and "drum_macro_f1" in md
