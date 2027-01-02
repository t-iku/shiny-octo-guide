"""Dataset benchmark suite runner and CI regression gate for music2midi (P0-5).

Supports:
- External dataset manifests (MAESTRO, Slakh2100, GuitarSet, MIR-ST500/MedleyDB,
  E-GMD/ENST/MDB-Drums, Ballroom/GTZAN) via JSON manifest files.
- Built-in deterministic synthetic multi-track suite (--synthetic) for offline CI gates.
- Regression comparison against a saved baseline JSON (--baseline, --max-regression).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pretty_midi
import soundfile as sf

from music2midi.config import PipelineConfig
from music2midi.service import TranscriptionService

# Allow running both as module and directly via `python tests/benchmark/run_suite.py`
try:
    from tests.benchmark.eval_mir import (
        evaluate_beats_and_downbeats,
        evaluate_drum_classes,
        evaluate_midi_pair,
        evaluate_multitrack_midi,
    )
except ImportError:  # pragma: no cover
    from eval_mir import (  # type: ignore[no-redef]
        evaluate_beats_and_downbeats,
        evaluate_drum_classes,
        evaluate_midi_pair,
        evaluate_multitrack_midi,
    )


@dataclass(frozen=True)
class BenchmarkItem:
    """Single audio/reference item in a dataset manifest."""

    item_id: str
    dataset: str
    audio_path: Path
    preset: str = "balanced"
    ref_midi: Path | None = None
    ref_beats_json: Path | None = None
    mode: str = "multitrack"  # multitrack | solo | drums | beats


def load_manifest(manifest_path: Path) -> list[BenchmarkItem]:
    """Load benchmark items from a JSON manifest file."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    items: list[BenchmarkItem] = []
    for entry in raw.get("items", []):
        audio_p = Path(entry["audio_path"])
        if not audio_p.is_absolute():
            audio_p = (base_dir / audio_p).resolve()
        ref_midi = None
        if entry.get("ref_midi"):
            rm = Path(entry["ref_midi"])
            ref_midi = rm if rm.is_absolute() else (base_dir / rm).resolve()
        ref_beats = None
        if entry.get("ref_beats_json"):
            rb = Path(entry["ref_beats_json"])
            ref_beats = rb if rb.is_absolute() else (base_dir / rb).resolve()
        items.append(
            BenchmarkItem(
                item_id=str(entry["id"]),
                dataset=str(entry.get("dataset", "custom")),
                audio_path=audio_p,
                preset=str(entry.get("preset", "balanced")),
                ref_midi=ref_midi,
                ref_beats_json=ref_beats,
                mode=str(entry.get("mode", "multitrack")),
            )
        )
    return items


def generate_synthetic_suite(work_dir: Path) -> list[BenchmarkItem]:
    """Generate a deterministic offline synthetic benchmark suite (drums + beat click track)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    sr = 44100
    bpm = 120.0
    beat_sec = 60.0 / bpm
    n_beats = 16
    dur_sec = n_beats * beat_sec + 1.0
    n_samples = int(dur_sec * sr)
    rng = np.random.default_rng(1234)

    buf = np.zeros(n_samples, dtype=np.float32)

    def _add(sig: np.ndarray, t_on: float) -> None:
        i0 = int(round(t_on * sr))
        i1 = min(n_samples, i0 + sig.size)
        if i1 > i0:
            buf[i0:i1] += sig[: i1 - i0]

    # Simple synthetic drum loop: kick on 1/3, snare on 2/4
    t_k = np.arange(int(0.20 * sr), dtype=np.float32) / sr
    kick_phase = 2.0 * np.pi * np.cumsum(52.0 + 70.0 * np.exp(-t_k * 35.0)) / sr
    kick = (0.85 * np.sin(kick_phase) * np.exp(-t_k * 14.0)).astype(np.float32)
    t_s = np.arange(int(0.16 * sr), dtype=np.float32) / sr
    snare_body = 0.35 * np.sin(2.0 * np.pi * 190.0 * t_s) * np.exp(-t_s * 26.0)
    snare_noise = 0.85 * rng.normal(0.0, 1.0, t_s.size).astype(np.float32) * np.exp(-t_s * 22.0)
    snare = (0.65 * (snare_body + snare_noise)).astype(np.float32)

    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    drum_inst = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
    beats: list[float] = []
    downbeats: list[float] = []

    for b in range(n_beats):
        t_on = 0.5 + b * beat_sec
        beats.append(t_on)
        if b % 4 == 0:
            downbeats.append(t_on)
        if b % 2 == 0:
            _add(kick, t_on)
            drum_inst.notes.append(
                pretty_midi.Note(velocity=100, pitch=36, start=t_on, end=t_on + 0.08)
            )
        else:
            _add(snare, t_on)
            drum_inst.notes.append(
                pretty_midi.Note(velocity=95, pitch=38, start=t_on, end=t_on + 0.08)
            )

    pm.instruments.append(drum_inst)
    audio_path = work_dir / "synthetic_drums_120bpm.wav"
    ref_midi_path = work_dir / "synthetic_drums_120bpm.mid"
    ref_beats_path = work_dir / "synthetic_drums_120bpm_beats.json"

    stereo = np.stack([buf, buf], axis=1)
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.9:
        stereo = stereo * (0.9 / peak)
    sf.write(str(audio_path), stereo, sr, subtype="PCM_16")
    pm.write(str(ref_midi_path))
    ref_beats_path.write_text(
        json.dumps({"beats_sec": beats, "downbeats_sec": downbeats}, indent=2),
        encoding="utf-8",
    )

    return [
        BenchmarkItem(
            item_id="synthetic_drums_120bpm",
            dataset="synthetic_ci",
            audio_path=audio_path,
            preset="solo-drums",
            ref_midi=ref_midi_path,
            ref_beats_json=ref_beats_path,
            mode="drums",
        )
    ]


def evaluate_suite(
    items: list[BenchmarkItem],
    out_dir: Path,
    license_policy: str = "commercial_safe",
    device: str = "auto",
) -> dict[str, Any]:
    """Run music2midi on all items and aggregate quantitative metrics per dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_cache"
    svc = TranscriptionService(cache_dir=cache_dir)

    item_results: list[dict[str, Any]] = []
    by_dataset: dict[str, list[dict[str, Any]]] = {}

    for item in items:
        cfg = PipelineConfig.from_preset(
            item.preset,
            license_policy=license_policy,  # type: ignore[arg-type]
            overrides={"device": device, "output": {"export_pianoroll_json": False}},
        )
        est_midi = out_dir / f"{item.item_id}.mid"
        t0 = time.perf_counter()
        res = svc.transcribe(item.audio_path, est_midi, config=cfg)
        elapsed = round(time.perf_counter() - t0, 4)

        metrics: dict[str, Any] = {}
        if item.ref_midi is not None:
            if item.mode == "multitrack":
                metrics["transcription"] = evaluate_multitrack_midi(item.ref_midi, est_midi)
            elif item.mode == "drums":
                metrics["drums"] = evaluate_drum_classes(item.ref_midi, est_midi)
            elif item.mode == "solo":
                metrics["transcription"] = evaluate_midi_pair(
                    item.ref_midi, est_midi, drums=False
                )

        if item.ref_beats_json is not None and item.ref_beats_json.is_file():
            from music2midi.cache import JobCacheStore

            ref_b = json.loads(item.ref_beats_json.read_text(encoding="utf-8"))
            est_grid = JobCacheStore(cache_dir).load_structure(res.job_id)
            metrics["beats"] = evaluate_beats_and_downbeats(
                ref_beats_sec=ref_b.get("beats_sec", []),
                est_beats_sec=est_grid.beats_sec,
                ref_downbeats_sec=ref_b.get("downbeats_sec"),
                est_downbeats_sec=est_grid.downbeats_sec,
            )

        fallbacks = [
            {"role": a.role, "model_id": a.model_id, "reason": a.fallback_reason}
            for a in res.report.models_audit
            if a.fallback_reason
        ]
        record = {
            "id": item.item_id,
            "dataset": item.dataset,
            "preset": item.preset,
            "mode": item.mode,
            "elapsed_sec": elapsed,
            "fallbacks": fallbacks,
            "warnings_count": len(res.report.warnings),
            "metrics": metrics,
        }
        item_results.append(record)
        by_dataset.setdefault(item.dataset, []).append(record)

    summary: dict[str, dict[str, float]] = {}
    for ds_name, records in by_dataset.items():
        ds_agg: dict[str, list[float]] = {}
        for rec in records:
            m = rec["metrics"]
            if "transcription" in m:
                tr = m["transcription"]
                for key in (
                    "onset_f1",
                    "onset_offset_f1",
                    "onset_offset_velocity_f1",
                    "mean_track_onset_f1",
                    "mean_track_onset_offset_f1",
                    "mean_track_velocity_f1",
                ):
                    if key in tr:
                        ds_agg.setdefault(key, []).append(float(tr[key]))
            if "drums" in m:
                dr = m["drums"]
                for key in ("macro_f1", "micro_f1", "class_agnostic_onset_f1"):
                    if key in dr:
                        ds_agg.setdefault(f"drum_{key}", []).append(float(dr[key]))
            if "beats" in m:
                bt = m["beats"]
                for key in ("beat_f1", "downbeat_f1"):
                    if key in bt:
                        ds_agg.setdefault(key, []).append(float(bt[key]))
            ds_agg.setdefault("elapsed_sec", []).append(float(rec["elapsed_sec"]))
        summary[ds_name] = {k: round(float(np.mean(v)), 4) for k, v in sorted(ds_agg.items())}

    return {"summary": summary, "items": item_results}


def check_regression(
    current: dict[str, Any],
    baseline: dict[str, Any],
    max_regression: float = 0.02,
) -> list[str]:
    """Return list of human-readable regression failure messages (empty if gate passes)."""
    failures: list[str] = []
    cur_summary: dict[str, dict[str, float]] = current.get("summary", {})
    base_summary: dict[str, dict[str, float]] = baseline.get("summary", {})

    for ds_name, base_metrics in base_summary.items():
        cur_metrics = cur_summary.get(ds_name, {})
        for metric_name, base_val in base_metrics.items():
            if metric_name == "elapsed_sec":
                continue
            if metric_name not in cur_metrics:
                failures.append(f"{ds_name}.{metric_name}: missing from current benchmark run")
                continue
            cur_val = float(cur_metrics[metric_name])
            drop = float(base_val) - cur_val
            if drop > max_regression:
                failures.append(
                    f"{ds_name}.{metric_name}: regressed by {drop:.4f} "
                    f"(baseline={base_val:.4f}, current={cur_val:.4f}, "
                    f"max_drop={max_regression:.4f})"
                )
    return failures


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format benchmark summary dictionary into a Markdown table."""
    lines = ["# music2midi Benchmark Report", ""]
    lines.append("| Dataset | Metric | Score |")
    lines.append("| :--- | :--- | ---: |")
    for ds_name, metrics in sorted(report.get("summary", {}).items()):
        for metric_name, val in sorted(metrics.items()):
            lines.append(f"| {ds_name} | {metric_name} | {val:.4f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run music2midi quantitative benchmark suite.")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to dataset manifest JSON")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run built-in deterministic synthetic CI suite",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--max-regression", type=float, default=0.02)
    parser.add_argument("--license-policy", type=str, default="commercial_safe")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    if not args.synthetic and args.manifest is None:
        parser.error("Specify either --manifest <path> or --synthetic.")

    with tempfile.TemporaryDirectory(prefix="m2m_bench_") as tmp:
        work_dir = args.out_dir if args.out_dir is not None else Path(tmp)
        items = (
            generate_synthetic_suite(work_dir / "synthetic_inputs")
            if args.synthetic
            else load_manifest(args.manifest)
        )
        report = evaluate_suite(
            items=items,
            out_dir=work_dir / "outputs",
            license_policy=args.license_policy,
            device=args.device,
        )

    md_text = format_markdown_report(report)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    print(md_text)

    if args.baseline is not None and args.baseline.is_file():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        failures = check_regression(report, baseline, max_regression=args.max_regression)
        if failures:
            print("REGRESSION GATE FAILED:", file=sys.stderr)
            for msg in failures:
                print(f"  - {msg}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
