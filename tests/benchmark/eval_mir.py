"""mir_eval quantitative benchmark script for note transcription and beat tracking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mir_eval
import numpy as np
import pretty_midi


def _extract_notes(midi_path: Path, drums: bool = False) -> tuple[np.ndarray, np.ndarray]:
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    intervals: list[list[float]] = []
    pitches: list[float] = []
    for inst in pm.instruments:
        if bool(inst.is_drum) != drums:
            continue
        for note in inst.notes:
            if note.end <= note.start:
                continue
            intervals.append([float(note.start), float(note.end)])
            pitches.append(float(pretty_midi.note_number_to_hz(note.pitch)))
    if not intervals:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.asarray(intervals, dtype=np.float64), np.asarray(pitches, dtype=np.float64)


def evaluate_midi_pair(
    ref_midi: Path,
    est_midi: Path,
    onset_tolerance: float = 0.05,
    drums: bool = False,
) -> dict[str, float]:
    """Compute mir_eval transcription Precision/Recall/F1 for a reference vs estimated MIDI."""
    ref_int, ref_p = _extract_notes(ref_midi, drums=drums)
    est_int, est_p = _extract_notes(est_midi, drums=drums)
    if ref_int.shape[0] == 0 or est_int.shape[0] == 0:
        return {
            "onset_precision": 0.0,
            "onset_recall": 0.0,
            "onset_f1": 0.0,
            "onset_offset_f1": 0.0,
        }

    if drums:
        p, r, f1 = mir_eval.onset.f_measure(ref_int[:, 0], est_int[:, 0], window=onset_tolerance)
        return {
            "onset_precision": float(p),
            "onset_recall": float(r),
            "onset_f1": float(f1),
            "onset_offset_f1": float(f1),
        }

    p_on, r_on, f1_on, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_int,
        ref_p,
        est_int,
        est_p,
        onset_tolerance=onset_tolerance,
        offset_ratio=None,
    )
    _, _, f1_on_off, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_int,
        ref_p,
        est_int,
        est_p,
        onset_tolerance=onset_tolerance,
        offset_ratio=0.2,
    )
    return {
        "onset_precision": float(p_on),
        "onset_recall": float(r_on),
        "onset_f1": float(f1_on),
        "onset_offset_f1": float(f1_on_off),
    }


def evaluate_beats(
    ref_beats_sec: list[float],
    est_beats_sec: list[float],
    f_measure_threshold: float = 0.07,
) -> dict[str, float]:
    """Compute Beat F1 score using mir_eval.beat."""
    if not ref_beats_sec or not est_beats_sec:
        return {"beat_f1": 0.0}
    ref = np.asarray(sorted(ref_beats_sec), dtype=np.float64)
    est = np.asarray(sorted(est_beats_sec), dtype=np.float64)
    if ref[-1] <= 5.0 or est[-1] <= 5.0:
        score = mir_eval.beat.f_measure(ref, est, f_measure_threshold=f_measure_threshold)
        return {"beat_f1": float(score)}
    scores = mir_eval.beat.evaluate(ref, est, f_measure_threshold=f_measure_threshold)
    return {"beat_f1": float(scores["F-measure"])}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate estimated MIDI against reference MIDI.")
    parser.add_argument("ref_midi", type=Path)
    parser.add_argument("est_midi", type=Path)
    parser.add_argument("--onset-tolerance", type=float, default=0.05)
    parser.add_argument("--drums", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    scores = evaluate_midi_pair(
        args.ref_midi,
        args.est_midi,
        onset_tolerance=args.onset_tolerance,
        drums=args.drums,
    )
    text = json.dumps(scores, indent=2)
    if args.out_json is not None:
        args.out_json.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
