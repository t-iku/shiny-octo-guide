"""mir_eval quantitative benchmark module for multi-track transcription, drums, and beats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mir_eval
import numpy as np
import pretty_midi

# Standard GM drum pitch -> canonical drum class mapping for ADT evaluation.
DRUM_CLASS_MAP: dict[int, str] = {
    35: "kick",
    36: "kick",
    37: "snare",
    38: "snare",
    40: "snare",
    42: "closed_hh",
    44: "closed_hh",
    46: "open_hh",
    41: "toms",
    43: "toms",
    45: "toms",
    47: "toms",
    48: "toms",
    50: "toms",
    49: "crash",
    52: "crash",
    55: "crash",
    57: "crash",
    51: "ride",
    53: "ride",
    59: "ride",
}

CANONICAL_TRACKS: tuple[str, ...] = ("piano", "bass", "guitar", "vocals", "other")


def infer_track_kind(inst: pretty_midi.Instrument) -> str:
    """Map a PrettyMIDI instrument to a canonical music2midi track kind."""
    if inst.is_drum:
        return "drums"
    name = (inst.name or "").strip().lower()
    if any(tok in name for tok in ("vocal", "voice", "sing", "choir", "lead")):
        return "vocals"
    if any(tok in name for tok in ("piano", "keys", "keyboard", "epiano", "rhodes")):
        return "piano"
    if "bass" in name:
        return "bass"
    if "guitar" in name or "gtr" in name:
        return "guitar"
    prog = int(inst.program)
    if 0 <= prog <= 7:
        return "piano"
    if 24 <= prog <= 31:
        return "guitar"
    if 32 <= prog <= 39:
        return "bass"
    if 52 <= prog <= 54:
        return "vocals"
    return "other"


def _extract_notes(
    midi_path: Path,
    drums: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    intervals, pitches, _ = _extract_notes_with_velocity(midi_path, drums=drums)
    return intervals, pitches


def _extract_notes_with_velocity(
    midi_path: Path,
    drums: bool = False,
    track_filter: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    intervals: list[list[float]] = []
    pitches: list[float] = []
    velocities: list[float] = []
    for inst in pm.instruments:
        if bool(inst.is_drum) != drums:
            continue
        if track_filter is not None and infer_track_kind(inst) != track_filter:
            continue
        for note in inst.notes:
            if note.end <= note.start:
                continue
            intervals.append([float(note.start), float(note.end)])
            pitches.append(float(pretty_midi.note_number_to_hz(note.pitch)))
            velocities.append(float(note.velocity))
    if not intervals:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    return (
        np.asarray(intervals, dtype=np.float64),
        np.asarray(pitches, dtype=np.float64),
        np.asarray(velocities, dtype=np.float64),
    )


def _score_note_arrays(
    ref_int: np.ndarray,
    ref_p: np.ndarray,
    ref_v: np.ndarray,
    est_int: np.ndarray,
    est_p: np.ndarray,
    est_v: np.ndarray,
    onset_tolerance: float = 0.05,
    velocity_tolerance: float = 0.1,
) -> dict[str, float]:
    if ref_int.shape[0] == 0 or est_int.shape[0] == 0:
        return {
            "onset_precision": 0.0,
            "onset_recall": 0.0,
            "onset_f1": 0.0,
            "onset_offset_f1": 0.0,
            "onset_offset_velocity_f1": 0.0,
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
    _, _, f1_vel, _ = mir_eval.transcription_velocity.precision_recall_f1_overlap(
        ref_int,
        ref_p,
        ref_v,
        est_int,
        est_p,
        est_v,
        onset_tolerance=onset_tolerance,
        offset_ratio=0.2,
        velocity_tolerance=velocity_tolerance,
    )
    return {
        "onset_precision": float(p_on),
        "onset_recall": float(r_on),
        "onset_f1": float(f1_on),
        "onset_offset_f1": float(f1_on_off),
        "onset_offset_velocity_f1": float(f1_vel),
    }


def evaluate_midi_pair(
    ref_midi: Path,
    est_midi: Path,
    onset_tolerance: float = 0.05,
    drums: bool = False,
    velocity_tolerance: float = 0.1,
) -> dict[str, float]:
    """Compute mir_eval transcription Precision/Recall/F1 for a reference vs estimated MIDI."""
    ref_int, ref_p, ref_v = _extract_notes_with_velocity(ref_midi, drums=drums)
    est_int, est_p, est_v = _extract_notes_with_velocity(est_midi, drums=drums)
    if drums:
        if ref_int.shape[0] == 0 or est_int.shape[0] == 0:
            return {
                "onset_precision": 0.0,
                "onset_recall": 0.0,
                "onset_f1": 0.0,
                "onset_offset_f1": 0.0,
            }
        p, r, f1 = mir_eval.onset.f_measure(ref_int[:, 0], est_int[:, 0], window=onset_tolerance)
        return {
            "onset_precision": float(p),
            "onset_recall": float(r),
            "onset_f1": float(f1),
            "onset_offset_f1": float(f1),
        }

    return _score_note_arrays(
        ref_int,
        ref_p,
        ref_v,
        est_int,
        est_p,
        est_v,
        onset_tolerance=onset_tolerance,
        velocity_tolerance=velocity_tolerance,
    )


def evaluate_drum_classes(
    ref_midi: Path,
    est_midi: Path,
    onset_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Evaluate drum transcription per GM drum class (kick, snare, hh, toms, crash, ride)."""

    def _collect_by_class(path: Path) -> dict[str, list[float]]:
        pm = pretty_midi.PrettyMIDI(str(path))
        by_cls: dict[str, list[float]] = {}
        for inst in pm.instruments:
            if not inst.is_drum:
                continue
            for note in inst.notes:
                cls = DRUM_CLASS_MAP.get(int(note.pitch), "other_drum")
                by_cls.setdefault(cls, []).append(float(note.start))
        for cls in by_cls:
            by_cls[cls].sort()
        return by_cls

    ref_by_cls = _collect_by_class(ref_midi)
    est_by_cls = _collect_by_class(est_midi)
    all_classes = sorted(set(ref_by_cls) | set(est_by_cls))

    per_class: dict[str, dict[str, float | int]] = {}
    macro_f1s: list[float] = []
    total_tp = 0
    total_ref = 0
    total_est = 0

    for cls in all_classes:
        ref_on = np.asarray(ref_by_cls.get(cls, []), dtype=np.float64)
        est_on = np.asarray(est_by_cls.get(cls, []), dtype=np.float64)
        n_ref = int(ref_on.size)
        n_est = int(est_on.size)
        total_ref += n_ref
        total_est += n_est

        if n_ref == 0 or n_est == 0:
            p = r = f1 = 0.0
            matched = 0
        else:
            matches = mir_eval.util.match_events(ref_on, est_on, window=onset_tolerance)
            matched = len(matches)
            p = matched / float(n_est)
            r = matched / float(n_ref)
            f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
        total_tp += matched

        per_class[cls] = {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "ref_count": n_ref,
            "est_count": n_est,
        }
        if n_ref > 0:
            macro_f1s.append(float(f1))

    micro_p = total_tp / float(total_est) if total_est > 0 else 0.0
    micro_r = total_tp / float(total_ref) if total_ref > 0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0.0 else 0.0
    macro_f1 = float(np.mean(macro_f1s)) if macro_f1s else 0.0
    overall = evaluate_midi_pair(ref_midi, est_midi, onset_tolerance=onset_tolerance, drums=True)

    return {
        "per_class": per_class,
        "macro_f1": macro_f1,
        "micro_f1": float(micro_f1),
        "class_agnostic_onset_f1": float(overall["onset_f1"]),
    }


def evaluate_multitrack_midi(
    ref_midi: Path,
    est_midi: Path,
    onset_tolerance: float = 0.05,
    velocity_tolerance: float = 0.1,
) -> dict[str, Any]:
    """Evaluate a multi-track MIDI pair per canonical instrument track plus drum classes."""
    per_track: dict[str, dict[str, float]] = {}
    onset_f1s: list[float] = []
    onset_offset_f1s: list[float] = []
    velocity_f1s: list[float] = []

    for track_kind in CANONICAL_TRACKS:
        ref_int, ref_p, ref_v = _extract_notes_with_velocity(
            ref_midi, drums=False, track_filter=track_kind
        )
        est_int, est_p, est_v = _extract_notes_with_velocity(
            est_midi, drums=False, track_filter=track_kind
        )
        if ref_int.shape[0] == 0 and est_int.shape[0] == 0:
            continue
        scores = _score_note_arrays(
            ref_int,
            ref_p,
            ref_v,
            est_int,
            est_p,
            est_v,
            onset_tolerance=onset_tolerance,
            velocity_tolerance=velocity_tolerance,
        )
        per_track[track_kind] = scores
        if ref_int.shape[0] > 0:
            onset_f1s.append(scores["onset_f1"])
            onset_offset_f1s.append(scores["onset_offset_f1"])
            velocity_f1s.append(scores["onset_offset_velocity_f1"])

    drum_scores = evaluate_drum_classes(ref_midi, est_midi, onset_tolerance=onset_tolerance)
    if drum_scores["per_class"]:
        onset_f1s.append(float(drum_scores["macro_f1"]))

    pooled = evaluate_midi_pair(
        ref_midi,
        est_midi,
        onset_tolerance=onset_tolerance,
        drums=False,
        velocity_tolerance=velocity_tolerance,
    )
    return {
        "per_track": per_track,
        "drums": drum_scores,
        "pooled_non_drum": pooled,
        "mean_track_onset_f1": float(np.mean(onset_f1s)) if onset_f1s else 0.0,
        "mean_track_onset_offset_f1": float(np.mean(onset_offset_f1s)) if onset_offset_f1s else 0.0,
        "mean_track_velocity_f1": float(np.mean(velocity_f1s)) if velocity_f1s else 0.0,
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


def evaluate_beats_and_downbeats(
    ref_beats_sec: list[float],
    est_beats_sec: list[float],
    ref_downbeats_sec: list[float] | None = None,
    est_downbeats_sec: list[float] | None = None,
    f_measure_threshold: float = 0.07,
) -> dict[str, float]:
    """Compute both Beat F1 and Downbeat F1 using mir_eval.beat."""
    out = evaluate_beats(ref_beats_sec, est_beats_sec, f_measure_threshold=f_measure_threshold)
    if ref_downbeats_sec is not None and est_downbeats_sec is not None:
        db = evaluate_beats(
            ref_downbeats_sec, est_downbeats_sec, f_measure_threshold=f_measure_threshold
        )
        out["downbeat_f1"] = db["beat_f1"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate estimated MIDI against reference MIDI.")
    parser.add_argument("ref_midi", type=Path)
    parser.add_argument("est_midi", type=Path)
    parser.add_argument("--onset-tolerance", type=float, default=0.05)
    parser.add_argument("--velocity-tolerance", type=float, default=0.1)
    parser.add_argument("--drums", action="store_true")
    parser.add_argument("--multitrack", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    scores: dict[str, Any]
    if args.multitrack:
        scores = evaluate_multitrack_midi(
            args.ref_midi,
            args.est_midi,
            onset_tolerance=args.onset_tolerance,
            velocity_tolerance=args.velocity_tolerance,
        )
    elif args.drums:
        scores = evaluate_drum_classes(
            args.ref_midi,
            args.est_midi,
            onset_tolerance=args.onset_tolerance,
        )
    else:
        scores = evaluate_midi_pair(
            args.ref_midi,
            args.est_midi,
            onset_tolerance=args.onset_tolerance,
            drums=False,
            velocity_tolerance=args.velocity_tolerance,
        )
    text = json.dumps(scores, indent=2)
    if args.out_json is not None:
        args.out_json.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
