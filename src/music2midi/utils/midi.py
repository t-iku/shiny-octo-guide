"""MIDI mapping constants, key signature conversion, and monotonic Auftakt TempoTickMapper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from music2midi.schemas.ir import TempoSegment, TimeSignatureEvent, TrackKind


@dataclass(frozen=True)
class TrackMidiSpec:
    """Default GM1 channel, program, and pitch-bend policy per track kind."""

    channel: int
    gm_program: int
    is_drum: bool
    default_bend_enabled: bool
    pitch_range: tuple[int, int]


TRACK_MIDI_SPECS: dict[TrackKind, TrackMidiSpec] = {
    "piano": TrackMidiSpec(
        channel=0,
        gm_program=0,
        is_drum=False,
        default_bend_enabled=False,
        pitch_range=(21, 108),
    ),
    "bass": TrackMidiSpec(
        channel=1,
        gm_program=33,
        is_drum=False,
        default_bend_enabled=True,
        pitch_range=(28, 67),
    ),
    "guitar": TrackMidiSpec(
        channel=2,
        gm_program=25,
        is_drum=False,
        default_bend_enabled=True,
        pitch_range=(40, 88),
    ),
    "vocals": TrackMidiSpec(
        channel=3,
        gm_program=52,
        is_drum=False,
        default_bend_enabled=True,
        pitch_range=(36, 84),
    ),
    "other": TrackMidiSpec(
        channel=4,
        gm_program=48,
        is_drum=False,
        default_bend_enabled=False,
        pitch_range=(24, 96),
    ),
    "drums": TrackMidiSpec(
        channel=9,
        gm_program=0,
        is_drum=True,
        default_bend_enabled=False,
        pitch_range=(27, 87),
    ),
}

PITCH_NAMES_SHARP: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)

# Canonical mido key signature names (avoiding unsupported enharmonic keys).
_MIDO_KEY_MAP: dict[str, str] = {
    "C major": "C",
    "C# major": "C#",
    "Db major": "Db",
    "D major": "D",
    "D# major": "Eb",
    "Eb major": "Eb",
    "E major": "E",
    "F major": "F",
    "F# major": "F#",
    "Gb major": "Gb",
    "G major": "G",
    "G# major": "Ab",
    "Ab major": "Ab",
    "A major": "A",
    "A# major": "Bb",
    "Bb major": "Bb",
    "B major": "B",
    "C minor": "Cm",
    "C# minor": "C#m",
    "Db minor": "C#m",
    "D minor": "Dm",
    "D# minor": "D#m",
    "Eb minor": "Ebm",
    "E minor": "Em",
    "F minor": "Fm",
    "F# minor": "F#m",
    "Gb minor": "F#m",
    "G minor": "Gm",
    "G# minor": "G#m",
    "Ab minor": "Abm",
    "A minor": "Am",
    "A# minor": "A#m",
    "Bb minor": "Bbm",
    "B minor": "Bm",
}

_MAJOR_INTERVALS = (0, 2, 4, 5, 7, 9, 11)
_MINOR_INTERVALS = (0, 2, 3, 5, 7, 8, 10)
_NOTE_TO_PC: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
}


def to_mido_key_signature(estimated_key: str) -> str:
    """Convert 'C major' / 'A minor' string into a valid mido key_signature value."""
    return _MIDO_KEY_MAP.get(estimated_key.strip(), "C")


def scale_pitch_classes(estimated_key: str) -> frozenset[int]:
    """Return the 7 pitch classes belonging to the given major/minor key."""
    parts = estimated_key.strip().split()
    if len(parts) != 2:
        return frozenset(range(12))
    root_name, mode = parts[0], parts[1].lower()
    root = _NOTE_TO_PC.get(root_name)
    if root is None:
        return frozenset(range(12))
    intervals = _MAJOR_INTERVALS if mode == "major" else _MINOR_INTERVALS
    return frozenset((root + iv) % 12 for iv in intervals)


def clamp_bpm(bpm: float) -> float:
    return float(max(30.0, min(300.0, bpm)))


class TempoTickMapper:
    """Monotonic piecewise-linear seconds <-> MIDI ticks converter (t=0.0s -> 0 Tick)."""

    def __init__(self, tempo_map: list[TempoSegment], ppq: int = 480) -> None:
        if not tempo_map:
            tempo_map = [TempoSegment(time_sec=0.0, tick=0, bpm=120.0)]
        ordered = sorted(tempo_map, key=lambda seg: (seg.time_sec, seg.tick))
        if ordered[0].time_sec > 0.0 or ordered[0].tick > 0:
            ordered.insert(0, TempoSegment(time_sec=0.0, tick=0, bpm=ordered[0].bpm))
        self.ppq = int(ppq)
        self.tempo_map = ordered
        self._times = np.array([seg.time_sec for seg in ordered], dtype=np.float64)
        self._ticks = np.array([seg.tick for seg in ordered], dtype=np.float64)
        self._bpms = np.array([seg.bpm for seg in ordered], dtype=np.float64)

    def sec_to_tick(self, time_sec: float) -> int:
        """Convert seconds >= 0.0 to a non-negative integer MIDI tick."""
        t = max(0.0, float(time_sec))
        if t == 0.0:
            return 0
        idx = int(np.searchsorted(self._times, t, side="right")) - 1
        idx = max(0, min(idx, len(self.tempo_map) - 1))
        t0 = self._times[idx]
        tick0 = self._ticks[idx]
        bpm = self._bpms[idx]
        ticks_per_sec = (bpm / 60.0) * float(self.ppq)
        val = tick0 + (t - t0) * ticks_per_sec
        return max(0, int(round(val)))

    def tick_to_sec(self, tick: int) -> float:
        """Convert non-negative MIDI tick back to seconds."""
        tk = max(0.0, float(tick))
        if tk == 0.0:
            return 0.0
        idx = int(np.searchsorted(self._ticks, tk, side="right")) - 1
        idx = max(0, min(idx, len(self.tempo_map) - 1))
        t0 = self._times[idx]
        tick0 = self._ticks[idx]
        bpm = self._bpms[idx]
        sec_per_tick = 60.0 / (bpm * float(self.ppq))
        return max(0.0, float(t0 + (tk - tick0) * sec_per_tick))

    def bpm_at_sec(self, time_sec: float) -> float:
        t = max(0.0, float(time_sec))
        idx = int(np.searchsorted(self._times, t, side="right")) - 1
        idx = max(0, min(idx, len(self.tempo_map) - 1))
        return float(self._bpms[idx])


def build_tempo_and_timesig_map(
    beats_sec: list[float],
    downbeats_sec: list[float],
    numerator: int,
    denominator: Literal[2, 4, 8, 16],
    tempo_mode: Literal["constant", "piecewise", "expressive"],
    ppq: int = 480,
    tempo_change_threshold_bpm: float = 1.5,
) -> tuple[list[TempoSegment], list[TimeSignatureEvent]]:
    """Build monotonic non-negative TempoSegment and TimeSignatureEvent lists with Auftakt sync.

    Guarantees t=0.0s maps strictly to tick=0 and that the first downbeat d_1 (when > 0.02s)
    lands exactly on a DAW bar boundary using a pickup time signature when needed.
    """
    clean_beats = sorted(t for t in beats_sec if t >= 0.0 and np.isfinite(t))
    clean_downbeats = sorted(t for t in downbeats_sec if t >= 0.0 and np.isfinite(t))

    if len(clean_beats) < 2:
        return (
            [TempoSegment(time_sec=0.0, tick=0, bpm=120.0)],
            [
                TimeSignatureEvent(
                    time_sec=0.0, tick=0, numerator=numerator, denominator=denominator
                )
            ],
        )

    ibis = np.diff(np.array(clean_beats, dtype=np.float64))
    raw_bpms = np.array([60.0 / d if d > 1e-4 else 120.0 for d in ibis], dtype=np.float64)
    valid_mask = (raw_bpms >= 30.0) & (raw_bpms <= 300.0)
    median_bpm = clamp_bpm(float(np.median(raw_bpms[valid_mask]))) if np.any(valid_mask) else 120.0

    quarter_per_beat = 4.0 / float(denominator) if denominator >= 8 and numerator % 3 == 0 else 1.0
    ticks_per_beat = int(round(ppq * quarter_per_beat))
    unit_ticks = int(round(ppq * (4.0 / float(denominator))))

    first_db = clean_downbeats[0] if clean_downbeats else clean_beats[0]
    time_sigs: list[TimeSignatureEvent] = []
    tempo_knots: list[tuple[float, int, float]] = []

    if first_db > 0.02:
        # Compute lead-in BPM from initial beat interval or median.
        lead_bpm = median_bpm
        est_units = first_db * (lead_bpm / 60.0) * (float(denominator) / 4.0)
        unit_beats = max(1, int(round(est_units)))
        d1_tick = unit_beats * unit_ticks
        lead_bpm_exact = clamp_bpm((float(d1_tick) / float(ppq)) * 60.0 / first_db)
        tempo_knots.append((0.0, 0, lead_bpm_exact))

        pickup_rem = unit_beats % numerator
        if pickup_rem != 0:
            time_sigs.append(
                TimeSignatureEvent(
                    time_sec=0.0,
                    tick=0,
                    numerator=pickup_rem,
                    denominator=denominator,
                )
            )
            time_sigs.append(
                TimeSignatureEvent(
                    time_sec=first_db,
                    tick=d1_tick,
                    numerator=numerator,
                    denominator=denominator,
                )
            )
        else:
            time_sigs.append(
                TimeSignatureEvent(
                    time_sec=0.0,
                    tick=0,
                    numerator=numerator,
                    denominator=denominator,
                )
            )
        anchor_time = first_db
        anchor_tick = d1_tick
    else:
        tempo_knots.append((0.0, 0, median_bpm))
        time_sigs.append(
            TimeSignatureEvent(
                time_sec=0.0,
                tick=0,
                numerator=numerator,
                denominator=denominator,
            )
        )
        anchor_time = 0.0
        anchor_tick = 0

    if tempo_mode == "constant":
        # Re-anchor smoothly with a single constant median BPM if no pickup offset exists.
        if first_db <= 0.02:
            return [TempoSegment(time_sec=0.0, tick=0, bpm=median_bpm)], time_sigs
        return (
            [
                TempoSegment(time_sec=0.0, tick=0, bpm=tempo_knots[0][2]),
                TempoSegment(time_sec=anchor_time, tick=anchor_tick, bpm=median_bpm),
            ],
            time_sigs,
        )

    # Filter beats starting at or after anchor_time for post-anchor tempo tracking.
    post_beats = [t for t in clean_beats if t >= anchor_time - 0.02]
    if not post_beats or abs(post_beats[0] - anchor_time) > 0.02:
        post_beats.insert(0, anchor_time)
    else:
        post_beats[0] = anchor_time

    if len(post_beats) < 2:
        early_segments = [TempoSegment(time_sec=t, tick=tk, bpm=b) for t, tk, b in tempo_knots]
        if anchor_time > 0.0:
            early_segments.append(
                TempoSegment(time_sec=anchor_time, tick=anchor_tick, bpm=median_bpm)
            )
        return early_segments, time_sigs

    # Compute exact beat ticks from anchor_tick forward.
    beat_ticks = [anchor_tick + i * ticks_per_beat for i in range(len(post_beats))]

    def _exact_span_bpm(i_start: int, i_end: int) -> float:
        dt_span = post_beats[i_end] - post_beats[i_start]
        if dt_span <= 1e-4:
            return median_bpm
        d_ticks = beat_ticks[i_end] - beat_ticks[i_start]
        return (float(d_ticks) / float(ppq)) * 60.0 / dt_span

    def _span_max_drift_ticks(i_start: int, i_end: int, span_bpm: float) -> float:
        if i_end <= i_start + 1:
            return 0.0
        t0 = post_beats[i_start]
        tk0 = float(beat_ticks[i_start])
        ticks_per_sec = (span_bpm / 60.0) * float(ppq)
        max_err = 0.0
        for j in range(i_start + 1, i_end):
            pred_tk = tk0 + (post_beats[j] - t0) * ticks_per_sec
            err = abs(pred_tk - float(beat_ticks[j]))
            if err > max_err:
                max_err = err
        return max_err

    if tempo_mode == "expressive":
        for i in range(len(post_beats) - 1):
            dt = post_beats[i + 1] - post_beats[i]
            if dt <= 1e-4:
                continue
            seg_bpm = clamp_bpm(_exact_span_bpm(i, i + 1))
            t_cur = post_beats[i]
            tk_cur = beat_ticks[i]
            if tempo_knots and abs(t_cur - tempo_knots[-1][0]) < 1e-4:
                tempo_knots[-1] = (t_cur, tk_cur, seg_bpm)
            elif tk_cur > tempo_knots[-1][1]:
                tempo_knots.append((t_cur, tk_cur, seg_bpm))
    else:
        # piecewise: bar-level drift-bounded exact-tick segmentation.
        # Merges consecutive bars into a single tempo segment only while every intermediate
        # beat stays within max_drift_ticks (1/32 beat) of its exact grid tick AND bar-level
        # tempo stays within tempo_change_threshold_bpm.
        bar_len = max(1, numerator if denominator <= 4 else max(1, numerator // 3))
        max_drift_ticks = max(1.0, float(ticks_per_beat) / 32.0)
        n_beats = len(post_beats)
        seg_start = 0

        while seg_start < n_beats - 1:
            first_bar_end = min(n_beats - 1, seg_start + bar_len)
            best_end = first_bar_end
            best_raw_bpm = _exact_span_bpm(seg_start, first_bar_end)
            best_bpm = clamp_bpm(best_raw_bpm)

            if _span_max_drift_ticks(seg_start, first_bar_end, best_bpm) > max_drift_ticks:
                # Sharp tempo change inside a single bar: step beat-by-beat within this bar.
                best_end = seg_start + 1
                best_bpm = clamp_bpm(_exact_span_bpm(seg_start, best_end))
                for cand in range(seg_start + 2, first_bar_end + 1):
                    cand_bpm = clamp_bpm(_exact_span_bpm(seg_start, cand))
                    if _span_max_drift_ticks(seg_start, cand, cand_bpm) <= max_drift_ticks:
                        best_end = cand
                        best_bpm = cand_bpm
                    else:
                        break
            else:
                # Greedily extend across subsequent bars while drift and BPM delta stay bounded.
                prev_bar_end = first_bar_end
                while prev_bar_end < n_beats - 1:
                    cand_end = min(n_beats - 1, prev_bar_end + bar_len)
                    next_bar_bpm = clamp_bpm(_exact_span_bpm(prev_bar_end, cand_end))
                    if abs(next_bar_bpm - best_bpm) >= tempo_change_threshold_bpm:
                        break
                    cand_bpm = clamp_bpm(_exact_span_bpm(seg_start, cand_end))
                    if _span_max_drift_ticks(seg_start, cand_end, cand_bpm) > max_drift_ticks:
                        break
                    best_end = cand_end
                    best_bpm = cand_bpm
                    prev_bar_end = cand_end

            t_cur = post_beats[seg_start]
            tk_cur = beat_ticks[seg_start]
            if tempo_knots and abs(t_cur - tempo_knots[-1][0]) < 1e-4:
                tempo_knots[-1] = (t_cur, tk_cur, best_bpm)
            elif tk_cur > tempo_knots[-1][1]:
                tempo_knots.append((t_cur, tk_cur, best_bpm))
            seg_start = best_end

    # Assemble strictly monotonic TempoSegments while preserving exact knot ticks.
    # For every span (prev -> cur), verify that prev_bpm maps prev_time -> t_k to tk_k
    # without cumulative drift; only adjust tick if BPM had to be clamped to [30, 300].
    segments: list[TempoSegment] = []
    running_tick = 0
    prev_time = 0.0
    prev_bpm = clamp_bpm(tempo_knots[0][2])
    for i, (t_k, tk_k, bpm_k) in enumerate(tempo_knots):
        clamped_bpm_k = clamp_bpm(bpm_k)
        if i == 0:
            segments.append(TempoSegment(time_sec=0.0, tick=0, bpm=clamped_bpm_k))
            prev_time = 0.0
            running_tick = 0
            prev_bpm = clamped_bpm_k
            continue
        if t_k <= prev_time:
            continue
        dt = t_k - prev_time
        if tk_k > running_tick:
            raw_span_bpm = (float(tk_k - running_tick) / float(ppq)) * 60.0 / dt
            exact_span_bpm = clamp_bpm(raw_span_bpm)
            if abs(exact_span_bpm - raw_span_bpm) <= 1e-6:
                segments[-1] = TempoSegment(
                    time_sec=segments[-1].time_sec,
                    tick=segments[-1].tick,
                    bpm=exact_span_bpm,
                )
                running_tick = tk_k
            else:
                delta_ticks = max(1, int(round(dt * (exact_span_bpm / 60.0) * float(ppq))))
                segments[-1] = TempoSegment(
                    time_sec=segments[-1].time_sec,
                    tick=segments[-1].tick,
                    bpm=exact_span_bpm,
                )
                running_tick += delta_ticks
        else:
            delta_ticks = max(1, int(round(dt * (prev_bpm / 60.0) * float(ppq))))
            running_tick += delta_ticks
        segments.append(TempoSegment(time_sec=t_k, tick=running_tick, bpm=clamped_bpm_k))
        prev_time = t_k
        prev_bpm = clamped_bpm_k

    # Align TimeSignatureEvent ticks with final tempo segments.
    mapper = TempoTickMapper(segments, ppq=ppq)
    aligned_ts: list[TimeSignatureEvent] = []
    for ts in time_sigs:
        if ts.time_sec <= 0.0:
            aligned_ts.append(ts.model_copy(update={"tick": 0}))
        else:
            aligned_ts.append(
                ts.model_copy(update={"tick": max(1, mapper.sec_to_tick(ts.time_sec))})
            )

    return segments, aligned_ts


def compute_bar_lines_sec(beat_grid_downbeats: list[float], duration_sec: float) -> list[float]:
    """Return sorted unique bar line timestamps within [0, duration_sec]."""
    bars = [round(t, 4) for t in beat_grid_downbeats if 0.0 <= t <= duration_sec]
    if not bars:
        return [0.0]
    return sorted(set(bars))
