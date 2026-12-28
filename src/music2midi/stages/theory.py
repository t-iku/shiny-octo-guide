"""Optional music-theoretic refinement engine (Steps 1-3) for Stage 5 post-processing.

Step 1 (Harmony & Voice Leading):
  - Symbolic + acoustic hybrid chord progression estimation with functional-harmony Viterbi DP.
  - Sliding-window local key & modulation tracking (supporting harmonic/melodic minor degrees).
  - 4-tier pitch role evaluation (chord tone -> scale/tension -> passing/neighbor/suspension ->
    isolated dissonant ghost) with confidence-gated voice-leading snap & ghost suppression.
  - Chord-boundary harmonic bleed trimming and piano CC64 sustain re-pedaling.

Step 2 (Instrument Idiom & Physical Playing Constraints):
  - Guitar 6-string polyphony cap, standard-tuning fretboard assignment, hand-span constraint,
    and per-string monophonic re-pluck trimming.
  - Drums 4-limb concurrency constraint (2 hands + 2 feet) and simultaneous Hi-Hat exclusivity.
  - Vocals & Bass Viterbi melodic leap smoothing to fold isolated harmonic/octave spikes.

Step 3 (Ensemble Sync, Metrical Hierarchy Groove & Musical Duration Normalization):
  - Ensemble Kick (GM 36) x Bass onset phase locking within a configurable pocket window.
  - Swing-ratio estimation & Lerdahl-Jackendoff metrical-hierarchy onset quantization.
  - Musical note-duration (legato & clean rhythmic gate) normalization in tick space.
  - Metrical & phrase-envelope velocity outlier smoothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from music2midi.config import TheoryConfig
from music2midi.schemas.ir import (
    BeatGrid,
    ChordSegment,
    ControlEvent,
    NoteEvent,
    PitchBendPoint,
    TimeSignatureEvent,
    TrackKind,
)
from music2midi.stages.transcribe.bass import monophonize_notes
from music2midi.utils.midi import PITCH_NAMES_SHARP, TRACK_MIDI_SPECS, scale_pitch_classes

# Krumhansl-Schmuckler key profiles
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

# Expanded chord templates (root at pitch class 0 = C)
CHORD_QUALITIES: tuple[tuple[str, tuple[int, ...], tuple[float, ...]], ...] = (
    ("", (0, 4, 7), (1.0, 0.9, 0.85)),
    ("m", (0, 3, 7), (1.0, 0.9, 0.85)),
    ("7", (0, 4, 7, 10), (1.0, 0.88, 0.8, 0.78)),
    ("m7", (0, 3, 7, 10), (1.0, 0.88, 0.8, 0.78)),
    ("maj7", (0, 4, 7, 11), (1.0, 0.88, 0.8, 0.76)),
    ("dim", (0, 3, 6), (1.0, 0.88, 0.85)),
    ("sus4", (0, 5, 7), (1.0, 0.86, 0.84)),
)

_NOTE_NAME_TO_PC: dict[str, int] = {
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

_TRACK_HARMONY_WEIGHTS: dict[TrackKind, float] = {
    "piano": 1.25,
    "guitar": 1.10,
    "other": 0.90,
    "bass": 1.30,
    "vocals": 0.65,
    "drums": 0.0,
}

# Standard 6-string guitar open-string MIDI pitches: E2, A2, D3, G3, B3, E4
_GUITAR_OPEN_STRINGS: tuple[int, ...] = (40, 45, 50, 55, 59, 64)
_GUITAR_MAX_FRET = 24

# Drum GM pitch groups for 4-limb constraints
_DRUM_FOOT_PITCHES: frozenset[int] = frozenset({35, 36, 44})
_DRUM_HIHAT_CONFLICT: frozenset[int] = frozenset({42, 46})


@dataclass
class HarmonyWindow:
    """Local harmonic and tonal context over a time span [start_sec, end_sec)."""

    start_sec: float
    end_sec: float
    chord_label: str
    root_pc: int | None
    quality: str
    chord_pcs: frozenset[int]
    local_key: str
    scale_pcs: frozenset[int]
    extended_scale_pcs: frozenset[int]


@dataclass
class TheoryDiagnostics:
    """Aggregated counters of music-theoretic refinements applied during Stage 5."""

    applied_steps: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)

    def inc(self, key: str, delta: int = 1) -> None:
        if delta > 0:
            self.stats[key] = self.stats.get(key, 0) + delta


def parse_chord_label(label: str) -> tuple[int | None, str, frozenset[int]]:
    """Parse a chord string (e.g. 'Cmaj7', 'F#m7', 'Gsus4', 'N') into (root_pc, quality, pcs)."""
    text = label.strip()
    if not text or text == "N":
        return None, "", frozenset()

    root_str = text[0].upper()
    rest = text[1:]
    if rest.startswith(("#", "b")):
        root_str += rest[0]
        rest = rest[1:]
    root_pc = _NOTE_NAME_TO_PC.get(root_str)
    if root_pc is None:
        return None, "", frozenset()

    for qual, intervals, _ in CHORD_QUALITIES:
        if rest == qual:
            pcs = frozenset((root_pc + iv) % 12 for iv in intervals)
            return root_pc, qual, pcs

    # Fallback for basic major/minor prefixes
    if rest.startswith("m") and not rest.startswith("maj"):
        return root_pc, "m", frozenset((root_pc + iv) % 12 for iv in (0, 3, 7))
    return root_pc, "", frozenset((root_pc + iv) % 12 for iv in (0, 4, 7))


def _extended_scale_pcs(key_name: str) -> tuple[frozenset[int], frozenset[int]]:
    """Return (strict_diatonic_pcs, extended_pcs_with_harmonic_melodic_minor)."""
    base = scale_pitch_classes(key_name)
    parts = key_name.strip().split()
    if len(parts) != 2:
        return base, base
    root = _NOTE_NAME_TO_PC.get(parts[0])
    mode = parts[1].lower()
    if root is None:
        return base, base
    if mode == "minor":
        # Allow harmonic/melodic minor raised 6th (+9) and leading-tone raised 7th (+11).
        ext = frozenset(set(base) | {(root + 9) % 12, (root + 11) % 12})
        return base, ext
    return base, base


def _fifth_circle_distance(pc_a: int, pc_b: int) -> int:
    """Shortest distance on the circle of fifths between two pitch classes (0..6)."""
    pos_a = (pc_a * 7) % 12
    pos_b = (pc_b * 7) % 12
    diff = abs(pos_a - pos_b)
    return min(diff, 12 - diff)


# ============================================================================
# STEP 1: Hybrid Viterbi Harmony, Local Key, Voice-Leading Pitch & Bleed Trim
# ============================================================================


def _build_harmony_boundaries(beat_grid: BeatGrid) -> list[float]:
    dur = max(0.05, float(beat_grid.duration_sec))
    if len(beat_grid.downbeats_sec) >= 2:
        pts = sorted(
            {0.0, dur} | {float(t) for t in beat_grid.downbeats_sec if 0.05 < float(t) < dur - 0.05}
        )
        # Subdivide unusually long bars (> 2.6 s) at midpoint beat if available
        refined: list[float] = [pts[0]]
        beats_arr = np.array(beat_grid.beats_sec, dtype=np.float64)
        for a, b in zip(pts[:-1], pts[1:], strict=False):
            if b - a > 2.6 and beats_arr.size > 0:
                mid = 0.5 * (a + b)
                inside = beats_arr[(beats_arr > a + 0.25) & (beats_arr < b - 0.25)]
                if inside.size > 0:
                    split_pt = float(inside[int(np.argmin(np.abs(inside - mid)))])
                    refined.append(split_pt)
            refined.append(b)
        return sorted(set(refined))

    if len(beat_grid.beats_sec) >= 4:
        step = 2
        selected = [beat_grid.beats_sec[i] for i in range(0, len(beat_grid.beats_sec), step)]
        pts = sorted({0.0, dur} | {float(t) for t in selected if 0.05 < float(t) < dur - 0.05})
        return pts

    # Fallback fixed 1.5s windows for beatless audio
    n_win = max(1, int(round(dur / 1.5)))
    return [float(x) for x in np.linspace(0.0, dur, n_win + 1)]


def _build_chord_state_bank() -> tuple[list[tuple[int, str, str, frozenset[int]]], np.ndarray]:
    states: list[tuple[int, str, str, frozenset[int]]] = []
    templates: list[np.ndarray] = []
    for root in range(12):
        root_name = PITCH_NAMES_SHARP[root]
        for qual, intervals, weights in CHORD_QUALITIES:
            vec = np.zeros(12, dtype=np.float64)
            for iv, w in zip(intervals, weights, strict=False):
                vec[(root + iv) % 12] = w
            vec /= max(1e-8, float(np.linalg.norm(vec)))
            pcs = frozenset((root + iv) % 12 for iv in intervals)
            states.append((root, qual, f"{root_name}{qual}", pcs))
            templates.append(vec)
    return states, np.vstack(templates)


_CHORD_STATES, _CHORD_TEMPLATE_MATRIX = _build_chord_state_bank()


def _build_chord_transition_log_probs() -> np.ndarray:
    n_states = len(_CHORD_STATES)
    log_trans = np.zeros((n_states, n_states), dtype=np.float64)
    for i, (r1, q1, _, pcs1) in enumerate(_CHORD_STATES):
        for j, (r2, q2, _, pcs2) in enumerate(_CHORD_STATES):
            if i == j:
                score = 0.55  # Harmonic inertia against single-segment jitter
            else:
                d5 = _fifth_circle_distance(r1, r2)
                shared = len(pcs1 & pcs2)
                score = -0.25 * float(d5) + 0.12 * float(shared)
                # Dominant resolution V(7) -> I / i (down a fifth: r1 - r2 == 7 mod 12)
                if (r1 - r2) % 12 == 7 and q1 in ("7", "", "sus4"):
                    score += 0.48
                # Subdominant -> Dominant (IV -> V or ii -> V)
                if (r2 - r1) % 12 == 7 and q1 in ("m", "m7"):
                    score += 0.30
                if (r2 - r1) % 12 == 2 and q2 in ("7", ""):
                    score += 0.22
                # Penalize complex qualities slightly unless acoustically/symbolically justified
                if q2 in ("dim", "sus4"):
                    score -= 0.18
            log_trans[i, j] = score
    return log_trans


_CHORD_TRANS_MATRIX = _build_chord_transition_log_probs()


def _estimate_local_keys_viterbi(
    pc_profiles: np.ndarray,
    global_key: str,
    window_bars: int,
) -> list[str]:
    """Track local keys across segments using sliding-window KS correlation + Viterbi penalty."""
    n_seg = pc_profiles.shape[0]
    if n_seg == 0:
        return []

    key_names: list[str] = []
    key_templates: list[np.ndarray] = []
    for root in range(12):
        rname = PITCH_NAMES_SHARP[root]
        maj = np.roll(_KS_MAJOR, root)
        maj = (maj - np.mean(maj)) / max(1e-8, float(np.std(maj)))
        min_t = np.roll(_KS_MINOR, root)
        min_t = (min_t - np.mean(min_t)) / max(1e-8, float(np.std(min_t)))
        key_names.append(f"{rname} major")
        key_templates.append(maj)
        key_names.append(f"{rname} minor")
        key_templates.append(min_t)
    tmpl_mat = np.vstack(key_templates)  # (24, 12)
    n_keys = len(key_names)

    half_w = max(0, window_bars // 2)
    emissions = np.zeros((n_seg, n_keys), dtype=np.float64)
    global_idx = key_names.index(global_key) if global_key in key_names else -1

    for t in range(n_seg):
        lo = max(0, t - half_w)
        hi = min(n_seg, t + half_w + 1)
        win_vec = np.sum(pc_profiles[lo:hi], axis=0)
        if float(np.sum(win_vec)) <= 1e-6 or float(np.std(win_vec)) <= 1e-6:
            if global_idx >= 0:
                emissions[t, global_idx] = 0.5
            continue
        norm_v = (win_vec - np.mean(win_vec)) / float(np.std(win_vec))
        corr = (tmpl_mat @ norm_v) / 12.0
        emissions[t] = corr
        if global_idx >= 0:
            emissions[t, global_idx] += 0.08  # Gentle tie-breaker toward global key

    # Viterbi decoding with modulation penalty so single borrowed chords don't trigger key flips
    trans = np.full((n_keys, n_keys), -0.65, dtype=np.float64)
    for i in range(n_keys):
        trans[i, i] = 0.0
        r_i, m_i = i // 2, i % 2
        for j in range(n_keys):
            if i == j:
                continue
            r_j, m_j = j // 2, j % 2
            # Relative major/minor or parallel major/minor or fifth-related modulation is smoother
            if (m_i == 0 and m_j == 1 and (r_i - r_j) % 12 == 3) or (
                m_i == 1 and m_j == 0 and (r_j - r_i) % 12 == 3
            ):
                trans[i, j] = -0.35
            elif r_i == r_j or _fifth_circle_distance(r_i, r_j) == 1:
                trans[i, j] = -0.45

    dp = np.zeros((n_seg, n_keys), dtype=np.float64)
    back = np.zeros((n_seg, n_keys), dtype=np.int32)
    dp[0] = emissions[0]
    for t in range(1, n_seg):
        scores = dp[t - 1][:, None] + trans
        best_prev = np.argmax(scores, axis=0)
        dp[t] = emissions[t] + scores[best_prev, np.arange(n_keys)]
        back[t] = best_prev

    path = [0] * n_seg
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(n_seg - 2, -1, -1):
        path[t] = int(back[t + 1, path[t + 1]])
    return [key_names[k] for k in path]


def estimate_hybrid_harmony(
    track_notes: dict[TrackKind, list[NoteEvent]],
    beat_grid: BeatGrid,
    config: TheoryConfig,
) -> tuple[list[HarmonyWindow], list[ChordSegment]]:
    """Estimate local keys and functional chord progression from multi-track IR + BeatGrid prior."""
    boundaries = _build_harmony_boundaries(beat_grid)
    n_seg = max(0, len(boundaries) - 1)
    if n_seg == 0:
        return [], list(beat_grid.chords)

    pc_obs = np.zeros((n_seg, 12), dtype=np.float64)
    bass_obs = np.zeros((n_seg, 12), dtype=np.float64)
    has_symbolic = np.zeros(n_seg, dtype=bool)

    # 1. Incorporate Stage 2 acoustic chroma chord estimates as soft prior
    for seg_idx in range(n_seg):
        s0, s1 = boundaries[seg_idx], boundaries[seg_idx + 1]
        for ch_seg in beat_grid.chords:
            ovl = min(s1, ch_seg.end_sec) - max(s0, ch_seg.start_sec)
            if ovl <= 0.0:
                continue
            r_pc, _, pcs = parse_chord_label(ch_seg.chord)
            if r_pc is not None and pcs:
                for pc in pcs:
                    pc_obs[seg_idx, pc] += 0.35 * ovl
                bass_obs[seg_idx, r_pc] += 0.25 * ovl

    # 2. Accumulate multi-track symbolic note evidence
    for track_name, notes in track_notes.items():
        w_track = _TRACK_HARMONY_WEIGHTS.get(track_name, 0.0)
        if w_track <= 0.0 or not notes:
            continue
        for n in notes:
            if n.is_drum:
                continue
            n_weight = w_track * float(n.confidence) * (0.4 + 0.6 * (float(n.velocity) / 127.0))
            pc = n.pitch % 12
            for seg_idx in range(n_seg):
                s0, s1 = boundaries[seg_idx], boundaries[seg_idx + 1]
                if n.onset_sec >= s1:
                    continue
                if n.offset_sec <= s0:
                    break
                ovl = min(s1, n.offset_sec) - max(s0, n.onset_sec)
                if ovl <= 0.0:
                    continue
                has_symbolic[seg_idx] = True
                # Accentuate notes attacking near segment downbeat
                onset_bonus = 1.25 if abs(n.onset_sec - s0) <= 0.08 else 1.0
                contrib = ovl * n_weight * onset_bonus
                pc_obs[seg_idx, pc] += contrib
                if track_name == "bass" or (track_name == "piano" and n.pitch < 48):
                    bass_obs[seg_idx, pc] += contrib * (1.35 if track_name == "bass" else 0.85)

    local_keys = _estimate_local_keys_viterbi(
        pc_obs,
        global_key=beat_grid.estimated_key,
        window_bars=config.local_key_window_bars,
    )

    n_states = len(_CHORD_STATES)
    emissions = np.zeros((n_seg, n_states), dtype=np.float64)
    active_seg = np.zeros(n_seg, dtype=bool)

    for t in range(n_seg):
        vec = pc_obs[t]
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-5:
            continue
        active_seg[t] = True
        unit_vec = vec / norm
        sim = _CHORD_TEMPLATE_MATRIX @ unit_vec  # (n_states,)

        b_vec = bass_obs[t]
        b_sum = float(np.sum(b_vec))
        b_norm = b_vec / b_sum if b_sum > 1e-5 else np.zeros(12, dtype=np.float64)

        _, ext_key_pcs = _extended_scale_pcs(local_keys[t])
        for s_idx, (root_pc, qual, _, pcs) in enumerate(_CHORD_STATES):
            bonus = 0.28 * float(b_norm[root_pc])
            # Slight diatonic prior toward chords fitting the local key
            in_key_ratio = float(len(pcs & ext_key_pcs)) / float(len(pcs))
            bonus += 0.12 * in_key_ratio
            if qual in ("7", "m7", "maj7"):
                bonus -= 0.04  # Require genuine 7th evidence over plain triad
            elif qual in ("dim", "sus4"):
                bonus -= 0.07
            emissions[t, s_idx] = 2.2 * float(sim[s_idx]) + bonus

    chosen_indices = [-1] * n_seg
    if config.harmony_viterbi_smooth and np.any(active_seg):
        dp = np.zeros((n_seg, n_states), dtype=np.float64)
        back = np.zeros((n_seg, n_states), dtype=np.int32)
        dp[0] = emissions[0]
        for t in range(1, n_seg):
            scores = dp[t - 1][:, None] + _CHORD_TRANS_MATRIX
            best_prev = np.argmax(scores, axis=0)
            dp[t] = emissions[t] + scores[best_prev, np.arange(n_states)]
            back[t] = best_prev
        last = int(np.argmax(dp[-1]))
        path = [0] * n_seg
        path[-1] = last
        for t in range(n_seg - 2, -1, -1):
            path[t] = int(back[t + 1, path[t + 1]])
        for t in range(n_seg):
            if active_seg[t] and float(np.max(emissions[t])) >= 0.65:
                chosen_indices[t] = path[t]
    else:
        for t in range(n_seg):
            if active_seg[t] and float(np.max(emissions[t])) >= 0.65:
                chosen_indices[t] = int(np.argmax(emissions[t]))

    windows: list[HarmonyWindow] = []
    chord_segments: list[ChordSegment] = []
    for t in range(n_seg):
        s0, s1 = boundaries[t], boundaries[t + 1]
        lkey = local_keys[t] if t < len(local_keys) else beat_grid.estimated_key
        base_pcs, ext_pcs = _extended_scale_pcs(lkey)
        idx = chosen_indices[t]
        w_root_pc: int | None
        if idx >= 0:
            w_root_pc, qual, label, chord_pcs = _CHORD_STATES[idx]
        else:
            w_root_pc, qual, label, chord_pcs = None, "", "N", frozenset()
        windows.append(
            HarmonyWindow(
                start_sec=s0,
                end_sec=s1,
                chord_label=label,
                root_pc=w_root_pc,
                quality=qual,
                chord_pcs=chord_pcs,
                local_key=lkey,
                scale_pcs=base_pcs,
                extended_scale_pcs=ext_pcs,
            )
        )
        chord_segments.append(ChordSegment(start_sec=s0, end_sec=s1, chord=label))

    return windows, chord_segments


def _lookup_harmony_window(
    windows: list[HarmonyWindow],
    time_sec: float,
) -> HarmonyWindow | None:
    if not windows:
        return None
    for w in windows:
        if w.start_sec <= time_sec < w.end_sec:
            return w
    return windows[-1] if time_sec >= windows[-1].start_sec else windows[0]


def _is_strong_beat(time_sec: float, beat_grid: BeatGrid, tol_sec: float = 0.055) -> bool:
    for db in beat_grid.downbeats_sec:
        if abs(time_sec - db) <= tol_sec:
            return True
    for b in beat_grid.beats_sec:
        if abs(time_sec - b) <= tol_sec * 0.8:
            return True
    return False


def _is_resolved_non_chord_tone(
    idx: int,
    ordered: list[NoteEvent],
    win: HarmonyWindow,
    strong_beat: bool,
) -> bool:
    """Return True if note acts as a stepwise passing tone, neighbor tone, or suspension."""
    cur = ordered[idx]
    dur = cur.offset_sec - cur.onset_sec
    prev_n = ordered[idx - 1] if idx > 0 else None
    next_n = ordered[idx + 1] if idx + 1 < len(ordered) else None

    # Find nearest melodic neighbors that don't start at the exact same chord onset
    for k in range(idx - 1, -1, -1):
        if ordered[k].onset_sec < cur.onset_sec - 0.02:
            prev_n = ordered[k]
            break
    for k in range(idx + 1, len(ordered)):
        if ordered[k].onset_sec > cur.onset_sec + 0.02:
            next_n = ordered[k]
            break

    # Passing or neighbor motion: approached stepwise (<= 2 semitones) and resolved stepwise
    if prev_n is not None and next_n is not None:
        gap_in = cur.onset_sec - prev_n.offset_sec
        gap_out = next_n.onset_sec - cur.offset_sec
        diff_in = cur.pitch - prev_n.pitch
        diff_out = next_n.pitch - cur.pitch
        step_in = abs(diff_in)
        step_out = abs(diff_out)
        is_unidirectional_chromatic = diff_in == diff_out and step_in == 1 and dur <= 0.30
        next_in_harmony = (next_n.pitch % 12) in (win.chord_pcs | win.extended_scale_pcs)
        if (
            (not strong_beat or is_unidirectional_chromatic)
            and dur <= 0.45
            and gap_in <= 0.15
            and gap_out <= 0.15
            and 1 <= step_in <= 2
            and 1 <= step_out <= 2
            and next_in_harmony
        ):
            return True

    # Suspension / appoggiatura: resolves by 1-2 semitones into a chord tone shortly after
    if next_n is not None and win.chord_pcs:
        gap_out = next_n.onset_sec - cur.offset_sec
        step_out = abs(next_n.pitch - cur.pitch)
        if (
            dur <= 0.55
            and gap_out <= 0.10
            and 1 <= step_out <= 2
            and (next_n.pitch % 12) in win.chord_pcs
            and cur.confidence >= 0.42
        ):
            return True

    return False


def _has_semitone_clash(pc: int, target_pcs: frozenset[int]) -> bool:
    return any(((pc - t) % 12) in (1, 11) for t in target_pcs)


def apply_harmonic_pitch_correction(
    notes: list[NoteEvent],
    track_name: TrackKind,
    windows: list[HarmonyWindow],
    beat_grid: BeatGrid,
    config: TheoryConfig,
    diag: TheoryDiagnostics,
) -> list[NoteEvent]:
    """Evaluate notes on 4-tier harmonic hierarchy and snap/prune low-confidence pitch errors."""
    if not notes or track_name == "drums" or not windows:
        return list(notes)

    lo_p, hi_p = TRACK_MIDI_SPECS[track_name].pitch_range
    ordered = sorted(notes, key=lambda n: (n.onset_sec, n.pitch))
    result: list[NoteEvent] = []

    for idx, n in enumerate(ordered):
        if n.confidence >= config.protect_confidence_threshold:
            result.append(n)
            continue

        win = _lookup_harmony_window(windows, 0.5 * (n.onset_sec + n.offset_sec))
        if win is None:
            result.append(n)
            continue

        pc = n.pitch % 12
        # Tier 1: Chord tone
        if pc in win.chord_pcs:
            result.append(n)
            continue

        # Tier 2: Diatonic / extended local scale tone (unless clashing harshly on low conf)
        clashes_chord = bool(win.chord_pcs) and _has_semitone_clash(pc, win.chord_pcs)
        if pc in win.extended_scale_pcs and not (
            clashes_chord and n.confidence < config.snap_confidence_threshold * 0.75
        ):
            result.append(n)
            continue

        # Tier 3: Resolved passing / neighbor / suspension non-chord tone
        strong = _is_strong_beat(n.onset_sec, beat_grid)
        if _is_resolved_non_chord_tone(idx, ordered, win, strong_beat=strong):
            result.append(n)
            continue

        # Tier 4: Isolated out-of-harmony / clashing note
        if n.confidence >= config.snap_confidence_threshold:
            result.append(n)
            continue

        # Check if simultaneous chord tone already exists within 1-2 semitones (ghost bleed)
        has_concurrent_neighbor = any(
            other is not n
            and min(n.offset_sec, other.offset_sec) > max(n.onset_sec, other.onset_sec)
            and abs(other.pitch - n.pitch) <= 2
            and ((other.pitch % 12) in (win.chord_pcs | win.extended_scale_pcs))
            and other.confidence >= n.confidence
            for other in ordered
        )
        if config.drop_dissonant_ghosts and (has_concurrent_neighbor or n.confidence < 0.30):
            diag.inc("dissonant_ghosts_dropped")
            continue

        # Find voice-leading optimal pitch candidate within +/- 2 semitones
        prev_pitch = result[-1].pitch if result else None
        next_pitch = ordered[idx + 1].pitch if idx + 1 < len(ordered) else None

        best_pitch: int | None = None
        best_score = -1e9
        for delta in (-1, 1, -2, 2):
            cand = n.pitch + delta
            if not (lo_p <= cand <= hi_p):
                continue
            cand_pc = cand % 12
            if cand_pc in win.chord_pcs:
                tier_bonus = 2.0
            elif cand_pc in win.scale_pcs:
                tier_bonus = 1.2
            elif cand_pc in win.extended_scale_pcs:
                tier_bonus = 0.9
            else:
                continue

            if track_name == "bass" and win.root_pc is not None and cand_pc == win.root_pc:
                tier_bonus += 0.8

            dist_cost = 0.65 * float(abs(delta))
            vl_cost = 0.0
            if prev_pitch is not None:
                vl_cost += 0.08 * float(abs(cand - prev_pitch))
            if next_pitch is not None:
                vl_cost += 0.08 * float(abs(cand - next_pitch))

            score = tier_bonus - dist_cost - vl_cost
            if score > best_score:
                best_score = score
                best_pitch = cand

        if best_pitch is not None and best_pitch != n.pitch:
            shift_cents = float((best_pitch - n.pitch) * 100)
            adjusted_bends = [
                PitchBendPoint(
                    rel_time_sec=pb.rel_time_sec,
                    cents=float(np.clip(pb.cents - shift_cents, -2400.0, 2400.0)),
                )
                for pb in n.pitch_bends
                if abs(pb.cents - shift_cents) <= 250.0
            ]
            result.append(n.model_copy(update={"pitch": best_pitch, "pitch_bends": adjusted_bends}))
            diag.inc("pitches_snapped")
        else:
            result.append(n)

    return result


def trim_chord_boundary_bleed(
    notes: list[NoteEvent],
    controls: list[ControlEvent],
    track_name: TrackKind,
    windows: list[HarmonyWindow],
    config: TheoryConfig,
    min_duration_sec: float,
    diag: TheoryDiagnostics,
) -> tuple[list[NoteEvent], list[ControlEvent]]:
    """Trim dissonant reverb-bleed note tails and re-pedal piano CC64 across chord changes."""
    if not windows or len(windows) < 2 or track_name == "drums":
        return list(notes), list(controls)

    change_boundaries: list[tuple[float, HarmonyWindow, HarmonyWindow]] = []
    for w_prev, w_next in zip(windows[:-1], windows[1:], strict=False):
        if (
            w_prev.chord_label != "N"
            and w_next.chord_label != "N"
            and w_prev.chord_pcs != w_next.chord_pcs
        ):
            change_boundaries.append((w_next.start_sec, w_prev, w_next))

    if not change_boundaries:
        return list(notes), list(controls)

    updated_notes: list[NoteEvent] = []
    if config.chord_boundary_trim:
        for n in notes:
            new_off = n.offset_sec
            pc = n.pitch % 12
            for t_change, _, w_next in change_boundaries:
                if not (n.onset_sec < t_change - min_duration_sec and new_off > t_change + 0.015):
                    continue
                spill = new_off - t_change
                total_dur = max(1e-6, new_off - n.onset_sec)
                # Only trim plausible reverb/release spillover, not intentional long pedal drones
                if spill > 1.25 or (
                    n.confidence >= config.protect_confidence_threshold and spill / total_dur > 0.55
                ):
                    continue
                in_next_chord = pc in w_next.chord_pcs
                clashes_next = _has_semitone_clash(pc, w_next.chord_pcs)
                if not in_next_chord and (clashes_next or pc not in w_next.extended_scale_pcs):
                    candidate_off = max(n.onset_sec + min_duration_sec, t_change)
                    if candidate_off < new_off - 1e-3:
                        new_off = candidate_off
                        diag.inc("chord_bleeds_trimmed")
                        break
            if new_off < n.offset_sec:
                dur_new = new_off - n.onset_sec
                trimmed_bends = [pb for pb in n.pitch_bends if pb.rel_time_sec <= dur_new]
                updated_notes.append(
                    n.model_copy(update={"offset_sec": new_off, "pitch_bends": trimmed_bends})
                )
            else:
                updated_notes.append(n)
    else:
        updated_notes = list(notes)

    updated_controls = list(controls)
    if track_name == "piano" and config.chord_boundary_pedal_reset and controls:
        cc64 = sorted(
            [c for c in controls if c.cc_number == 64],
            key=lambda c: c.time_sec,
        )
        other_cc = [c for c in controls if c.cc_number != 64]
        injected: list[ControlEvent] = list(cc64)
        for t_change, _, _ in change_boundaries:
            if t_change <= 0.03:
                continue
            # Determine pedal state at t_change
            prior = [c for c in cc64 if c.time_sec <= t_change]
            if not prior or prior[-1].value < 64:
                continue
            near_lift = any(abs(c.time_sec - t_change) <= 0.085 and c.value < 64 for c in cc64)
            if not near_lift:
                hold_val = prior[-1].value
                injected.append(
                    ControlEvent(time_sec=max(0.0, t_change - 0.010), cc_number=64, value=0)
                )
                injected.append(
                    ControlEvent(time_sec=t_change + 0.005, cc_number=64, value=hold_val)
                )
                diag.inc("pedal_resets_inserted")
        updated_controls = sorted(other_cc + injected, key=lambda c: (c.time_sec, c.cc_number))

    return updated_notes, updated_controls


# ============================================================================
# STEP 2: Instrument Idiom & Physical Playing Constraints
# ============================================================================


def _assign_guitar_chord_strings(
    pitches: list[int],
    max_fret_span: int,
) -> bool:
    """Return True if simultaneous pitches can be played on 6 standard guitar strings."""
    if len(pitches) > len(_GUITAR_OPEN_STRINGS):
        return False
    unique_sorted = sorted(set(pitches))
    if len(unique_sorted) != len(pitches):
        return False

    # Precompute candidate (string_idx, fret) options per pitch
    options: list[list[tuple[int, int]]] = []
    for p in unique_sorted:
        cand = [
            (s_idx, p - open_p)
            for s_idx, open_p in enumerate(_GUITAR_OPEN_STRINGS)
            if 0 <= p - open_p <= _GUITAR_MAX_FRET
        ]
        if not cand:
            return False
        options.append(cand)

    # Order pitches with fewest string options first for fast backtracking
    order = sorted(range(len(unique_sorted)), key=lambda k: len(options[k]))
    ordered_opts = [options[k] for k in order]

    def _dfs(idx: int, used_strings: int, min_fret: int, max_fret: int) -> bool:
        if idx == len(ordered_opts):
            return True
        for s_idx, fret in ordered_opts[idx]:
            bit = 1 << s_idx
            if used_strings & bit:
                continue
            new_min = min(min_fret, fret) if fret > 0 else min_fret
            new_max = max(max_fret, fret) if fret > 0 else max_fret
            if new_max >= new_min and (new_max - new_min) > max_fret_span:
                continue
            if _dfs(idx + 1, used_strings | bit, new_min, new_max):
                return True
        return False

    return _dfs(0, 0, 999, -1)


def enforce_guitar_idiom(
    notes: list[NoteEvent],
    config: TheoryConfig,
    min_duration_sec: float,
    diag: TheoryDiagnostics,
) -> list[NoteEvent]:
    """Enforce 6-string polyphony cap and physical guitar fretboard playability."""
    if len(notes) <= 1:
        return list(notes)

    max_poly = min(len(_GUITAR_OPEN_STRINGS), config.guitar_max_polyphony)
    ordered = sorted(notes, key=lambda n: (n.onset_sec, -n.confidence, -n.velocity))
    kept: list[NoteEvent] = []

    # Group near-simultaneous chord onsets within 25 ms
    i = 0
    clusters: list[list[NoteEvent]] = []
    while i < len(ordered):
        anchor = ordered[i].onset_sec
        grp = [ordered[i]]
        j = i + 1
        while j < len(ordered) and ordered[j].onset_sec - anchor <= 0.025:
            grp.append(ordered[j])
            j += 1
        clusters.append(grp)
        i = j

    for grp in clusters:
        t_attack = min(n.onset_sec for n in grp)
        # Active sustained notes ringing across this new attack
        ringing_indices = [
            idx
            for idx, prev in enumerate(kept)
            if prev.onset_sec < t_attack - 0.010 and prev.offset_sec > t_attack + 0.020
        ]

        # Prioritize bass note + highest confidence/velocity notes in the new attack
        lowest_pitch = min(n.pitch for n in grp)
        ranked = sorted(
            grp,
            key=lambda n: (
                n.confidence >= config.protect_confidence_threshold,
                1 if n.pitch == lowest_pitch and n.confidence >= 0.5 else 0,
                n.confidence,
                n.velocity,
            ),
            reverse=True,
        )

        accepted_cluster: list[NoteEvent] = []
        for cand in ranked:
            if len(accepted_cluster) >= max_poly:
                diag.inc("guitar_idiom_pruned")
                continue
            trial_pitches = [x.pitch for x in accepted_cluster] + [cand.pitch]
            if _assign_guitar_chord_strings(trial_pitches, config.guitar_max_fret_span):
                accepted_cluster.append(cand)
            elif (
                cand.confidence >= config.protect_confidence_threshold
                and len(accepted_cluster) < max_poly
            ):
                # Never drop high-confidence notes (e.g. open/tapped/alternate tuning voicings)
                accepted_cluster.append(cand)
            else:
                diag.inc("guitar_idiom_pruned")

        # If total concurrent notes (ringing + new attack) exceed 6 strings or fret feasibility,
        # trim oldest/weakest ringing notes as natural string re-plucks.
        ringing_ranked = sorted(
            ringing_indices,
            key=lambda idx: (kept[idx].onset_sec, kept[idx].confidence),
        )
        while ringing_ranked:
            active_pitches = [kept[idx].pitch for idx in ringing_ranked] + [
                x.pitch for x in accepted_cluster
            ]
            if len(active_pitches) <= max_poly and _assign_guitar_chord_strings(
                active_pitches, max(config.guitar_max_fret_span, 7)
            ):
                break
            victim_idx = ringing_ranked.pop(0)
            victim = kept[victim_idx]
            new_off = max(victim.onset_sec + min_duration_sec, t_attack)
            if new_off < victim.offset_sec:
                dur_new = new_off - victim.onset_sec
                kept[victim_idx] = victim.model_copy(
                    update={
                        "offset_sec": new_off,
                        "pitch_bends": [
                            pb for pb in victim.pitch_bends if pb.rel_time_sec <= dur_new
                        ],
                    }
                )
                diag.inc("guitar_string_repluck_trimmed")

        kept.extend(accepted_cluster)

    kept.sort(key=lambda n: (n.onset_sec, n.pitch))
    return kept


def _drum_metrical_prior(note: NoteEvent, beat_grid: BeatGrid) -> float:
    """Gentle metrical prior favoring downbeat crashes/kicks and backbeat snares on ties."""
    if beat_grid.beat_fallback_used or not beat_grid.beats_sec:
        return 1.0
    t = note.onset_sec
    on_downbeat = any(abs(t - db) <= 0.045 for db in beat_grid.downbeats_sec)
    if note.pitch == 49 and on_downbeat:  # Crash on bar 1
        return 1.18
    if note.pitch == 38 and not on_downbeat:  # Snare on non-downbeat beats
        on_beat = any(abs(t - b) <= 0.045 for b in beat_grid.beats_sec)
        if on_beat:
            return 1.12
    return 1.0


def enforce_drum_limb_constraints(
    notes: list[NoteEvent],
    beat_grid: BeatGrid,
    config: TheoryConfig,
    diag: TheoryDiagnostics,
) -> list[NoteEvent]:
    """Enforce 4-limb (2 hands + 2 feet) concurrency and Closed/Open Hi-Hat exclusivity."""
    if not config.drums_four_limb_limit or len(notes) <= 1:
        return list(notes)

    ordered = sorted(notes, key=lambda n: (n.onset_sec, -n.velocity, -n.confidence))
    kept: list[NoteEvent] = []
    i = 0
    while i < len(ordered):
        t0 = ordered[i].onset_sec
        cluster = [ordered[i]]
        j = i + 1
        while j < len(ordered) and ordered[j].onset_sec - t0 <= 0.022:
            cluster.append(ordered[j])
            j += 1
        i = j

        # Deduplicate identical drum pitch inside simultaneous cluster
        by_pitch: dict[int, NoteEvent] = {}
        for hit in cluster:
            prev = by_pitch.get(hit.pitch)
            if prev is None or (hit.confidence, hit.velocity) > (prev.confidence, prev.velocity):
                if prev is not None:
                    diag.inc("drum_limb_pruned")
                by_pitch[hit.pitch] = hit

        dedup = list(by_pitch.values())
        feet = [h for h in dedup if h.pitch in _DRUM_FOOT_PITCHES]
        hands = [h for h in dedup if h.pitch not in _DRUM_FOOT_PITCHES]

        # Closed HH (42) and Open HH (46) cannot be struck simultaneously
        hh_hits = [h for h in hands if h.pitch in _DRUM_HIHAT_CONFLICT]
        if len(hh_hits) > 1:
            best_hh = max(
                hh_hits,
                key=lambda h: h.confidence * (float(h.velocity) / 127.0),
            )
            hands = [h for h in hands if h.pitch not in _DRUM_HIHAT_CONFLICT or h is best_hh]
            diag.inc("drum_limb_pruned", len(hh_hits) - 1)

        if len(feet) > 2:
            feet.sort(
                key=lambda h: h.confidence * (float(h.velocity) / 127.0),
                reverse=True,
            )
            diag.inc("drum_limb_pruned", len(feet) - 2)
            feet = feet[:2]

        if len(hands) > 2:
            hands.sort(
                key=lambda h: (
                    h.confidence >= config.protect_confidence_threshold,
                    h.confidence
                    * (0.35 + 0.65 * (float(h.velocity) / 127.0))
                    * _drum_metrical_prior(h, beat_grid),
                ),
                reverse=True,
            )
            diag.inc("drum_limb_pruned", len(hands) - 2)
            hands = hands[:2]

        kept.extend(feet)
        kept.extend(hands)

    kept.sort(key=lambda n: (n.onset_sec, n.pitch))
    return kept


def smooth_melodic_leaps(
    notes: list[NoteEvent],
    track_name: TrackKind,
    config: TheoryConfig,
    diag: TheoryDiagnostics,
) -> list[NoteEvent]:
    """Fold isolated low-confidence octave/harmonic jump spikes on monophonic vocal/bass lines."""
    if not config.melodic_leap_smoothing or track_name not in ("vocals", "bass") or len(notes) < 3:
        return list(notes)

    lo_p, hi_p = TRACK_MIDI_SPECS[track_name].pitch_range
    ordered = sorted(notes, key=lambda n: (n.onset_sec, -n.confidence))

    # Build candidate pitch states per note index
    candidates: list[list[tuple[int, float]]] = []
    for n in ordered:
        states: list[tuple[int, float]] = [(n.pitch, 0.0)]
        if n.confidence < config.protect_confidence_threshold:
            # Penalty increases sharply with acoustic confidence
            base_shift_cost = 1.6 + 5.5 * float(n.confidence)
            for shift, extra in ((-12, 0.0), (12, 0.15), (-19, 0.85)):
                alt = n.pitch + shift
                if lo_p <= alt <= hi_p:
                    states.append((alt, base_shift_cost + extra))
        candidates.append(states)

    n_notes = len(ordered)
    dp: list[list[float]] = [[1e12] * len(c) for c in candidates]
    back: list[list[int]] = [[0] * len(c) for c in candidates]

    for s_idx, (_, emit_cost) in enumerate(candidates[0]):
        dp[0][s_idx] = emit_cost

    for t in range(1, n_notes):
        gap = max(0.0, ordered[t].onset_sec - ordered[t - 1].offset_sec)
        # Phrase breaks (> 0.6 s silence) allow natural register resets without leap penalty
        time_decay = float(np.exp(-gap / 0.35))
        for j, (p_cur, emit_cost) in enumerate(candidates[t]):
            best_c = 1e12
            best_i = 0
            for i, (p_prev, _) in enumerate(candidates[t - 1]):
                interval = abs(p_cur - p_prev)
                leap_cost = 0.0
                if interval > 7:
                    leap_cost = (0.30 * float(interval - 7) + 0.04 * float((interval - 7) ** 2)) * (
                        time_decay
                    )
                total = dp[t - 1][i] + leap_cost + emit_cost
                if total < best_c:
                    best_c = total
                    best_i = i
            dp[t][j] = best_c
            back[t][j] = best_i

    chosen_state = [0] * n_notes
    chosen_state[-1] = int(np.argmin(dp[-1]))
    for t in range(n_notes - 2, -1, -1):
        chosen_state[t] = back[t + 1][chosen_state[t + 1]]

    smoothed: list[NoteEvent] = []
    for idx, n in enumerate(ordered):
        new_p = candidates[idx][chosen_state[idx]][0]
        if new_p != n.pitch:
            # Clear octave-displaced pitch bends if folded by an octave/12th
            smoothed.append(n.model_copy(update={"pitch": new_p, "pitch_bends": []}))
            diag.inc("melodic_leaps_smoothed")
        else:
            smoothed.append(n)

    return monophonize_notes(smoothed, min_duration_sec=0.025)


# ============================================================================
# STEP 3: Ensemble Sync, Metrical Hierarchy Groove & Duration Normalization
# ============================================================================


def align_kick_and_bass(
    track_notes: dict[TrackKind, list[NoteEvent]],
    config: TheoryConfig,
    min_bass_dur_sec: float,
    diag: TheoryDiagnostics,
) -> None:
    """Phase-lock nearby Kick (GM 36) and Bass note onsets within kick_bass_lock_ms."""
    window_sec = float(config.kick_bass_lock_ms) / 1000.0
    if window_sec <= 0.0 or "drums" not in track_notes or "bass" not in track_notes:
        return

    drums = track_notes["drums"]
    bass = track_notes["bass"]
    kick_indices = [idx for idx, n in enumerate(drums) if n.pitch in (35, 36)]
    if not kick_indices or not bass:
        return

    used_kicks: set[int] = set()
    new_bass = list(bass)
    new_drums = list(drums)

    for b_idx, b_note in enumerate(new_bass):
        best_k: int | None = None
        best_dt = window_sec + 1.0
        for k_idx in kick_indices:
            if k_idx in used_kicks:
                continue
            dt = abs(b_note.onset_sec - new_drums[k_idx].onset_sec)
            if 1e-4 < dt <= window_sec and dt < best_dt:
                best_dt = dt
                best_k = k_idx
        if best_k is None:
            continue

        used_kicks.add(best_k)
        k_note = new_drums[best_k]
        # Weight Kick transient slightly higher than slow-attack bass fundamental
        w_kick = float(k_note.confidence) * 1.25
        w_bass = float(b_note.confidence)
        anchor = (w_kick * k_note.onset_sec + w_bass * b_note.onset_sec) / max(
            1e-6, w_kick + w_bass
        )
        anchor = max(0.0, anchor)

        # Shift bass onset preserving offset (or shifting short notes rigidly)
        b_dur = b_note.offset_sec - b_note.onset_sec
        b_off = max(anchor + max(min_bass_dur_sec, 0.020), b_note.offset_sec)
        if b_off - anchor < min_bass_dur_sec:
            b_off = anchor + b_dur
        b_scale = (b_off - anchor) / max(1e-6, b_dur)
        b_bends = [
            PitchBendPoint(
                rel_time_sec=max(0.0, min(b_off - anchor, pb.rel_time_sec * b_scale)),
                cents=pb.cents,
            )
            for pb in b_note.pitch_bends
        ]
        new_bass[b_idx] = b_note.model_copy(
            update={"onset_sec": anchor, "offset_sec": b_off, "pitch_bends": b_bends}
        )

        # Also pull kick slightly if bass had much higher confidence
        k_dur = max(0.015, k_note.offset_sec - k_note.onset_sec)
        new_drums[best_k] = k_note.model_copy(
            update={"onset_sec": anchor, "offset_sec": anchor + k_dur}
        )
        diag.inc("kick_bass_locked")

    track_notes["bass"] = monophonize_notes(new_bass, min_duration_sec=min_bass_dur_sec)
    track_notes["drums"] = sorted(new_drums, key=lambda n: (n.onset_sec, n.pitch))


def estimate_local_swing_ratio(
    onset_ticks: list[int],
    ppq: int,
) -> float:
    """Estimate 8th-note swing ratio in [0.50, 0.68] (0.50 = straight, ~0.62-0.67 = swing)."""
    if len(onset_ticks) < 4:
        return 0.50
    phases: list[float] = []
    for tk in onset_ticks:
        phase = float(tk % ppq) / float(ppq)
        # Candidate off-beat 8th notes live between straight 8th (0.50) and triplet swing (0.67)
        if 0.43 <= phase <= 0.71:
            phases.append(phase)
    if len(phases) < 3:
        return 0.50
    arr = np.array(phases, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if 0.565 <= med <= 0.685 and mad <= 0.055:
        return med
    return 0.50


def _bar_length_ticks(time_sigs: list[TimeSignatureEvent], tick: int, ppq: int) -> tuple[int, int]:
    """Return (bar_origin_tick, bar_length_ticks) active at `tick`."""
    active_ts = time_sigs[0] if time_sigs else None
    for ts in time_sigs:
        if ts.tick <= tick:
            active_ts = ts
        else:
            break
    if active_ts is None:
        return 0, 4 * ppq
    bar_ticks = max(ppq, int(round(active_ts.numerator * ppq * (4.0 / active_ts.denominator))))
    return active_ts.tick, bar_ticks


def quantize_tick_metrical(
    raw_tick: int,
    ppq: int,
    subdiv: int,
    strength: float,
    max_window_ratio: float,
    confidence: float,
    swing_ratio: float,
    time_sigs: list[TimeSignatureEvent],
    use_hierarchy: bool,
) -> int:
    """Quantize a tick coordinate using swing-aware slots and metrical salience weights."""
    beat_idx = max(0, raw_tick // ppq)
    bar_origin, bar_len = _bar_length_ticks(time_sigs, raw_tick, ppq)

    # Construct candidate grid slots across neighboring beats [beat_idx - 1 .. beat_idx + 1]
    slots: list[tuple[float, float]] = []  # (grid_tick, salience_weight)
    for b in range(max(0, beat_idx - 1), beat_idx + 2):
        b_start = float(b * ppq)
        is_downbeat = ((int(round(b_start)) - bar_origin) % bar_len) == 0
        w_beat = 1.00 if is_downbeat else 0.90
        slots.append((b_start, w_beat))

        if subdiv == 3:
            slots.append((b_start + ppq / 3.0, 0.74))
            slots.append((b_start + 2.0 * ppq / 3.0, 0.76))
        elif subdiv == 8:
            for k in range(1, 8):
                w = 0.78 if k == 4 else (0.64 if k % 2 == 0 else 0.52)
                slots.append((b_start + k * (ppq / 8.0), w))
        else:
            # 16th-note grid with optional swing on off-beat 8th
            off_8th = swing_ratio * float(ppq)
            s1 = 0.5 * off_8th
            s3 = 0.5 * (off_8th + float(ppq))
            slots.append((b_start + s1, 0.60))
            slots.append((b_start + off_8th, 0.78))
            slots.append((b_start + s3, 0.60))
        slots.append((b_start + float(ppq), 0.92))

    nom_step = float(ppq) / float(max(1, subdiv))
    max_pull = nom_step * max_window_ratio
    ambiguity = max(0.0, 1.0 - float(confidence)) if use_hierarchy else 0.0

    best_grid = float(raw_tick)
    best_cost = 1e12
    found = False
    for g_tk, weight in slots:
        dist = abs(float(raw_tick) - g_tk)
        # Allow slightly wider capture radius toward strong downbeats/beats for ambiguous notes
        eff_max = max_pull * (1.0 + 0.35 * ambiguity * (weight - 0.60))
        if dist > eff_max:
            continue
        found = True
        salience_bonus = ambiguity * (1.0 - weight) * (0.42 * nom_step)
        cost = dist + salience_bonus
        if cost < best_cost:
            best_cost = cost
            best_grid = g_tk

    if not found:
        return raw_tick

    q = (1.0 - strength) * float(raw_tick) + strength * best_grid
    return max(0, int(round(q)))


def normalize_musical_durations_ticks(
    tick_notes: list[tuple[NoteEvent, int, int]],
    track_name: TrackKind,
    ppq: int,
    strength: float,
    windows: list[HarmonyWindow],
    chord_boundary_ticks: list[int],
    diag: TheoryDiagnostics,
) -> list[tuple[NoteEvent, int, int]]:
    """Normalize note gate lengths via legato micro-gap closing and clean musical durations."""
    if not tick_notes or track_name == "drums":
        return list(tick_notes)

    is_mono_line = track_name in ("vocals", "bass")
    legato_gap_max = max(24, ppq // 6)  # up to ~1/24 - 1/16 note gap
    canonical_durs = [
        ppq // 4,  # 1/16
        ppq // 3,  # 1/8 triplet
        ppq // 2,  # 1/8
        (3 * ppq) // 4,  # dotted 1/8
        ppq,  # 1/4
        (3 * ppq) // 2,  # dotted 1/4
        2 * ppq,  # 1/2
        3 * ppq,  # dotted 1/2
        4 * ppq,  # whole bar (4/4)
    ]

    ordered = sorted(tick_notes, key=lambda x: (x[1], x[0].pitch))
    out: list[tuple[NoteEvent, int, int]] = []
    eff_alpha = max(0.35, min(0.85, strength if strength > 0.0 else 0.5))

    for idx, (note, on_tk, off_tk) in enumerate(ordered):
        raw_dur = max(1, off_tk - on_tk)
        # Find next note onset in this track that starts strictly after `on_tk`
        next_on: int | None = None
        next_pitch: int | None = None
        for k in range(idx + 1, len(ordered)):
            if ordered[k][1] > on_tk:
                next_on = ordered[k][1]
                next_pitch = ordered[k][0].pitch
                break

        new_off = off_tk
        # 1. Legato micro-gap bridging on melodic lines (different pitch, tiny gap)
        if (
            is_mono_line
            and next_on is not None
            and next_pitch != note.pitch
            and 0 < (next_on - off_tk) <= legato_gap_max
        ):
            new_off = next_on
            diag.inc("durations_normalized")
        else:
            # 2. Snap messy duration toward nearest canonical musical note value
            nearest_dur = min(canonical_durs, key=lambda d: abs(d - raw_dur))
            rel_err = abs(nearest_dur - raw_dur) / float(max(1, nearest_dur))
            if 0.02 < rel_err <= 0.28:
                target_off = on_tk + int(
                    round((1.0 - eff_alpha) * float(raw_dur) + eff_alpha * float(nearest_dur))
                )
                # Do not cross into next same-voice note or extend across a clashing chord boundary
                if next_on is not None and is_mono_line and target_off > next_on:
                    target_off = next_on
                if windows and chord_boundary_ticks:
                    for cb_tk in chord_boundary_ticks:
                        if off_tk <= cb_tk < target_off:
                            target_off = cb_tk
                            break
                if target_off != off_tk and target_off > on_tk + max(20, ppq // 8):
                    new_off = target_off
                    diag.inc("durations_normalized")

        out.append((note, on_tk, new_off))

    return out


def smooth_metrical_velocities(
    tick_notes: list[tuple[NoteEvent, int, int]],
    track_name: TrackKind,
    ppq: int,
    time_sigs: list[TimeSignatureEvent],
    config: TheoryConfig,
    diag: TheoryDiagnostics,
) -> list[tuple[NoteEvent, int, int]]:
    """Damp isolated velocity outliers on weak subdivisions while preserving musical accents."""
    if not config.metrical_velocity_smoothing or len(tick_notes) < 5:
        return list(tick_notes)

    # For drums, smooth per drum piece independently so ghost snares vs kicks don't mix
    if track_name == "drums":
        groups: dict[int, list[int]] = {}
        for idx, (note, _, _) in enumerate(tick_notes):
            groups.setdefault(note.pitch, []).append(idx)
    else:
        groups = {0: list(range(len(tick_notes)))}

    updated = list(tick_notes)
    for indices in groups.values():
        if len(indices) < 5:
            continue
        vels = np.array([updated[i][0].velocity for i in indices], dtype=np.float64)
        for pos, item_idx in enumerate(indices):
            note, on_tk, off_tk = updated[item_idx]
            if note.confidence >= config.protect_confidence_threshold:
                continue
            bar_origin, bar_len = _bar_length_ticks(time_sigs, on_tk, ppq)
            rel_bar = (on_tk - bar_origin) % bar_len
            is_downbeat = rel_bar <= (ppq // 12) or (bar_len - rel_bar) <= (ppq // 12)
            beat_phase = on_tk % ppq
            is_on_beat = beat_phase <= (ppq // 12) or (ppq - beat_phase) <= (ppq // 12)

            # Protect strong metrical accents from downward damping
            lo = max(0, pos - 2)
            hi = min(len(indices), pos + 3)
            local_med = float(np.median(vels[lo:hi]))
            diff = float(note.velocity) - local_med
            if abs(diff) < 22.0:
                continue
            if (is_downbeat or is_on_beat) and diff > 0:
                continue

            blend = 0.45 * (1.0 - float(note.confidence))
            new_vel = int(round(float(note.velocity) - blend * diff))
            new_vel = max(16, min(127, new_vel))
            if new_vel != note.velocity:
                updated[item_idx] = (note.model_copy(update={"velocity": new_vel}), on_tk, off_tk)
                diag.inc("velocities_smoothed")

    return updated
