"""Stage 2: Global musical structure analysis (beats, meter, tempo map, key, chords)."""

from __future__ import annotations

import importlib
import logging
from typing import Literal

import librosa
import numpy as np

from music2midi.config import StructureConfig
from music2midi.schemas.ir import BeatGrid, ChordSegment, TempoMode
from music2midi.utils.device import gpu_stage_scope
from music2midi.utils.midi import PITCH_NAMES_SHARP, build_tempo_and_timesig_map

logger = logging.getLogger(__name__)

# Krumhansl-Schmuckler tonal hierarchy profiles
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

# Triad / seventh chord templates (C-rooted)
_CHORD_TEMPLATES: dict[str, np.ndarray] = {
    "": np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=np.float64),
    "m": np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float64),
    "7": np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0.7, 0], dtype=np.float64),
    "m7": np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0.7, 0], dtype=np.float64),
    "maj7": np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0.7], dtype=np.float64),
}


def _track_beats_beat_this(
    mono: np.ndarray,
    sr: int,
    device: str,
) -> tuple[list[float], list[float]]:
    bt_mod = importlib.import_module("beat_this.inference")
    use_fp16 = device.startswith("cuda")
    tracker = bt_mod.Audio2Beats(checkpoint_path="final0", device=device, float16=use_fp16)
    # Note: beat_this Audio2Beats.__call__ returns (beats, downbeats).
    beats, downbeats = tracker(mono.astype(np.float32), sr)
    return [float(t) for t in beats], [float(t) for t in downbeats]


def _estimate_downbeats_from_energy(
    mono: np.ndarray,
    sr: int,
    beats_sec: list[float],
) -> list[float]:
    if len(beats_sec) < 4:
        return [beats_sec[0]] if beats_sec else []
    low_band = np.abs(mono)
    beat_energies: list[float] = []
    win = int(round(0.08 * sr))
    for t in beats_sec:
        idx = int(round(t * sr))
        seg = low_band[max(0, idx) : min(mono.size, idx + win)]
        beat_energies.append(float(np.mean(seg)) if seg.size else 0.0)

    best_meter = 4
    best_phase = 0
    best_score = -1.0
    arr = np.array(beat_energies, dtype=np.float64)
    for meter in (4, 3):
        if len(arr) < meter * 2:
            continue
        for phase in range(meter):
            accent = float(np.mean(arr[phase::meter]))
            non_accent = float(np.mean(np.delete(arr, np.arange(phase, len(arr), meter))))
            score = accent - non_accent * 0.9
            # Slight prior towards 4/4 on ties
            if meter == 4:
                score *= 1.05
            if score > best_score:
                best_score = score
                best_meter = meter
                best_phase = phase
    return [beats_sec[i] for i in range(best_phase, len(beats_sec), best_meter)]


def _track_beats_librosa(mono: np.ndarray, sr: int) -> tuple[list[float], list[float]]:
    if mono.size < int(sr * 0.5):
        return [], []
    hop = 512
    onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    if onset_env.size == 0 or float(np.max(onset_env)) < 0.15:
        return [], []
    _, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop,
        units="frames",
    )
    beats_sec = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop).tolist()
    beats_sec = [float(t) for t in beats_sec if np.isfinite(t) and t >= 0.0]
    downbeats_sec = _estimate_downbeats_from_energy(mono, sr, beats_sec)
    return beats_sec, downbeats_sec


def estimate_time_signature(
    mono: np.ndarray,
    sr: int,
    beats_sec: list[float],
    downbeats_sec: list[float],
) -> tuple[int, Literal[2, 4, 8, 16]]:
    """Estimate time signature using inter-downbeat beat count and duple/triplet energy ratio."""
    if len(downbeats_sec) < 3 or len(beats_sec) < 4:
        return 4, 4

    beats_arr = np.array(beats_sec, dtype=np.float64)
    counts: list[int] = []
    for d0, d1 in zip(downbeats_sec[:-1], downbeats_sec[1:], strict=False):
        c = int(np.sum((beats_arr >= d0 - 0.04) & (beats_arr < d1 - 0.04)))
        if 2 <= c <= 12:
            counts.append(c)

    if not counts:
        return 4, 4

    vals, freqs = np.unique(counts, return_counts=True)
    beats_per_bar = int(vals[int(np.argmax(freqs))])
    if beats_per_bar not in (2, 3):
        return beats_per_bar, 4

    # Check duple (1/2) vs triplet (1/3, 2/3) subdivision onset energy ratio.
    hop = 256
    onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    env_times = librosa.frames_to_time(np.arange(onset_env.size), sr=sr, hop_length=hop)
    if onset_env.size < 4:
        return beats_per_bar, 4

    duple_e = 0.0
    triplet_e = 0.0
    for b0, b1 in zip(beats_sec[:-1], beats_sec[1:], strict=False):
        dur = b1 - b0
        if dur < 0.2 or dur > 2.0:
            continue
        duple_e += float(np.interp(b0 + 0.5 * dur, env_times, onset_env))
        triplet_e += 0.5 * (
            float(np.interp(b0 + (1.0 / 3.0) * dur, env_times, onset_env))
            + float(np.interp(b0 + (2.0 / 3.0) * dur, env_times, onset_env))
        )

    if triplet_e > duple_e * 1.25 and triplet_e > 1e-4:
        if beats_per_bar == 2:
            return 6, 8
        if beats_per_bar == 3:
            return 9, 8
    return beats_per_bar, 4


def _compute_harmonic_chroma(mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    hop = 512
    if mono.size < 2048:
        return np.zeros((12, 1), dtype=np.float64), np.array([0.0], dtype=np.float64)
    y_harm = librosa.effects.harmonic(mono, margin=1.5)
    if float(np.max(np.abs(y_harm))) < 1e-6:
        y_harm = mono
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop)
    times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop)
    return np.asarray(chroma, dtype=np.float64), np.asarray(times, dtype=np.float64)


def estimate_key_from_chroma(chroma: np.ndarray) -> str:
    """Estimate global musical key (24 major/minor keys) via Krumhansl-Schmuckler."""
    if chroma.size == 0 or float(np.sum(chroma)) <= 1e-8:
        return "C major"
    profile = np.mean(chroma, axis=1)
    if float(np.std(profile)) <= 1e-8:
        return "C major"

    best_score = -2.0
    best_key = "C major"
    for root in range(12):
        maj_t = np.roll(_KS_MAJOR, root)
        min_t = np.roll(_KS_MINOR, root)
        maj_corr = float(np.corrcoef(profile, maj_t)[0, 1])
        min_corr = float(np.corrcoef(profile, min_t)[0, 1])
        if np.isfinite(maj_corr) and maj_corr > best_score:
            best_score = maj_corr
            best_key = f"{PITCH_NAMES_SHARP[root]} major"
        if np.isfinite(min_corr) and min_corr > best_score:
            best_score = min_corr
            best_key = f"{PITCH_NAMES_SHARP[root]} minor"
    return best_key


def estimate_chords_from_chroma(
    chroma: np.ndarray,
    times: np.ndarray,
    downbeats_sec: list[float],
    duration_sec: float,
) -> list[ChordSegment]:
    """Estimate coarse bar-level triad/seventh chords from chroma."""
    if chroma.size == 0 or duration_sec <= 0.0:
        return []
    boundaries = sorted(set([0.0] + [t for t in downbeats_sec if 0.05 < t < duration_sec - 0.05]))
    boundaries.append(duration_sec)

    chords: list[ChordSegment] = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=False):
        if end <= start:
            continue
        mask = (times >= start) & (times < end)
        if not np.any(mask):
            continue
        vec = np.mean(chroma[:, mask], axis=1)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6:
            continue
        vec = vec / norm

        best_score = -1.0
        best_label = "N"
        for root in range(12):
            for suffix, tmpl in _CHORD_TEMPLATES.items():
                rolled = np.roll(tmpl, root)
                rolled_norm = float(np.linalg.norm(rolled))
                score = float(np.dot(vec, rolled) / rolled_norm)
                if score > best_score:
                    best_score = score
                    best_label = f"{PITCH_NAMES_SHARP[root]}{suffix}"
        if best_score < 0.35:
            best_label = "N"
        chords.append(ChordSegment(start_sec=start, end_sec=end, chord=best_label))
    return chords


def _is_valid_beat_sequence(beats_sec: list[float]) -> bool:
    if len(beats_sec) < 4:
        return False
    ibis = np.diff(np.array(sorted(beats_sec), dtype=np.float64))
    bpms = np.array([60.0 / d for d in ibis if d > 1e-4], dtype=np.float64)
    if bpms.size == 0:
        return False
    return bool(np.any((bpms >= 30.0) & (bpms <= 300.0)))


def recompute_beat_grid_tempo(
    beat_grid: BeatGrid,
    tempo_mode: TempoMode,
    ppq: int = 480,
    tempo_change_threshold_bpm: float = 1.5,
) -> BeatGrid:
    """Recompute tempo_map and time_signatures on an existing BeatGrid (used by refine)."""
    if beat_grid.beat_fallback_used or not _is_valid_beat_sequence(beat_grid.beats_sec):
        return beat_grid
    num = beat_grid.time_signatures[-1].numerator if beat_grid.time_signatures else 4
    den = beat_grid.time_signatures[-1].denominator if beat_grid.time_signatures else 4
    tempo_map, time_sigs = build_tempo_and_timesig_map(
        beats_sec=beat_grid.beats_sec,
        downbeats_sec=beat_grid.downbeats_sec,
        numerator=num,
        denominator=den,
        tempo_mode=tempo_mode,
        ppq=ppq,
        tempo_change_threshold_bpm=tempo_change_threshold_bpm,
    )
    return beat_grid.model_copy(
        update={
            "tempo_map": tempo_map,
            "time_signatures": time_sigs,
        }
    )


def analyze_structure(
    mono: np.ndarray,
    sr: int,
    duration_sec: float,
    tuning_offset_cents: float,
    tuning_shifted: bool,
    config: StructureConfig,
    device: str = "cpu",
    ppq: int = 480,
    is_silent: bool = False,
) -> tuple[BeatGrid, list[str]]:
    """Execute Stage 2 global musical structure analysis."""
    warnings: list[str] = []
    safe_duration = max(duration_sec, 1e-3)

    if is_silent:
        tempo_map, time_sigs = build_tempo_and_timesig_map(
            [], [], numerator=4, denominator=4, tempo_mode="constant", ppq=ppq
        )
        return (
            BeatGrid(
                duration_sec=safe_duration,
                tuning_offset_cents=tuning_offset_cents,
                tuning_shifted=tuning_shifted,
                beat_fallback_used=True,
                beats_sec=[],
                downbeats_sec=[],
                tempo_map=tempo_map,
                time_signatures=time_sigs,
                estimated_key="C major",
                chords=[],
            ),
            warnings,
        )

    beats_sec: list[float] = []
    downbeats_sec: list[float] = []

    if config.beat_model == "beat_this":
        try:
            with gpu_stage_scope(device):
                beats_sec, downbeats_sec = _track_beats_beat_this(mono, sr, device)
        except Exception as exc:
            logger.warning("beat_this unavailable/failed (%s); falling back to librosa.beat.", exc)
            warnings.append(
                f"beat_this unavailable or failed ({type(exc).__name__}); "
                "fell back to librosa.beat."
            )
            beats_sec, downbeats_sec = _track_beats_librosa(mono, sr)
    else:
        beats_sec, downbeats_sec = _track_beats_librosa(mono, sr)

    beat_fallback_used = not _is_valid_beat_sequence(beats_sec)
    if beat_fallback_used:
        warnings.append(
            "Insufficient or invalid beats detected (< 4 beats or BPM outside 30-300); "
            "falling back to fixed 120.0 BPM, 4/4, and disabling adaptive quantization."
        )
        beats_sec = []
        downbeats_sec = []
        num: int = 4
        den: Literal[2, 4, 8, 16] = 4
        tempo_map, time_sigs = build_tempo_and_timesig_map(
            [], [], numerator=num, denominator=den, tempo_mode="constant", ppq=ppq
        )
    else:
        beats_sec = sorted(t for t in beats_sec if 0.0 <= t <= duration_sec + 0.05)
        downbeats_sec = sorted(t for t in downbeats_sec if 0.0 <= t <= duration_sec + 0.05)
        if not downbeats_sec and beats_sec:
            downbeats_sec = _estimate_downbeats_from_energy(mono, sr, beats_sec)
        num, den = estimate_time_signature(mono, sr, beats_sec, downbeats_sec)
        tempo_map, time_sigs = build_tempo_and_timesig_map(
            beats_sec=beats_sec,
            downbeats_sec=downbeats_sec,
            numerator=num,
            denominator=den,
            tempo_mode=config.tempo_mode,
            ppq=ppq,
            tempo_change_threshold_bpm=config.tempo_change_threshold_bpm,
        )

    chroma, chroma_times = _compute_harmonic_chroma(mono, sr)
    estimated_key = estimate_key_from_chroma(chroma)
    chords = estimate_chords_from_chroma(chroma, chroma_times, downbeats_sec, safe_duration)

    grid = BeatGrid(
        duration_sec=safe_duration,
        tuning_offset_cents=tuning_offset_cents,
        tuning_shifted=tuning_shifted,
        beat_fallback_used=beat_fallback_used,
        beats_sec=beats_sec,
        downbeats_sec=downbeats_sec,
        tempo_map=tempo_map,
        time_signatures=time_sigs,
        estimated_key=estimated_key,
        chords=chords,
    )
    return grid, warnings
