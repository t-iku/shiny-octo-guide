"""Stage 5: Musical post-processing, adaptive quantization, and tick-space integrity guards."""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np
from scipy import signal

from music2midi.config import PostProcessConfig
from music2midi.schemas.ir import (
    BeatGrid,
    ControlEvent,
    NoteEvent,
    PitchBendPoint,
    TrackIR,
    TrackKind,
)
from music2midi.stages.theory import (
    HarmonyWindow,
    TheoryDiagnostics,
    align_kick_and_bass,
    apply_harmonic_pitch_correction,
    enforce_drum_limb_constraints,
    enforce_guitar_idiom,
    estimate_hybrid_harmony,
    estimate_local_swing_ratio,
    normalize_musical_durations_ticks,
    quantize_tick_metrical,
    smooth_melodic_leaps,
    smooth_metrical_velocities,
    trim_chord_boundary_bleed,
)
from music2midi.utils.audio import linear_to_db
from music2midi.utils.midi import TRACK_MIDI_SPECS, TempoTickMapper, scale_pitch_classes


@dataclass
class ProcessedNote:
    """Post-processed note carrying synchronized second and tick bounds."""

    note: NoteEvent
    onset_tick: int
    offset_tick: int


@dataclass
class ProcessedControl:
    """Post-processed control change event carrying synchronized tick coordinate."""

    control: ControlEvent
    tick: int


@dataclass
class ProcessedTrack:
    """Stage 5 output for a single instrument track."""

    track_ir: TrackIR
    notes: list[ProcessedNote] = field(default_factory=list)
    controls: list[ProcessedControl] = field(default_factory=list)
    out_of_scale_ratio: float = 0.0


@dataclass
class EnsemblePostProcessResult:
    """Stage 5 ensemble post-processing output including refined BeatGrid and theory stats."""

    tracks: list[ProcessedTrack]
    beat_grid: BeatGrid
    theory_diagnostics: TheoryDiagnostics
    intermediate_tracks: dict[str, list[ProcessedTrack]] = field(default_factory=dict)


def _filter_range_and_min_duration(
    notes: list[NoteEvent],
    track_name: TrackKind,
    min_duration_ms: float,
) -> list[NoteEvent]:
    lo, hi = TRACK_MIDI_SPECS[track_name].pitch_range
    is_drum = TRACK_MIDI_SPECS[track_name].is_drum
    min_dur_sec = max(0.005, float(min_duration_ms) / 1000.0)
    out: list[NoteEvent] = []
    for n in notes:
        if not (lo <= n.pitch <= hi):
            continue
        if is_drum:
            # Normalize standard one-shot drum hits to 50 ms; preserve HH choke / cymbal sustain.
            if n.pitch in (46, 49, 51):
                new_off = max(n.onset_sec + 0.015, n.offset_sec)
            else:
                new_off = n.onset_sec + 0.050
            out.append(n.model_copy(update={"offset_sec": new_off}))
            continue
        if (n.offset_sec - n.onset_sec) < min_dur_sec:
            continue
        out.append(n)
    return out


def suppress_harmonic_ghosts(
    notes: list[NoteEvent],
    track_name: TrackKind,
    onset_tol_sec: float = 0.030,
    max_confidence: float = 0.65,
    max_vel_ratio: float = 0.45,
) -> list[NoteEvent]:
    """Suppress simultaneous upper-harmonic false positives (+12, +19, +24 semitones)."""
    if track_name in ("piano", "drums") or len(notes) < 2:
        return list(notes)

    ordered = sorted(notes, key=lambda n: (n.onset_sec, n.pitch))
    drop_indices: set[int] = set()
    harmonic_intervals = frozenset({12, 19, 24})

    for i, low in enumerate(ordered):
        if i in drop_indices:
            continue
        for j in range(i + 1, len(ordered)):
            if j in drop_indices:
                continue
            high = ordered[j]
            if high.onset_sec - low.onset_sec > onset_tol_sec:
                break
            diff = high.pitch - low.pitch
            if diff not in harmonic_intervals:
                continue
            vel_ratio = float(high.velocity) / max(1.0, float(low.velocity))
            if high.confidence < max_confidence and vel_ratio < max_vel_ratio:
                drop_indices.add(j)

    return [n for idx, n in enumerate(ordered) if idx not in drop_indices]


def merge_fragments_and_trim_overlaps_sec(
    notes: list[NoteEvent],
    is_drum: bool = False,
    max_gap_sec: float = 0.025,
    max_next_conf: float = 0.60,
) -> list[NoteEvent]:
    """Merge tiny same-pitch gaps with low-confidence re-attack and trim sec overlaps."""
    if len(notes) <= 1 or is_drum:
        return sorted(notes, key=lambda n: (n.onset_sec, n.pitch))

    by_pitch: dict[int, list[NoteEvent]] = {}
    for n in notes:
        by_pitch.setdefault(n.pitch, []).append(n)

    out: list[NoteEvent] = []
    for pitch_notes in by_pitch.values():
        pitch_notes.sort(key=lambda n: (n.onset_sec, -n.offset_sec))
        merged: list[NoteEvent] = []
        for cur in pitch_notes:
            if not merged:
                merged.append(cur)
                continue
            prev = merged[-1]
            gap = cur.onset_sec - prev.offset_sec
            if 0.0 <= gap < max_gap_sec and cur.confidence < max_next_conf:
                shift = cur.onset_sec - prev.onset_sec
                bends = list(prev.pitch_bends) + [
                    PitchBendPoint(
                        rel_time_sec=max(0.0, pb.rel_time_sec + shift),
                        cents=pb.cents,
                    )
                    for pb in cur.pitch_bends
                ]
                bends.sort(key=lambda p: p.rel_time_sec)
                merged[-1] = prev.model_copy(
                    update={
                        "offset_sec": max(prev.offset_sec, cur.offset_sec),
                        "velocity": max(prev.velocity, cur.velocity),
                        "confidence": max(prev.confidence, cur.confidence),
                        "pitch_bends": bends,
                    }
                )
            elif gap < 0.0:
                if cur.onset_sec <= prev.onset_sec + 1e-4:
                    if cur.confidence > prev.confidence or cur.velocity > prev.velocity:
                        merged[-1] = cur
                else:
                    merged[-1] = prev.model_copy(update={"offset_sec": cur.onset_sec})
                    merged.append(cur)
            else:
                merged.append(cur)
        out.extend(merged)

    out.sort(key=lambda n: (n.onset_sec, n.pitch))
    return out


def recalibrate_velocity_from_audio(
    notes: list[NoteEvent],
    stem_audio: np.ndarray | None,
    sr: int,
    low_vel: int = 20,
    high_vel: int = 120,
) -> list[NoteEvent]:
    """Recalibrate note velocities from narrow-band attack RMS (f0 + 2nd/3rd harmonics)."""
    if not notes or stem_audio is None or stem_audio.size == 0:
        return list(notes)
    mono = stem_audio.mean(axis=1) if stem_audio.ndim == 2 else stem_audio
    mono = np.asarray(mono, dtype=np.float32)
    if float(np.max(np.abs(mono))) < 1e-5:
        return list(notes)

    nyq = sr * 0.5
    attack_dbs: list[float] = []
    for n in notes:
        i0 = max(0, int(round(n.onset_sec * sr)))
        i1 = min(mono.size, int(round((n.onset_sec + 0.040) * sr)))
        seg = mono[i0:i1]
        if seg.size < 32:
            attack_dbs.append(-60.0)
            continue
        f0 = float(librosa.midi_to_hz(n.pitch))
        energy = 0.0
        for harmonic in (1, 2, 3):
            fh = f0 * harmonic
            if fh >= nyq * 0.92:
                continue
            bw = max(25.0, fh * 0.08)
            lo = max(20.0, fh - bw)
            hi = min(nyq * 0.96, fh + bw)
            if lo >= hi or seg.size <= 24:
                energy += float(np.mean(np.square(seg)))
                continue
            sos = signal.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
            band = signal.sosfilt(sos, seg)
            energy += float(np.mean(np.square(band)))
        rms = float(np.sqrt(max(0.0, energy)))
        attack_dbs.append(linear_to_db(rms, floor_db=-80.0))

    arr = np.array(attack_dbs, dtype=np.float64)
    lo_db = float(np.min(arr))
    hi_db = float(np.max(arr))
    if hi_db - lo_db < 1.5:
        return list(notes)

    out: list[NoteEvent] = []
    span = hi_db - lo_db
    for n, db_val in zip(notes, attack_dbs, strict=False):
        norm = float(np.clip((db_val - lo_db) / span, 0.0, 1.0))
        new_vel = max(low_vel, min(high_vel, int(round(low_vel + norm * (high_vel - low_vel)))))
        out.append(n.model_copy(update={"velocity": new_vel}))
    return out


def compute_scale_diagnostics_and_snap(
    notes: list[NoteEvent],
    estimated_key: str,
    is_drum: bool,
    scale_snap: str = "none",
    harmony_windows: list[HarmonyWindow] | None = None,
) -> tuple[list[NoteEvent], float]:
    """Compute fraction of out-of-scale notes and optionally apply soft snapping."""
    if not notes or is_drum:
        return list(notes), 0.0

    default_pcs = scale_pitch_classes(estimated_key)

    def _pcs_at(t_sec: float) -> frozenset[int]:
        if harmony_windows:
            for w in harmony_windows:
                if w.start_sec <= t_sec < w.end_sec:
                    return w.extended_scale_pcs
            return harmony_windows[-1].extended_scale_pcs
        return default_pcs

    out_of_scale = sum(
        1 for n in notes if (n.pitch % 12) not in _pcs_at(0.5 * (n.onset_sec + n.offset_sec))
    )
    ratio = float(out_of_scale) / float(len(notes))
    if scale_snap != "soft":
        return list(notes), ratio

    snapped: list[NoteEvent] = []
    for n in notes:
        pcs = _pcs_at(0.5 * (n.onset_sec + n.offset_sec))
        if (n.pitch % 12) in pcs:
            snapped.append(n)
            continue
        dur_ms = (n.offset_sec - n.onset_sec) * 1000.0
        if n.confidence < 0.45 and dur_ms < 80.0:
            # Snap to nearest in-scale pitch within +/- 1 semitone.
            candidates = [
                p for p in (n.pitch - 1, n.pitch + 1) if 0 <= p <= 127 and (p % 12) in pcs
            ]
            if candidates:
                snapped.append(n.model_copy(update={"pitch": candidates[0]}))
                continue
        snapped.append(n)
    return snapped, ratio


def _choose_local_grid_subdivisions(
    tick_values: list[int],
    ppq: int,
    grid_mode: str,
) -> int:
    """Return subdivisions per quarter note: 4 (16th), 8 (32nd), or 3 (triplet)."""
    if grid_mode == "16th":
        return 4
    if grid_mode == "32nd":
        return 8
    if grid_mode == "triplet":
        return 3
    if not tick_values:
        return 4
    step_16 = ppq / 4.0
    step_tri = ppq / 3.0
    err_16 = sum((tk - round(tk / step_16) * step_16) ** 2 for tk in tick_values)
    err_tri = sum((tk - round(tk / step_tri) * step_tri) ** 2 for tk in tick_values)
    return 3 if err_tri < err_16 * 0.90 else 4


def _quantize_tick_value(
    raw_tick: int,
    step_ticks: float,
    strength: float,
    max_window_ratio: float,
) -> int:
    grid_tick = round(raw_tick / step_ticks) * step_ticks
    dist = abs(raw_tick - grid_tick)
    if dist > step_ticks * max_window_ratio:
        return raw_tick
    quantized = (1.0 - strength) * float(raw_tick) + strength * float(grid_tick)
    return max(0, int(round(quantized)))


def enforce_tick_integrity(
    items: list[ProcessedNote],
    ppq: int,
    is_drum: bool = False,
) -> list[ProcessedNote]:
    """Guarantee zero zero-length notes and zero same-pitch overlaps in tick space."""
    if not items:
        return []
    min_dur_ticks = max(20, ppq // 8)
    by_pitch: dict[int, list[ProcessedNote]] = {}
    for item in items:
        by_pitch.setdefault(item.note.pitch, []).append(item)

    final: list[ProcessedNote] = []
    for pitch_items in by_pitch.values():
        pitch_items.sort(key=lambda x: (x.onset_tick, -x.note.velocity, -x.note.confidence))
        deduped: list[ProcessedNote] = []
        for cur in pitch_items:
            onset_tk = max(0, cur.onset_tick)
            offset_tk = max(onset_tk + min_dur_ticks, cur.offset_tick)
            cur = ProcessedNote(note=cur.note, onset_tick=onset_tk, offset_tick=offset_tk)
            if deduped and deduped[-1].onset_tick == cur.onset_tick:
                # Collision on identical (pitch, onset_tick): keep higher velocity/confidence.
                prev = deduped[-1]
                if (cur.note.velocity, cur.note.confidence) > (
                    prev.note.velocity,
                    prev.note.confidence,
                ):
                    deduped[-1] = cur
                continue
            deduped.append(cur)

        # Final tick-space overlap trim ensuring prev.offset_tick <= next.onset_tick
        # and strictly positive durations (prev.offset_tick > prev.onset_tick).
        for idx in range(len(deduped) - 1):
            prev = deduped[idx]
            nxt = deduped[idx + 1]
            if prev.offset_tick > nxt.onset_tick:
                trimmed_off = nxt.onset_tick
                if trimmed_off <= prev.onset_tick:
                    trimmed_off = prev.onset_tick + 1
                deduped[idx] = ProcessedNote(
                    note=prev.note,
                    onset_tick=prev.onset_tick,
                    offset_tick=trimmed_off,
                )
        final.extend(deduped)

    if is_drum:
        # Also honor Open HH (46) choke by Closed HH (42) in tick space.
        closed_ticks = sorted(x.onset_tick for x in final if x.note.pitch == 42)
        choked: list[ProcessedNote] = []
        for item in final:
            if item.note.pitch == 46:
                choke_tk = next(
                    (ct for ct in closed_ticks if item.onset_tick < ct < item.offset_tick),
                    None,
                )
                if choke_tk is not None:
                    item = ProcessedNote(
                        note=item.note,
                        onset_tick=item.onset_tick,
                        offset_tick=max(item.onset_tick + 1, choke_tk),
                    )
            choked.append(item)
        final = choked

    final.sort(key=lambda x: (x.onset_tick, x.note.pitch))
    return final


def _preclean_track_notes(
    track_ir: TrackIR,
    config: PostProcessConfig,
    stem_audio: np.ndarray | None,
    sr: int,
) -> list[NoteEvent]:
    track_name = track_ir.track_name
    is_drum = track_ir.is_drum
    min_ms = float(config.min_note_duration_ms.get(track_name, 40.0))

    notes = _filter_range_and_min_duration(track_ir.notes, track_name, min_ms)
    if config.harmonic_suppression:
        notes = suppress_harmonic_ghosts(notes, track_name)
    notes = merge_fragments_and_trim_overlaps_sec(notes, is_drum=is_drum)
    if (
        config.recalibrate_velocity_from_audio
        and not is_drum
        and track_ir.source_model != "transkun_v2"
        and stem_audio is not None
    ):
        notes = recalibrate_velocity_from_audio(notes, stem_audio, sr)
    return notes


def _apply_step2_idiom_track(
    notes: list[NoteEvent],
    track_name: TrackKind,
    beat_grid: BeatGrid,
    config: PostProcessConfig,
    diag: TheoryDiagnostics,
) -> list[NoteEvent]:
    min_sec = max(0.005, float(config.min_note_duration_ms.get(track_name, 40.0)) / 1000.0)
    t_cfg = config.theory
    if track_name == "guitar":
        return enforce_guitar_idiom(notes, t_cfg, min_duration_sec=min_sec, diag=diag)
    if track_name == "drums":
        return enforce_drum_limb_constraints(notes, beat_grid, t_cfg, diag=diag)
    if track_name in ("vocals", "bass"):
        return smooth_melodic_leaps(notes, track_name, t_cfg, diag=diag)
    return notes


def _finalize_track_ticks(
    track_ir: TrackIR,
    notes: list[NoteEvent],
    controls: list[ControlEvent],
    beat_grid: BeatGrid,
    config: PostProcessConfig,
    ppq: int,
    harmony_windows: list[HarmonyWindow] | None,
    diag: TheoryDiagnostics,
) -> ProcessedTrack:
    track_name = track_ir.track_name
    is_drum = track_ir.is_drum
    t_cfg = config.theory

    notes, out_of_scale_ratio = compute_scale_diagnostics_and_snap(
        notes,
        beat_grid.estimated_key,
        is_drum=is_drum,
        scale_snap=config.scale_snap,
        harmony_windows=harmony_windows,
    )

    mapper = TempoTickMapper(beat_grid.tempo_map, ppq=ppq)
    effective_strength = 0.0 if beat_grid.beat_fallback_used else config.quantize_strength

    raw_on_ticks = [mapper.sec_to_tick(n.onset_sec) for n in notes]
    beat_bins: dict[int, list[int]] = {}
    for tk in raw_on_ticks:
        beat_bins.setdefault(tk // ppq, []).append(tk)

    bar_subdivs: dict[int, int] = {}
    for b_idx, tks in beat_bins.items():
        bar_subdivs[b_idx] = _choose_local_grid_subdivisions(tks, ppq, config.quantize_grid)

    use_step3 = t_cfg.step3_groove and not beat_grid.beat_fallback_used
    swing_ratio = 0.50
    if use_step3 and t_cfg.preserve_swing and config.quantize_grid in ("auto", "16th"):
        swing_ratio = estimate_local_swing_ratio(raw_on_ticks, ppq=ppq)
        if swing_ratio > 0.55:
            diag.inc("swing_tracks_detected")

    tick_tuples: list[tuple[NoteEvent, int, int]] = []
    for n, raw_on_tk in zip(notes, raw_on_ticks, strict=False):
        raw_off_tk = max(raw_on_tk + 1, mapper.sec_to_tick(n.offset_sec))
        if effective_strength > 0.0:
            subdiv = bar_subdivs.get(raw_on_tk // ppq, 4)
            step_tk = float(ppq) / float(subdiv)
            if use_step3 and (t_cfg.metrical_hierarchy_quantize or swing_ratio > 0.55):
                q_on_tk = quantize_tick_metrical(
                    raw_tick=raw_on_tk,
                    ppq=ppq,
                    subdiv=subdiv,
                    strength=effective_strength,
                    max_window_ratio=config.quantize_max_window_ratio,
                    confidence=n.confidence,
                    swing_ratio=swing_ratio,
                    time_sigs=beat_grid.time_signatures,
                    use_hierarchy=t_cfg.metrical_hierarchy_quantize,
                )
            else:
                q_on_tk = _quantize_tick_value(
                    raw_on_tk, step_tk, effective_strength, config.quantize_max_window_ratio
                )

            if is_drum:
                q_off_tk = q_on_tk + max(1, raw_off_tk - raw_on_tk)
            else:
                q_off_tk = _quantize_tick_value(
                    raw_off_tk, step_tk, effective_strength, config.quantize_max_window_ratio
                )
                if q_off_tk <= q_on_tk:
                    q_off_tk = q_on_tk + max(20, ppq // 8)
        else:
            q_on_tk = raw_on_tk
            q_off_tk = raw_off_tk

        tick_tuples.append((n, q_on_tk, q_off_tk))

    if use_step3 and t_cfg.normalize_note_durations and not is_drum:
        chord_boundary_ticks: list[int] = []
        if harmony_windows and len(harmony_windows) >= 2:
            for w_a, w_b in zip(harmony_windows[:-1], harmony_windows[1:], strict=False):
                if w_a.chord_label != w_b.chord_label:
                    chord_boundary_ticks.append(mapper.sec_to_tick(w_b.start_sec))
        tick_tuples = normalize_musical_durations_ticks(
            tick_tuples,
            track_name=track_name,
            ppq=ppq,
            strength=effective_strength,
            windows=harmony_windows or [],
            chord_boundary_ticks=sorted(set(chord_boundary_ticks)),
            diag=diag,
        )

    if t_cfg.step3_groove and t_cfg.metrical_velocity_smoothing:
        tick_tuples = smooth_metrical_velocities(
            tick_tuples,
            track_name=track_name,
            ppq=ppq,
            time_sigs=beat_grid.time_signatures,
            config=t_cfg,
            diag=diag,
        )

    processed_notes = [
        ProcessedNote(note=n, onset_tick=on_tk, offset_tick=off_tk)
        for n, on_tk, off_tk in tick_tuples
    ]
    processed_notes = enforce_tick_integrity(processed_notes, ppq=ppq, is_drum=is_drum)

    # Sync second-space timestamps and relative pitch bends to final enforced tick coordinates.
    synced_notes: list[ProcessedNote] = []
    for item in processed_notes:
        on_sec = mapper.tick_to_sec(item.onset_tick)
        off_sec = max(on_sec + 1e-3, mapper.tick_to_sec(item.offset_tick))
        dur_old = max(1e-6, item.note.offset_sec - item.note.onset_sec)
        dur_new = off_sec - on_sec
        clamped_bends = [
            PitchBendPoint(
                rel_time_sec=max(0.0, min(dur_new, pb.rel_time_sec * (dur_new / dur_old))),
                cents=pb.cents,
            )
            for pb in item.note.pitch_bends
        ]
        synced_notes.append(
            ProcessedNote(
                note=item.note.model_copy(
                    update={
                        "onset_sec": on_sec,
                        "offset_sec": off_sec,
                        "pitch_bends": clamped_bends,
                    }
                ),
                onset_tick=item.onset_tick,
                offset_tick=item.offset_tick,
            )
        )

    processed_controls = [
        ProcessedControl(control=c, tick=max(0, mapper.sec_to_tick(c.time_sec)))
        for c in sorted(controls, key=lambda c: (c.time_sec, c.cc_number))
    ]

    return ProcessedTrack(
        track_ir=track_ir,
        notes=synced_notes,
        controls=processed_controls,
        out_of_scale_ratio=out_of_scale_ratio,
    )


def _snapshot_processed_tracks(
    active_irs: list[TrackIR],
    track_notes: dict[TrackKind, list[NoteEvent]],
    track_controls: dict[TrackKind, list[ControlEvent]],
    beat_grid: BeatGrid,
    ppq: int,
) -> list[ProcessedTrack]:
    """Snapshot current second-space notes/controls into tick-aligned ProcessedTracks."""
    mapper = TempoTickMapper(beat_grid.tempo_map, ppq=ppq)
    snapshot: list[ProcessedTrack] = []
    for ir in active_irs:
        tname = ir.track_name
        notes = track_notes.get(tname, [])
        controls = track_controls.get(tname, [])
        if not notes and not controls:
            continue
        pnotes: list[ProcessedNote] = []
        for n in sorted(notes, key=lambda x: (x.onset_sec, x.pitch)):
            on_tk = max(0, mapper.sec_to_tick(n.onset_sec))
            off_tk = max(on_tk + 1, mapper.sec_to_tick(n.offset_sec))
            pnotes.append(
                ProcessedNote(note=n.model_copy(deep=True), onset_tick=on_tk, offset_tick=off_tk)
            )
        pctrls = [
            ProcessedControl(
                control=c.model_copy(deep=True), tick=max(0, mapper.sec_to_tick(c.time_sec))
            )
            for c in sorted(controls, key=lambda c: (c.time_sec, c.cc_number))
        ]
        snapshot.append(ProcessedTrack(track_ir=ir, notes=pnotes, controls=pctrls))
    return snapshot


def postprocess_ensemble(
    ordered_irs: list[TrackIR],
    beat_grid: BeatGrid,
    config: PostProcessConfig,
    ppq: int = 480,
    stem_audios: dict[TrackKind, tuple[np.ndarray, int]] | None = None,
    default_sr: int = 44100,
    capture_intermediates: bool = False,
) -> EnsemblePostProcessResult:
    """Execute Stage 5 across an ensemble of tracks with optional Step 1-3 theory refinement."""
    t_cfg = config.theory
    diag = TheoryDiagnostics(applied_steps=t_cfg.enabled_step_names)
    stems = stem_audios or {}
    intermediates: dict[str, list[ProcessedTrack]] = {}

    track_notes: dict[TrackKind, list[NoteEvent]] = {}
    track_controls: dict[TrackKind, list[ControlEvent]] = {}
    active_irs: list[TrackIR] = []

    for ir in ordered_irs:
        if not ir.active or not ir.notes:
            if ir.controls:
                active_irs.append(ir)
                track_notes[ir.track_name] = []
                track_controls[ir.track_name] = list(ir.controls)
            continue
        active_irs.append(ir)
        stem_pair = stems.get(ir.track_name)
        s_audio = stem_pair[0] if stem_pair is not None else None
        s_sr = stem_pair[1] if stem_pair is not None else default_sr
        track_notes[ir.track_name] = _preclean_track_notes(ir, config, s_audio, s_sr)
        track_controls[ir.track_name] = list(ir.controls)

    if capture_intermediates:
        intermediates["preclean"] = _snapshot_processed_tracks(
            active_irs, track_notes, track_controls, beat_grid, ppq
        )

    # Step 2: Instrument idiom & physical playing constraints (run before harmony voting)
    if t_cfg.step2_idiom:
        for ir in active_irs:
            tname = ir.track_name
            if track_notes.get(tname):
                track_notes[tname] = _apply_step2_idiom_track(
                    track_notes[tname], tname, beat_grid, config, diag
                )
        if capture_intermediates:
            intermediates["theory_step2"] = _snapshot_processed_tracks(
                active_irs, track_notes, track_controls, beat_grid, ppq
            )

    # Step 1: Hybrid Viterbi harmony, voice-leading pitch correction & chord-boundary bleed trim
    harmony_windows: list[HarmonyWindow] | None = None
    effective_grid = beat_grid
    if t_cfg.step1_harmony:
        harmony_windows, refined_chords = estimate_hybrid_harmony(track_notes, beat_grid, t_cfg)
        if refined_chords:
            effective_grid = beat_grid.model_copy(update={"chords": refined_chords})
            diag.inc("chords_refined", sum(1 for c in refined_chords if c.chord != "N"))
        for ir in active_irs:
            tname = ir.track_name
            if not track_notes.get(tname) or ir.is_drum:
                continue
            min_sec = max(0.005, float(config.min_note_duration_ms.get(tname, 40.0)) / 1000.0)
            corrected = apply_harmonic_pitch_correction(
                track_notes[tname],
                track_name=tname,
                windows=harmony_windows,
                beat_grid=effective_grid,
                config=t_cfg,
                diag=diag,
            )
            trimmed_notes, updated_ctrls = trim_chord_boundary_bleed(
                corrected,
                track_controls[tname],
                track_name=tname,
                windows=harmony_windows,
                config=t_cfg,
                min_duration_sec=min_sec,
                diag=diag,
            )
            track_notes[tname] = merge_fragments_and_trim_overlaps_sec(trimmed_notes, is_drum=False)
            track_controls[tname] = updated_ctrls
        if capture_intermediates:
            intermediates["theory_step1"] = _snapshot_processed_tracks(
                active_irs, track_notes, track_controls, effective_grid, ppq
            )

    # Step 3 (cross-track phase): Kick x Bass onset lock
    if t_cfg.step3_groove:
        min_bass_sec = max(0.005, float(config.min_note_duration_ms.get("bass", 50.0)) / 1000.0)
        align_kick_and_bass(track_notes, t_cfg, min_bass_dur_sec=min_bass_sec, diag=diag)

    # Finalize tick quantization, Step 3 metrical groove/duration/velocity, and integrity guards
    processed_tracks: list[ProcessedTrack] = []
    for ir in active_irs:
        tname = ir.track_name
        proc = _finalize_track_ticks(
            ir,
            notes=track_notes[tname],
            controls=track_controls[tname],
            beat_grid=effective_grid,
            config=config,
            ppq=ppq,
            harmony_windows=harmony_windows,
            diag=diag,
        )
        processed_tracks.append(proc)

    return EnsemblePostProcessResult(
        tracks=processed_tracks,
        beat_grid=effective_grid,
        theory_diagnostics=diag,
        intermediate_tracks=intermediates,
    )


def postprocess_track(
    track_ir: TrackIR,
    beat_grid: BeatGrid,
    config: PostProcessConfig,
    ppq: int = 480,
    stem_audio: np.ndarray | None = None,
    sr: int = 44100,
) -> ProcessedTrack:
    """Execute full Stage 5 post-processing on a single TrackIR."""
    if not track_ir.active or not track_ir.notes:
        if not track_ir.controls:
            return ProcessedTrack(track_ir=track_ir)
        mapper = TempoTickMapper(beat_grid.tempo_map, ppq=ppq)
        processed_controls = [
            ProcessedControl(control=c, tick=max(0, mapper.sec_to_tick(c.time_sec)))
            for c in sorted(track_ir.controls, key=lambda c: (c.time_sec, c.cc_number))
        ]
        return ProcessedTrack(track_ir=track_ir, controls=processed_controls)

    stems: dict[TrackKind, tuple[np.ndarray, int]] = {}
    if stem_audio is not None:
        stems[track_ir.track_name] = (stem_audio, sr)
    res = postprocess_ensemble(
        [track_ir],
        beat_grid=beat_grid,
        config=config,
        ppq=ppq,
        stem_audios=stems,
        default_sr=sr,
    )
    return res.tracks[0] if res.tracks else ProcessedTrack(track_ir=track_ir)
