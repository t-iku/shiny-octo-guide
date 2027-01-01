"""Stage 6: SMF Format 1 assembly, Pitch Bend safety, FluidSynth audit, PianoRoll JSON & PNG."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Literal

import mido
import numpy as np
import soundfile as sf

from music2midi.config import OutputConfig
from music2midi.registry import get_default_model_dir
from music2midi.schemas.ir import BeatGrid, TrackIR
from music2midi.schemas.pianoroll import PianoRollNote, PianoRollPayload, PianoRollTrack
from music2midi.stages.postprocess import ProcessedControl, ProcessedNote, ProcessedTrack
from music2midi.utils.audio import load_audio_normalized
from music2midi.utils.midi import TempoTickMapper, compute_bar_lines_sec, to_mido_key_signature

logger = logging.getLogger(__name__)

# Deterministic event priority order at identical ticks (spec Section 3 Stage 6):
# 1. Meta -> 2. Program Change -> 3. RPN/CC -> 4. Note Off -> 5. Pitch Bend -> 6. Note On
_PRIO_META = 1
_PRIO_PROGRAM = 2
_PRIO_CC = 3
_PRIO_NOTE_OFF = 4
_PRIO_PITCH_BEND = 5
_PRIO_NOTE_ON = 6


def _cents_to_pitchwheel(cents: float, bend_range_semitones: int) -> int:
    max_cents = float(bend_range_semitones * 100)
    ratio = max(-1.0, min(1.0, float(cents) / max_cents))
    val = int(round(ratio * 8191.0))
    return max(-8192, min(8191, val))


def _choose_bend_range_semitones(track: ProcessedTrack) -> int:
    max_abs = 0.0
    for item in track.notes:
        for pb in item.note.pitch_bends:
            max_abs = max(max_abs, abs(pb.cents))
    if max_abs > 1200.0:
        return 24
    if max_abs > 200.0:
        return 12
    return 2


def _build_conductor_track(beat_grid: BeatGrid, ppq: int) -> mido.MidiTrack:
    events: list[tuple[int, int, int, mido.MetaMessage]] = []
    seq = 0
    events.append((0, _PRIO_META, seq, mido.MetaMessage("track_name", name="Conductor", time=0)))
    seq += 1
    events.append((0, _PRIO_META, seq, mido.MetaMessage("text", text="music2midi v0.1.0", time=0)))
    seq += 1

    for ts in sorted(beat_grid.time_signatures, key=lambda x: x.tick):
        events.append(
            (
                max(0, ts.tick),
                _PRIO_META,
                seq,
                mido.MetaMessage(
                    "time_signature",
                    numerator=ts.numerator,
                    denominator=ts.denominator,
                    clocks_per_click=24,
                    notated_32nd_notes_per_beat=8,
                    time=0,
                ),
            )
        )
        seq += 1

    key_str = to_mido_key_signature(beat_grid.estimated_key)
    events.append((0, _PRIO_META, seq, mido.MetaMessage("key_signature", key=key_str, time=0)))
    seq += 1

    for tm in sorted(beat_grid.tempo_map, key=lambda x: x.tick):
        events.append(
            (
                max(0, tm.tick),
                _PRIO_META,
                seq,
                mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tm.bpm), time=0),
            )
        )
        seq += 1

    events.sort(key=lambda e: (e[0], e[1], e[2]))
    track = mido.MidiTrack()
    last_tick = 0
    for tick, _, _, msg in events:
        delta = max(0, tick - last_tick)
        track.append(msg.copy(time=delta))
        last_tick = max(last_tick, tick)
    track.append(mido.MetaMessage("end_of_track", time=0))
    return track


def _active_note_intervals(
    track: ProcessedTrack,
) -> list[tuple[int, int, int]]:
    """Return sorted list of (tick, delta_active, velocity_priority) sweep points."""
    deltas: list[tuple[int, int]] = []
    for item in track.notes:
        deltas.append((item.onset_tick, 1))
        deltas.append((item.offset_tick, -1))
    deltas.sort(key=lambda d: (d[0], d[1]))  # note_off (-1) before note_on (+1) at same tick
    intervals: list[tuple[int, int, int]] = []
    active = 0
    for tick, d in deltas:
        active += d
        intervals.append((tick, active, 0))
    return intervals


def _active_count_at_tick(sweep: list[tuple[int, int, int]], tick: int) -> int:
    count = 0
    for tk, act, _ in sweep:
        if tk > tick:
            break
        count = act
    return count


def _build_instrument_track(
    proc: ProcessedTrack,
    beat_grid: BeatGrid,
    ppq: int,
    poly_bend_policy: Literal["monophonic_only", "dominant_note", "off"] = "monophonic_only",
) -> mido.MidiTrack:
    ir = proc.track_ir
    ch = ir.midi_channel
    is_drum = ir.is_drum
    mapper = TempoTickMapper(beat_grid.tempo_map, ppq=ppq)

    # Sort tuples: (tick, priority, sub_priority, seq, message)
    events: list[tuple[int, int, int, int, mido.Message | mido.MetaMessage]] = []
    seq = 0

    def _add(tick: int, prio: int, msg: mido.Message | mido.MetaMessage, sub: int = 0) -> None:
        nonlocal seq
        events.append((max(0, tick), prio, sub, seq, msg))
        seq += 1

    _add(0, _PRIO_META, mido.MetaMessage("track_name", name=ir.track_name, time=0))
    _add(
        0, _PRIO_PROGRAM, mido.Message("program_change", channel=ch, program=ir.gm_program, time=0)
    )

    allow_bends = (not is_drum) and (poly_bend_policy != "off")
    has_bends = allow_bends and any(bool(n.note.pitch_bends) for n in proc.notes)
    bend_range = _choose_bend_range_semitones(proc) if has_bends else 2

    if has_bends:
        # RPN 0,0 Pitch Bend Sensitivity + RPN Null
        _add(0, _PRIO_CC, mido.Message("control_change", channel=ch, control=101, value=0, time=0))
        _add(0, _PRIO_CC, mido.Message("control_change", channel=ch, control=100, value=0, time=0))
        _add(
            0,
            _PRIO_CC,
            mido.Message("control_change", channel=ch, control=6, value=bend_range, time=0),
        )
        _add(0, _PRIO_CC, mido.Message("control_change", channel=ch, control=38, value=0, time=0))
        _add(
            0, _PRIO_CC, mido.Message("control_change", channel=ch, control=101, value=127, time=0)
        )
        _add(
            0, _PRIO_CC, mido.Message("control_change", channel=ch, control=100, value=127, time=0)
        )

    for cc in proc.controls:
        _add(
            cc.tick,
            _PRIO_CC,
            mido.Message(
                "control_change",
                channel=ch,
                control=cc.control.cc_number,
                value=cc.control.value,
                time=0,
            ),
        )

    sweep = _active_note_intervals(proc) if has_bends else []

    for idx, item in enumerate(proc.notes):
        n = item.note
        _add(
            item.onset_tick,
            _PRIO_NOTE_ON,
            mido.Message("note_on", channel=ch, note=n.pitch, velocity=n.velocity, time=0),
        )
        _add(
            item.offset_tick,
            _PRIO_NOTE_OFF,
            mido.Message("note_off", channel=ch, note=n.pitch, velocity=0, time=0),
        )

        if not has_bends or not n.pitch_bends:
            continue

        emitted_nonzero = False
        last_pw = 0
        for pb in n.pitch_bends:
            abs_sec = n.onset_sec + pb.rel_time_sec
            pb_tick = max(item.onset_tick, min(item.offset_tick, mapper.sec_to_tick(abs_sec)))
            if pb_tick == item.offset_tick:
                continue
            if poly_bend_policy == "monophonic_only":
                if _active_count_at_tick(sweep, pb_tick) != 1:
                    if last_pw != 0:
                        _add(
                            pb_tick,
                            _PRIO_PITCH_BEND,
                            mido.Message("pitchwheel", channel=ch, pitch=0, time=0),
                            sub=0,
                        )
                        last_pw = 0
                    continue
            elif poly_bend_policy == "dominant_note":
                # Only allow if no strictly louder concurrent note overlaps at pb_tick.
                stronger_active = any(
                    other_i != idx
                    and other.onset_tick <= pb_tick < other.offset_tick
                    and (other.note.velocity, other.note.confidence) > (n.velocity, n.confidence)
                    for other_i, other in enumerate(proc.notes)
                )
                if stronger_active:
                    continue

            pw = _cents_to_pitchwheel(pb.cents, bend_range)
            if pw != last_pw:
                _add(
                    pb_tick,
                    _PRIO_PITCH_BEND,
                    mido.Message("pitchwheel", channel=ch, pitch=pw, time=0),
                    sub=0 if pw == 0 else 1,
                )
                last_pw = pw
                if pw != 0:
                    emitted_nonzero = True

        # Mandatory Pitch Bend Reset (0) on note_off tick whenever a non-zero bend was emitted.
        if emitted_nonzero:
            _add(
                item.offset_tick,
                _PRIO_PITCH_BEND,
                mido.Message("pitchwheel", channel=ch, pitch=0, time=0),
                sub=0,
            )

    # Sort deterministically by (tick, priority, sub_priority, seq)
    events.sort(key=lambda e: (e[0], e[1], e[2], e[3]))
    # Deduplicate consecutive identical pitchwheel messages at the exact same tick.
    track = mido.MidiTrack()
    last_tick = 0
    last_pw_sent: tuple[int, int] | None = None
    for tick, _, _, _, msg in events:
        if msg.type == "pitchwheel":
            key = (tick, int(msg.pitch))
            if last_pw_sent == key:
                continue
            last_pw_sent = key
        delta = max(0, tick - last_tick)
        track.append(msg.copy(time=delta))
        last_tick = max(last_tick, tick)
    track.append(mido.MetaMessage("end_of_track", time=0))
    return track


def build_smf_midi(
    processed_tracks: list[ProcessedTrack],
    beat_grid: BeatGrid,
    ppq: int = 480,
    poly_bend_policy: Literal["monophonic_only", "dominant_note", "off"] = "monophonic_only",
) -> mido.MidiFile:
    """Assemble SMF Format 1 MIDI object with Track 0 conductor and instrument tracks."""
    mid = mido.MidiFile(type=1, ticks_per_beat=ppq)
    mid.tracks.append(_build_conductor_track(beat_grid, ppq))
    for proc in processed_tracks:
        if not proc.notes and not proc.controls:
            continue
        mid.tracks.append(
            _build_instrument_track(proc, beat_grid, ppq=ppq, poly_bend_policy=poly_bend_policy)
        )
    return mid


def export_midi_files(
    processed_tracks: list[ProcessedTrack],
    beat_grid: BeatGrid,
    output_midi: Path,
    config: OutputConfig,
    poly_bend_policy: Literal["monophonic_only", "dominant_note", "off"] = "monophonic_only",
) -> tuple[Path, dict[str, Path]]:
    """Save merged SMF Format 1 MIDI and optional per-track split MIDI files."""
    output_midi.parent.mkdir(parents=True, exist_ok=True)
    mid = build_smf_midi(
        processed_tracks,
        beat_grid,
        ppq=config.ppq,
        poly_bend_policy=poly_bend_policy,
    )
    mid.save(str(output_midi))

    split_paths: dict[str, Path] = {}
    if config.split_tracks:
        for proc in processed_tracks:
            if not proc.notes and not proc.controls:
                continue
            part_path = output_midi.with_name(f"{output_midi.stem}.{proc.track_ir.track_name}.mid")
            part_mid = build_smf_midi(
                [proc],
                beat_grid,
                ppq=config.ppq,
                poly_bend_policy=poly_bend_policy,
            )
            part_mid.save(str(part_path))
            split_paths[proc.track_ir.track_name] = part_path
    return output_midi, split_paths


def build_pianoroll_payload(
    job_id: str,
    processed_tracks: list[ProcessedTrack],
    beat_grid: BeatGrid,
    ppq: int,
    stem_paths: dict[str, Path],
) -> PianoRollPayload:
    """Build Web UI-ready PianoRollPayload JSON schema."""
    tracks_payload: list[PianoRollTrack] = []
    for proc in processed_tracks:
        ir = proc.track_ir
        stem_p = stem_paths.get(ir.track_name)
        tracks_payload.append(
            PianoRollTrack(
                name=ir.track_name,
                midi_channel=ir.midi_channel,
                gm_program=ir.gm_program,
                is_drum=ir.is_drum,
                stem_audio_path=str(stem_p) if stem_p is not None else None,
                notes=[
                    PianoRollNote(
                        pitch=item.note.pitch,
                        onset_sec=item.note.onset_sec,
                        offset_sec=item.note.offset_sec,
                        onset_tick=item.onset_tick,
                        offset_tick=item.offset_tick,
                        velocity=item.note.velocity,
                        confidence=item.note.confidence,
                    )
                    for item in proc.notes
                ],
                controls=[c.control for c in proc.controls],
            )
        )

    bar_lines = compute_bar_lines_sec(beat_grid.downbeats_sec, beat_grid.duration_sec)
    return PianoRollPayload(
        job_id=job_id,
        ppq=ppq,
        duration_sec=beat_grid.duration_sec,
        tempo_map=beat_grid.tempo_map,
        time_signatures=beat_grid.time_signatures,
        bar_lines_sec=bar_lines,
        tracks=tracks_payload,
    )


def render_pianoroll_png(payload: PianoRollPayload, out_path: Path) -> Path | None:
    """Render a multi-track color-coded piano roll PNG using matplotlib (optional)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.patches as patches
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning("matplotlib unavailable; skipping piano roll PNG: %s", exc)
        return None

    colors = {
        "piano": "#3b82f6",
        "bass": "#10b981",
        "guitar": "#f59e0b",
        "vocals": "#ef4444",
        "other": "#8b5cf6",
        "drums": "#6b7280",
    }

    fig, ax = plt.subplots(figsize=(14, 5), dpi=120)
    for bar_t in payload.bar_lines_sec:
        ax.axvline(bar_t, color="#e5e7eb", linewidth=0.6, zorder=0)

    pitches_seen: list[int] = []
    for tr in payload.tracks:
        color = colors.get(tr.name, "#374151")
        label_used = False
        for n in tr.notes:
            pitches_seen.append(n.pitch)
            rect = patches.Rectangle(
                (n.onset_sec, n.pitch - 0.4),
                max(0.02, n.offset_sec - n.onset_sec),
                0.8,
                facecolor=color,
                alpha=0.35 + 0.65 * (n.velocity / 127.0),
                edgecolor="none",
                label=tr.name if not label_used else None,
            )
            ax.add_patch(rect)
            label_used = True

    ax.set_xlim(0.0, max(1.0, payload.duration_sec))
    if pitches_seen:
        ax.set_ylim(max(0, min(pitches_seen) - 3), min(127, max(pitches_seen) + 3))
    else:
        ax.set_ylim(24, 96)
    ax.set_xlabel("Time (sec)")
    ax.set_ylabel("MIDI Pitch")
    ax.set_title(f"music2midi Piano Roll ({payload.job_id})")
    if pitches_seen:
        ax.legend(loc="upper right", ncol=6, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path))
    plt.close(fig)
    return out_path


def resolve_soundfont_path(
    explicit: Path | None = None,
    model_dir: Path | None = None,
) -> Path | None:
    """Resolve SoundFont (.sf2) following spec order: config -> env -> system -> model_dir."""
    if explicit is not None and explicit.is_file():
        return explicit
    env_sf = os.environ.get("MUSIC2MIDI_SOUNDFONT")
    if env_sf and Path(env_sf).is_file():
        return Path(env_sf)

    system_candidates = (
        Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
        Path("/usr/share/sounds/sf2/default-GM.sf2"),
        Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
        Path("/usr/share/sounds/sf2/TimGM6mb.sf2"),
    )
    for cand in system_candidates:
        if cand.is_file():
            return cand

    sf_dir = get_default_model_dir(model_dir) / "soundfonts"
    if sf_dir.is_dir():
        found = sorted(sf_dir.glob("*.sf2"))
        if found:
            return found[0]
    return None


def render_audit_audio(
    midi_path: Path,
    source_audio_path: Path | None,
    output_stem: Path,
    config: OutputConfig,
    model_dir: Path | None = None,
    sample_rate: int = 44100,
) -> tuple[Path | None, Path | None, list[str]]:
    """Render MIDI to audit WAV and A/B comparison WAV using FluidSynth if available."""
    warnings: list[str] = []
    fluidsynth_bin = shutil.which("fluidsynth")
    if fluidsynth_bin is None:
        warnings.append("FluidSynth binary not installed; skipping audit WAV rendering.")
        return None, None, warnings

    sf2 = resolve_soundfont_path(config.soundfont_path, model_dir=model_dir)
    if sf2 is None:
        warnings.append("No SoundFont (.sf2) found; skipping audit WAV rendering.")
        return None, None, warnings

    audit_wav = output_stem.with_suffix(".audit.wav")
    audit_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        fluidsynth_bin,
        "-ni",
        "-F",
        str(audit_wav),
        "-r",
        str(sample_rate),
        str(sf2),
        str(midi_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not audit_wav.is_file():
        warnings.append(f"FluidSynth rendering failed: {proc.stderr.strip()}")
        return None, None, warnings

    ab_wav: Path | None = None
    if source_audio_path is not None and source_audio_path.is_file():
        try:
            orig = load_audio_normalized(source_audio_path, target_sr=sample_rate).stereo
            midi_data, midi_sr = sf.read(str(audit_wav), dtype="float32", always_2d=True)
            if int(midi_sr) != sample_rate:
                from music2midi.utils.audio import resample_audio

                midi_data = resample_audio(midi_data, int(midi_sr), sample_rate)
            target_len = max(orig.shape[0], midi_data.shape[0])
            if orig.shape[0] < target_len:
                orig = np.pad(orig, ((0, target_len - orig.shape[0]), (0, 0)))
            if midi_data.shape[0] < target_len:
                midi_data = np.pad(midi_data, ((0, target_len - midi_data.shape[0]), (0, 0)))

            if config.audit_mix_mode == "stereo_split":
                left = np.mean(orig, axis=1)
                right = np.mean(midi_data, axis=1)
                ab = np.stack([left, right], axis=1)
            else:
                ab = 0.5 * orig + 0.5 * midi_data
            peak = float(np.max(np.abs(ab))) if ab.size else 0.0
            if peak > 0.99:
                ab = ab * (0.99 / peak)
            ab_wav = output_stem.with_suffix(".ab_mix.wav")
            sf.write(str(ab_wav), ab.astype(np.float32), sample_rate, subtype="PCM_16")
        except Exception as exc:
            warnings.append(f"Failed to build A/B comparison WAV: {exc}")
            ab_wav = None

    return audit_wav, ab_wav, warnings


def resolve_intermediates_dir(
    output_midi: Path,
    explicit_dir: Path | None = None,
) -> Path:
    """Resolve destination directory for intermediate stage artifacts."""
    if explicit_dir is not None:
        return explicit_dir
    return output_midi.parent / f"{output_midi.stem}_intermediates"


def build_raw_processed_tracks(
    track_irs: list[TrackIR],
    beat_grid: BeatGrid,
    ppq: int = 480,
) -> list[ProcessedTrack]:
    """Convert raw Stage 4 TrackIR events into tick-synchronized ProcessedTracks."""
    mapper = TempoTickMapper(beat_grid.tempo_map, ppq=ppq)
    out: list[ProcessedTrack] = []
    for ir in track_irs:
        if not ir.active or (not ir.notes and not ir.controls):
            continue
        pnotes: list[ProcessedNote] = []
        for n in sorted(ir.notes, key=lambda x: (x.onset_sec, x.pitch)):
            on_tk = max(0, mapper.sec_to_tick(n.onset_sec))
            off_tk = max(on_tk + 1, mapper.sec_to_tick(n.offset_sec))
            pnotes.append(ProcessedNote(note=n, onset_tick=on_tk, offset_tick=off_tk))
        pctrls = [
            ProcessedControl(control=c, tick=max(0, mapper.sec_to_tick(c.time_sec)))
            for c in sorted(ir.controls, key=lambda c: (c.time_sec, c.cc_number))
        ]
        out.append(ProcessedTrack(track_ir=ir, notes=pnotes, controls=pctrls))
    return out


def export_intermediates(
    *,
    job_id: str,
    output_midi: Path,
    intermediates_dir: Path,
    beat_grid: BeatGrid,
    effective_beat_grid: BeatGrid,
    ordered_irs: list[TrackIR],
    stem_paths: dict[str, Path],
    intermediate_tracks: dict[str, list[ProcessedTrack]],
    ppq: int = 480,
    poly_bend_policy: Literal["monophonic_only", "dominant_note", "off"] = "monophonic_only",
    preprocessed_wav_src: Path | None = None,
    vocal_f0_src: Path | None = None,
) -> Path:
    """Write stage-by-stage intermediate artifacts (audio, JSON IR, comparison MIDIs, manifest)."""
    import json

    intermediates_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def _record(path: Path) -> None:
        written.append(path.relative_to(intermediates_dir).as_posix())

    # 01_preprocess
    prep_dir = intermediates_dir / "01_preprocess"
    prep_dst = prep_dir / "preprocessed.wav"
    if preprocessed_wav_src is not None and preprocessed_wav_src.is_file():
        prep_dir.mkdir(parents=True, exist_ok=True)
        if preprocessed_wav_src.resolve() != prep_dst.resolve():
            shutil.copy2(preprocessed_wav_src, prep_dst)
        _record(prep_dst)
    elif prep_dst.is_file():
        _record(prep_dst)

    # 02_structure
    struct_dir = intermediates_dir / "02_structure"
    struct_dir.mkdir(parents=True, exist_ok=True)
    struct_path = struct_dir / "structure.json"
    struct_path.write_text(beat_grid.model_dump_json(indent=2), encoding="utf-8")
    _record(struct_path)

    # 03_stems
    if stem_paths:
        stems_dir = intermediates_dir / "03_stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        for tr_name, src in sorted(stem_paths.items()):
            if src.is_file():
                dst = stems_dir / f"{tr_name}{src.suffix}"
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
                _record(dst)

    # 04_raw_transcription
    raw_dir = intermediates_dir / "04_raw_transcription"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for ir in ordered_irs:
        ir_path = raw_dir / f"{ir.track_name}.json"
        ir_path.write_text(ir.model_dump_json(indent=2), encoding="utf-8")
        _record(ir_path)
    if vocal_f0_src is not None and vocal_f0_src.is_file():
        f0_dst = raw_dir / vocal_f0_src.name
        if vocal_f0_src.resolve() != f0_dst.resolve():
            shutil.copy2(vocal_f0_src, f0_dst)
        _record(f0_dst)
    raw_tracks = build_raw_processed_tracks(ordered_irs, beat_grid, ppq=ppq)
    raw_midi_path = raw_dir / "raw.mid"
    build_smf_midi(raw_tracks, beat_grid, ppq=ppq, poly_bend_policy=poly_bend_policy).save(
        str(raw_midi_path)
    )
    _record(raw_midi_path)

    # 05_postprocess
    pp_dir = intermediates_dir / "05_postprocess"
    pp_dir.mkdir(parents=True, exist_ok=True)
    for snap_name in ("preclean", "theory_step2", "theory_step1"):
        snap_tracks = intermediate_tracks.get(snap_name)
        if snap_tracks is None:
            continue
        snap_grid = effective_beat_grid if snap_name == "theory_step1" else beat_grid
        snap_path = pp_dir / f"{snap_name}.mid"
        build_smf_midi(snap_tracks, snap_grid, ppq=ppq, poly_bend_policy=poly_bend_policy).save(
            str(snap_path)
        )
        _record(snap_path)
    if effective_beat_grid.chords != beat_grid.chords:
        ref_struct_path = pp_dir / "refined_structure.json"
        ref_struct_path.write_text(effective_beat_grid.model_dump_json(indent=2), encoding="utf-8")
        _record(ref_struct_path)
    if output_midi.is_file():
        final_dst = pp_dir / "final.mid"
        if output_midi.resolve() != final_dst.resolve():
            shutil.copy2(output_midi, final_dst)
        _record(final_dst)

    manifest_path = intermediates_dir / "manifest.json"
    manifest_payload = {
        "job_id": job_id,
        "output_midi": str(output_midi),
        "intermediates_dir": str(intermediates_dir),
        "files": sorted(written),
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return intermediates_dir

