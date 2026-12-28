"""Unit tests for Stage 6 SMF Format 1 export, Pitch Bend safety, and FluidSynth audit."""

from __future__ import annotations

import shutil
from pathlib import Path

import mido
import numpy as np
import pretty_midi
import soundfile as sf

from music2midi.config import OutputConfig
from music2midi.schemas.ir import (
    BeatGrid,
    ControlEvent,
    NoteEvent,
    PitchBendPoint,
    TempoSegment,
    TimeSignatureEvent,
    TrackIR,
)
from music2midi.stages.export import (
    build_pianoroll_payload,
    build_smf_midi,
    export_midi_files,
    render_audit_audio,
    render_pianoroll_png,
)
from music2midi.stages.postprocess import ProcessedControl, ProcessedNote, ProcessedTrack


def _grid() -> BeatGrid:
    return BeatGrid(
        duration_sec=3.0,
        tuning_offset_cents=0.0,
        tuning_shifted=False,
        beats_sec=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        downbeats_sec=[0.0, 2.0],
        tempo_map=[TempoSegment(time_sec=0.0, tick=0, bpm=120.0)],
        time_signatures=[TimeSignatureEvent(time_sec=0.0, tick=0, numerator=4, denominator=4)],
        estimated_key="C major",
    )


def test_poly_bend_suppression_reset_and_same_tick_sort(tmp_path: Path) -> None:
    # Monophonic bent note (0..480) followed by same-pitch note (480..960),
    # then a chord (960..1440) that MUST suppress pitch bend!
    n_mono = NoteEvent(
        pitch=64,
        onset_sec=0.0,
        offset_sec=0.5,
        velocity=90,
        confidence=0.9,
        instrument="guitar",
        gm_program=25,
        pitch_bends=[PitchBendPoint(rel_time_sec=0.1, cents=100.0)],
        source_model="basic_pitch",
    )
    n_next = n_mono.model_copy(update={"onset_sec": 0.5, "offset_sec": 1.0, "pitch_bends": []})
    n_ch1 = n_mono.model_copy(
        update={
            "pitch": 60,
            "onset_sec": 1.0,
            "offset_sec": 1.5,
            "pitch_bends": [PitchBendPoint(rel_time_sec=0.2, cents=150.0)],
        }
    )
    n_ch2 = n_mono.model_copy(
        update={"pitch": 67, "onset_sec": 1.0, "offset_sec": 1.5, "pitch_bends": []}
    )

    guitar = ProcessedTrack(
        track_ir=TrackIR(
            track_name="guitar",
            gm_program=25,
            midi_channel=2,
            stem_rms_db=-20.0,
            voiced_ratio=0.8,
            source_model="basic_pitch",
        ),
        notes=[
            ProcessedNote(n_mono, 0, 480),
            ProcessedNote(n_next, 480, 960),
            ProcessedNote(n_ch1, 960, 1440),
            ProcessedNote(n_ch2, 960, 1440),
        ],
        controls=[ProcessedControl(ControlEvent(time_sec=0.0, cc_number=64, value=127), 0)],
    )
    drums = ProcessedTrack(
        track_ir=TrackIR(
            track_name="drums",
            gm_program=0,
            midi_channel=9,
            is_drum=True,
            stem_rms_db=-18.0,
            voiced_ratio=0.5,
            source_model="spectral_drum",
        ),
        notes=[
            ProcessedNote(
                NoteEvent(
                    pitch=36,
                    onset_sec=0.0,
                    offset_sec=0.05,
                    velocity=110,
                    confidence=0.9,
                    instrument="drums",
                    gm_program=0,
                    is_drum=True,
                    pitch_bends=[PitchBendPoint(rel_time_sec=0.01, cents=100.0)],
                    source_model="spectral_drum",
                ),
                0,
                48,
            )
        ],
    )

    grid = _grid()
    mid = build_smf_midi([guitar, drums], grid, ppq=480, poly_bend_policy="monophonic_only")
    assert mid.type == 1

    # Verify guitar track: bend in [0,480), Reset(0) at 480 BEFORE note_on at 480,
    # and NO nonzero bend during chord interval [960,1440).
    g_track = mid.tracks[1]
    abs_tick = 0
    events_at_480: list[str] = []
    nonzero_bends_in_chord: list[int] = []
    saw_reset_at_480 = False
    for msg in g_track:
        assert msg.time >= 0
        abs_tick += msg.time
        if abs_tick == 480:
            events_at_480.append(msg.type)
            if msg.type == "pitchwheel" and msg.pitch == 0:
                saw_reset_at_480 = True
        if 960 <= abs_tick < 1440 and msg.type == "pitchwheel" and msg.pitch != 0:
            nonzero_bends_in_chord.append(msg.pitch)

    assert saw_reset_at_480 is True
    assert nonzero_bends_in_chord == []
    assert (
        events_at_480.index("note_off")
        < events_at_480.index("pitchwheel")
        < events_at_480.index("note_on")
    )

    # Verify drums channel is 9 and contains zero pitchwheel events.
    d_track = mid.tracks[2]
    assert all(msg.type != "pitchwheel" for msg in d_track)
    assert any(msg.type == "note_on" and msg.channel == 9 for msg in d_track)

    # Export + split tracks + reload in mido and pretty_midi
    midi_out = tmp_path / "song.mid"
    out_path, splits = export_midi_files(
        [guitar, drums],
        grid,
        midi_out,
        OutputConfig(ppq=480, split_tracks=True),
    )
    assert set(splits.keys()) == {"guitar", "drums"}
    reloaded_mido = mido.MidiFile(str(out_path))
    assert reloaded_mido.type == 1
    pm = pretty_midi.PrettyMIDI(str(out_path))
    assert len(pm.instruments) == 2

    # PianoRoll JSON & PNG
    pr = build_pianoroll_payload("job1", [guitar, drums], grid, 480, {})
    assert len(pr.tracks) == 2
    png_path = render_pianoroll_png(pr, tmp_path / "roll.png")
    assert png_path is not None and png_path.is_file()

    # Real FluidSynth audit + A/B mix WAV check
    if shutil.which("fluidsynth") is not None:
        src_wav = tmp_path / "orig.wav"
        t = np.arange(44100 * 2, dtype=np.float32) / 44100.0
        sf.write(str(src_wav), 0.3 * np.sin(2.0 * np.pi * 440.0 * t), 44100)
        audit_wav, ab_wav, warns = render_audit_audio(
            out_path,
            src_wav,
            tmp_path / "song",
            OutputConfig(render_audit_wav=True, audit_mix_mode="stereo_split"),
        )
        assert audit_wav is not None and audit_wav.is_file() and audit_wav.stat().st_size > 1000
        assert ab_wav is not None and ab_wav.is_file() and ab_wav.stat().st_size > 1000
        assert warns == []
