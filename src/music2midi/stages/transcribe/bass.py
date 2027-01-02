"""Stage 4 Bass transcriber: 30-600 Hz bandpass + Basic Pitch + CQT octave fix + mono."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import librosa
import numpy as np

from music2midi.schemas.events import CancellationToken
from music2midi.schemas.ir import NoteEvent, TrackKind
from music2midi.stages.transcribe._basic_pitch_onnx import BasicPitchOnnxRunner
from music2midi.stages.transcribe.base import BaseTranscriber, TranscriptionOutput
from music2midi.utils.audio import bandpass_filter

BASS_MIN_MIDI = 28  # E1 (41.2 Hz)
BASS_MAX_MIDI = 67  # G4


def correct_bass_octaves(
    notes: list[NoteEvent],
    mono_audio: np.ndarray,
    sr: int,
    energy_ratio_threshold: float = 0.35,
) -> list[NoteEvent]:
    """Shift octave-up harmonic detections down by 12 semitones when CQT E(f0/2)/E(f0) >= thresh."""
    if not notes or mono_audio.size < 2048:
        return list(notes)

    hop = 512
    fmin = float(librosa.note_to_hz("E1"))
    # Cover E1 (28) to G4 (67) -> 40 semitones
    n_bins = 48
    try:
        cqt = np.abs(
            librosa.cqt(
                mono_audio.astype(np.float32),
                sr=sr,
                hop_length=hop,
                fmin=fmin,
                n_bins=n_bins,
                bins_per_octave=12,
            )
        )
    except Exception:
        return list(notes)

    times = librosa.frames_to_time(np.arange(cqt.shape[1]), sr=sr, hop_length=hop)
    corrected: list[NoteEvent] = []
    for note in notes:
        if note.pitch - 12 < BASS_MIN_MIDI:
            corrected.append(note)
            continue
        bin_hi = note.pitch - BASS_MIN_MIDI
        bin_lo = bin_hi - 12
        if not (0 <= bin_lo and bin_hi < cqt.shape[0]):
            corrected.append(note)
            continue
        mask = (times >= note.onset_sec) & (times <= note.offset_sec)
        if not np.any(mask):
            idx = int(np.argmin(np.abs(times - note.onset_sec)))
            e_hi = float(cqt[bin_hi, idx])
            e_lo = float(cqt[bin_lo, idx])
        else:
            e_hi = float(np.mean(cqt[bin_hi, mask]))
            e_lo = float(np.mean(cqt[bin_lo, mask]))
        if e_hi > 1e-6 and (e_lo / e_hi) >= energy_ratio_threshold:
            corrected.append(note.model_copy(update={"pitch": note.pitch - 12}))
        else:
            corrected.append(note)
    return corrected


def monophonize_notes(notes: list[NoteEvent], min_duration_sec: float = 0.015) -> list[NoteEvent]:
    """Resolve overlapping notes in a monophonic track by trimming previous note offset."""
    if len(notes) <= 1:
        return list(notes)
    ordered = sorted(notes, key=lambda n: (n.onset_sec, -n.confidence, -n.velocity))
    out: list[NoteEvent] = []
    for note in ordered:
        if not out:
            out.append(note)
            continue
        prev = out[-1]
        if note.onset_sec < prev.offset_sec:
            if abs(note.onset_sec - prev.onset_sec) < 0.02:
                # Keep higher confidence note on simultaneous conflict.
                if note.confidence > prev.confidence or (
                    note.confidence == prev.confidence and note.velocity > prev.velocity
                ):
                    out[-1] = note
                continue
            new_end = note.onset_sec
            if new_end - prev.onset_sec >= min_duration_sec:
                out[-1] = prev.model_copy(update={"offset_sec": new_end})
            else:
                # Drop too-short interrupted fragment in favor of stronger onset.
                if note.confidence >= prev.confidence:
                    out[-1] = note
                continue
        out.append(note)
    return out


class BassTranscriber(BaseTranscriber):
    """Band-limited bass transcriber with CQT octave correction and monophonization."""

    model_id: str = "basic_pitch_bass"
    requires_external_chunking: bool = False

    def __init__(
        self,
        energy_ratio_threshold: float = 0.35,
        model_dir: Path | None = None,
        runner: BasicPitchOnnxRunner | None = None,
    ) -> None:
        self.energy_ratio_threshold = energy_ratio_threshold
        self._model_dir = model_dir
        self._runner = runner
        self._owned_runner: BasicPitchOnnxRunner | None = None
        self._owned_runner_device: str | None = None

    def _get_runner(self, device: str) -> BasicPitchOnnxRunner:
        if self._runner is not None:
            return self._runner
        if self._owned_runner is not None and self._owned_runner_device == device:
            return self._owned_runner
        if self._owned_runner is not None:
            self._owned_runner.close()
        self._owned_runner = BasicPitchOnnxRunner(device=device, model_dir=self._model_dir)
        self._owned_runner_device = device
        return self._owned_runner

    def close(self) -> None:
        if self._owned_runner is not None:
            self._owned_runner.close()
            self._owned_runner = None
            self._owned_runner_device = None

    def transcribe_full(
        self,
        audio: np.ndarray,
        sr: int,
        track_name: TrackKind,
        device: str = "cpu",
        cancel_token: CancellationToken | None = None,
        on_chunk_progress: Callable[[float], None] | None = None,
    ) -> TranscriptionOutput:
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio
        filtered = bandpass_filter(mono, sr, low_hz=30.0, high_hz=600.0, order=4)
        runner = self._get_runner(device)
        raw_notes = runner.transcribe_notes(
            audio=filtered,
            sr=sr,
            track_name="bass",
            onset_thresh=0.45,
            frame_thresh=0.30,
            min_note_len_ms=50.0,
            pitch_range=(BASS_MIN_MIDI, BASS_MAX_MIDI),
            include_pitch_bends=True,
            source_model=self.model_id,
            cancel_token=cancel_token,
            on_progress=on_chunk_progress,
        )
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        octave_fixed = correct_bass_octaves(
            raw_notes,
            filtered,
            sr,
            energy_ratio_threshold=self.energy_ratio_threshold,
        )
        mono_notes = monophonize_notes(octave_fixed)
        return TranscriptionOutput(notes=mono_notes, source_model=self.model_id)

    def transcribe_chunk(
        self,
        audio: np.ndarray,
        sr: int,
        track_name: TrackKind,
        device: str = "cpu",
    ) -> TranscriptionOutput:
        return self.transcribe_full(audio, sr, track_name, device=device)
