"""Stage 4 polyphonic transcriber (Basic Pitch ONNX) for guitar, other, and piano fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from music2midi.schemas.ir import TrackKind
from music2midi.stages.transcribe._basic_pitch_onnx import BasicPitchOnnxRunner
from music2midi.stages.transcribe.base import BaseTranscriber, TranscriptionOutput
from music2midi.utils.midi import TRACK_MIDI_SPECS


class BasicPitchPolyTranscriber(BaseTranscriber):
    """Polyphonic Basic Pitch ONNX adapter (TensorFlow-free)."""

    model_id: str = "basic_pitch"

    def __init__(
        self,
        onset_thresh: float = 0.50,
        frame_thresh: float = 0.30,
        min_note_len_ms: float = 40.0,
        pitch_range: tuple[int, int] | None = None,
        include_pitch_bends: bool = True,
        model_dir: Path | None = None,
        runner: BasicPitchOnnxRunner | None = None,
    ) -> None:
        self.onset_thresh = onset_thresh
        self.frame_thresh = frame_thresh
        self.min_note_len_ms = min_note_len_ms
        self.pitch_range = pitch_range
        self.include_pitch_bends = include_pitch_bends
        self._model_dir = model_dir
        self._runner = runner

    def transcribe_chunk(
        self,
        audio: np.ndarray,
        sr: int,
        track_name: TrackKind,
        device: str = "cpu",
    ) -> TranscriptionOutput:
        runner = self._runner or BasicPitchOnnxRunner(device=device, model_dir=self._model_dir)
        pitch_range = self.pitch_range or TRACK_MIDI_SPECS[track_name].pitch_range
        try:
            notes = runner.transcribe_notes(
                audio=audio,
                sr=sr,
                track_name=track_name,
                onset_thresh=self.onset_thresh,
                frame_thresh=self.frame_thresh,
                min_note_len_ms=self.min_note_len_ms,
                pitch_range=pitch_range,
                include_pitch_bends=self.include_pitch_bends,
                source_model=self.model_id,
            )
        finally:
            if self._runner is None:
                runner.close()
        return TranscriptionOutput(notes=notes, source_model=self.model_id)
