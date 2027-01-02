"""Stage 4 polyphonic transcriber (Basic Pitch ONNX) for guitar, other, and piano fallback."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from music2midi.schemas.events import CancellationToken
from music2midi.schemas.ir import TrackKind
from music2midi.stages.transcribe._basic_pitch_onnx import BasicPitchOnnxRunner
from music2midi.stages.transcribe.base import BaseTranscriber, TranscriptionOutput
from music2midi.utils.midi import TRACK_MIDI_SPECS


class BasicPitchPolyTranscriber(BaseTranscriber):
    """Polyphonic Basic Pitch ONNX adapter (TensorFlow-free)."""

    model_id: str = "basic_pitch"
    requires_external_chunking: bool = False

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
        runner = self._get_runner(device)
        pitch_range = self.pitch_range or TRACK_MIDI_SPECS[track_name].pitch_range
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
            cancel_token=cancel_token,
            on_progress=on_chunk_progress,
        )
        return TranscriptionOutput(notes=notes, source_model=self.model_id)

    def transcribe_chunk(
        self,
        audio: np.ndarray,
        sr: int,
        track_name: TrackKind,
        device: str = "cpu",
    ) -> TranscriptionOutput:
        return self.transcribe_full(audio, sr, track_name, device=device)
