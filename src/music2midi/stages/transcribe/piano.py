"""Stage 4 Piano transcriber backed by Transkun v2 (MIT)."""

from __future__ import annotations

import importlib
import importlib.resources as pkg_resources
import logging
from typing import Any

import numpy as np

from music2midi.schemas.ir import ControlEvent, NoteEvent, TrackKind
from music2midi.stages.transcribe.base import BaseTranscriber, TranscriptionOutput
from music2midi.utils.audio import resample_audio
from music2midi.utils.midi import TRACK_MIDI_SPECS

logger = logging.getLogger(__name__)


def convert_transkun_events(
    raw_events: list[Any],
    source_model: str = "transkun_v2",
) -> tuple[list[NoteEvent], list[ControlEvent]]:
    """Convert Transkun output objects (pitch > 0 notes, pitch < 0 CC events) to IR."""
    spec = TRACK_MIDI_SPECS["piano"]
    notes: list[NoteEvent] = []
    controls: list[ControlEvent] = []

    for ev in raw_events:
        pitch = int(ev.pitch)
        start = max(0.0, float(ev.start))
        end = float(ev.end)
        velocity = max(1, min(127, int(ev.velocity)))
        if pitch > 0:
            if end <= start or not (21 <= pitch <= 108):
                continue
            notes.append(
                NoteEvent(
                    pitch=pitch,
                    onset_sec=start,
                    offset_sec=end,
                    velocity=velocity,
                    confidence=0.92,
                    instrument="piano",
                    gm_program=spec.gm_program,
                    is_drum=False,
                    source_model=source_model,
                )
            )
        elif pitch < 0:
            cc_num = -pitch
            if 0 <= cc_num <= 127:
                controls.append(ControlEvent(time_sec=start, cc_number=cc_num, value=velocity))
                if end > start:
                    controls.append(ControlEvent(time_sec=end, cc_number=cc_num, value=0))

    notes.sort(key=lambda n: (n.onset_sec, n.pitch))
    controls.sort(key=lambda c: (c.time_sec, c.cc_number))
    return notes, controls


class TranskunPianoTranscriber(BaseTranscriber):
    """Transkun v2 piano adapter extracting notes, velocities, and CC64 sustain pedal."""

    model_id: str = "transkun_v2"
    requires_external_chunking: bool = False

    def __init__(self) -> None:
        self._model: Any = None
        self._model_device: str | None = None

    def _get_model(self, device: str) -> Any:
        if self._model is not None and self._model_device == device:
            return self._model
        self.close()

        torch = importlib.import_module("torch")
        moduleconf = importlib.import_module("moduleconf")

        with (
            pkg_resources.as_file(
                pkg_resources.files("transkun").joinpath("pretrained/2.0.pt")
            ) as weight_path,
            pkg_resources.as_file(
                pkg_resources.files("transkun").joinpath("pretrained/2.0.conf")
            ) as conf_path,
        ):
            conf_mgr = moduleconf.parseFromFile(str(conf_path))
            transkun_cls = conf_mgr["Model"].module.TransKun
            conf = conf_mgr["Model"].config
            checkpoint = torch.load(str(weight_path), map_location=device)
            model = transkun_cls(conf=conf).to(device)
            state = checkpoint.get("best_state_dict", checkpoint.get("state_dict"))
            model.load_state_dict(state, strict=False)
            model.eval()

        self._model = model
        self._model_device = device
        return self._model

    def close(self) -> None:
        self._model = None
        self._model_device = None

    def transcribe_chunk(
        self,
        audio: np.ndarray,
        sr: int,
        track_name: TrackKind,
        device: str = "cpu",
    ) -> TranscriptionOutput:
        torch = importlib.import_module("torch")
        model = self._get_model(device)

        model_sr = int(getattr(model, "fs", 44100))
        stereo = np.stack([audio, audio], axis=1) if audio.ndim == 1 else audio
        if stereo.shape[1] == 1:
            stereo = np.repeat(stereo, 2, axis=1)
        audio_in = resample_audio(stereo, sr, model_sr) if sr != model_sr else stereo
        x = torch.from_numpy(np.asarray(audio_in, dtype=np.float32)).to(device)

        with torch.inference_mode():
            raw_events = model.transcribe(x, discardSecondHalf=False)

        notes, controls = convert_transkun_events(list(raw_events), source_model=self.model_id)
        del x
        return TranscriptionOutput(notes=notes, controls=controls, source_model=self.model_id)
