"""Stage 4 Vocal transcriber: Basic Pitch (C2-C6) + monophonic legato + librosa.pyin F0 bends."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import librosa
import numpy as np

from music2midi.schemas.events import CancellationToken
from music2midi.schemas.ir import NoteEvent, PitchBendPoint, TrackKind
from music2midi.stages.transcribe._basic_pitch_onnx import BasicPitchOnnxRunner
from music2midi.stages.transcribe.base import BaseTranscriber, TranscriptionOutput
from music2midi.stages.transcribe.bass import monophonize_notes
from music2midi.utils.midi import TRACK_MIDI_SPECS

logger = logging.getLogger(__name__)

VOCAL_MIN_MIDI = 36  # C2
VOCAL_MAX_MIDI = 84  # C6


def extract_pyin_f0(
    mono: np.ndarray,
    sr: int,
    hop_ms: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract continuous F0 (Hz) and voiced probability via librosa.pyin (10 ms hop)."""
    if mono.size < 2048:
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty, empty

    target_sr = 22050
    y = (
        librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=target_sr)
        if sr != target_sr
        else mono
    )
    hop_length = max(64, int(round(target_sr * (hop_ms / 1000.0))))
    try:
        f0, voiced_flag, voiced_prob = librosa.pyin(
            y.astype(np.float32),
            fmin=float(librosa.midi_to_hz(VOCAL_MIN_MIDI)),
            fmax=float(librosa.midi_to_hz(VOCAL_MAX_MIDI)),
            sr=target_sr,
            hop_length=hop_length,
            fill_na=np.nan,
        )
        times = librosa.frames_to_time(np.arange(len(f0)), sr=target_sr, hop_length=hop_length)
        vp = np.nan_to_num(np.asarray(voiced_prob, dtype=np.float32), nan=0.0)
        vp = np.where(np.asarray(voiced_flag, dtype=bool), vp, 0.0)
        return (
            np.asarray(times, dtype=np.float32),
            np.asarray(f0, dtype=np.float32),
            vp.astype(np.float32),
        )
    except Exception as exc:
        logger.warning("librosa.pyin F0 extraction failed: %s", exc)
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty, empty


def attach_f0_pitch_bends(
    notes: list[NoteEvent],
    times_sec: np.ndarray,
    f0_hz: np.ndarray,
    voiced_prob: np.ndarray,
    max_abs_cents: float = 1200.0,
) -> list[NoteEvent]:
    """Attach relative PitchBendPoint curves from continuous F0 onto vocal notes."""
    if not notes or times_sec.size == 0:
        return list(notes)

    out: list[NoteEvent] = []
    for note in notes:
        mask = (times_sec >= note.onset_sec) & (times_sec <= note.offset_sec)
        t_seg = times_sec[mask]
        f_seg = f0_hz[mask]
        v_seg = voiced_prob[mask]
        ref_hz = float(librosa.midi_to_hz(note.pitch))

        bends: list[PitchBendPoint] = []
        last_cents: float | None = None
        for t_val, f_val, vp_val in zip(t_seg, f_seg, v_seg, strict=False):
            if not np.isfinite(f_val) or f_val <= 0.0 or vp_val < 0.25:
                continue
            cents = float(1200.0 * np.log2(float(f_val) / ref_hz))
            cents = float(np.clip(cents, -max_abs_cents, max_abs_cents))
            rel_t = max(0.0, min(note.offset_sec - note.onset_sec, float(t_val) - note.onset_sec))
            if last_cents is None or abs(cents - last_cents) >= 4.0:
                bends.append(PitchBendPoint(rel_time_sec=rel_t, cents=cents))
                last_cents = cents
        out.append(note.model_copy(update={"pitch_bends": bends}))
    return out


def segment_notes_from_pyin(
    times_sec: np.ndarray,
    f0_hz: np.ndarray,
    voiced_prob: np.ndarray,
    source_model: str = "basic_pitch_vocal",
    min_note_sec: float = 0.06,
    semitone_tol: float = 0.6,
) -> list[NoteEvent]:
    """Segment monophonic vocal notes directly from voiced F0 contour as fallback."""
    if times_sec.size == 0:
        return []
    spec = TRACK_MIDI_SPECS["vocals"]
    hop_sec = float(np.median(np.diff(times_sec))) if times_sec.size > 1 else 0.01
    notes: list[NoteEvent] = []

    seg_start: float | None = None
    seg_midis: list[float] = []
    seg_probs: list[float] = []
    last_t = 0.0

    def _flush(end_t: float) -> None:
        nonlocal seg_start, seg_midis, seg_probs
        if seg_start is None or not seg_midis:
            seg_start = None
            seg_midis = []
            seg_probs = []
            return
        dur = end_t - seg_start
        if dur >= min_note_sec:
            midi_p = int(round(float(np.median(seg_midis))))
            if VOCAL_MIN_MIDI <= midi_p <= VOCAL_MAX_MIDI:
                conf = float(np.clip(np.mean(seg_probs), 0.1, 1.0))
                vel = max(30, min(120, int(round(conf * 105.0))))
                notes.append(
                    NoteEvent(
                        pitch=midi_p,
                        onset_sec=seg_start,
                        offset_sec=end_t,
                        velocity=vel,
                        confidence=conf,
                        instrument="vocals",
                        gm_program=spec.gm_program,
                        is_drum=False,
                        source_model=source_model,
                    )
                )
        seg_start = None
        seg_midis = []
        seg_probs = []

    for t_val, f_val, vp_val in zip(times_sec, f0_hz, voiced_prob, strict=False):
        t = float(t_val)
        if not np.isfinite(f_val) or f_val <= 0.0 or vp_val < 0.35:
            _flush(last_t + hop_sec)
            continue
        midi_f = float(librosa.hz_to_midi(float(f_val)))
        if seg_start is None:
            seg_start = t
            seg_midis = [midi_f]
            seg_probs = [float(vp_val)]
        else:
            ref = float(np.median(seg_midis))
            if abs(midi_f - ref) <= semitone_tol:
                seg_midis.append(midi_f)
                seg_probs.append(float(vp_val))
            else:
                _flush(t)
                seg_start = t
                seg_midis = [midi_f]
                seg_probs = [float(vp_val)]
        last_t = t

    _flush(last_t + hop_sec)
    return notes


class VocalTranscriber(BaseTranscriber):
    """Commercial-safe vocal transcriber combining Basic Pitch ONNX with pyin F0 pitch bends."""

    model_id: str = "basic_pitch_vocal"
    requires_external_chunking: bool = False

    def __init__(
        self,
        include_pitch_bends: bool = True,
        model_dir: Path | None = None,
        runner: BasicPitchOnnxRunner | None = None,
    ) -> None:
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
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio
        warnings: list[str] = []
        notes: list[NoteEvent] = []

        def _bp_progress(p: float) -> None:
            if on_chunk_progress is not None:
                on_chunk_progress(0.6 * p)

        runner = self._get_runner(device)
        try:
            notes = runner.transcribe_notes(
                audio=mono,
                sr=sr,
                track_name="vocals",
                onset_thresh=0.42,
                frame_thresh=0.28,
                min_note_len_ms=60.0,
                pitch_range=(VOCAL_MIN_MIDI, VOCAL_MAX_MIDI),
                include_pitch_bends=False,
                source_model=self.model_id,
                cancel_token=cancel_token,
                on_progress=_bp_progress if on_chunk_progress is not None else None,
            )
        except Exception as exc:
            if cancel_token is not None and cancel_token.is_cancelled:
                cancel_token.raise_if_cancelled()
            warnings.append(f"Basic Pitch vocal pass failed ({exc}); using pyin note segmentation.")

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        times_sec, f0_hz, voiced_prob = extract_pyin_f0(mono, sr, hop_ms=10.0)
        if not notes and times_sec.size > 0:
            notes = segment_notes_from_pyin(
                times_sec,
                f0_hz,
                voiced_prob,
                source_model=self.model_id,
            )
        notes = monophonize_notes(notes, min_duration_sec=0.04)

        if self.include_pitch_bends and times_sec.size > 0:
            notes = attach_f0_pitch_bends(notes, times_sec, f0_hz, voiced_prob)

        vocal_f0 = (times_sec, f0_hz, voiced_prob) if times_sec.size > 0 else None
        return TranscriptionOutput(
            notes=notes,
            source_model=self.model_id,
            vocal_f0=vocal_f0,
            warnings=warnings,
        )

    def transcribe_chunk(
        self,
        audio: np.ndarray,
        sr: int,
        track_name: TrackKind,
        device: str = "cpu",
    ) -> TranscriptionOutput:
        return self.transcribe_full(audio, sr, track_name, device=device)
