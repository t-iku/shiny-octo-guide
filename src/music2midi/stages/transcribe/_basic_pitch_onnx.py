"""TensorFlow-free Basic Pitch ICASSP 2022 ONNX Runtime wrapper."""

from __future__ import annotations

import importlib
import importlib.util
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy import signal

from music2midi.exceptions import ModelLoadError
from music2midi.registry import ModelRegistry, get_default_model_dir
from music2midi.schemas.events import CancellationToken
from music2midi.schemas.ir import NoteEvent, PitchBendPoint, TrackKind
from music2midi.utils.audio import resample_audio
from music2midi.utils.device import (
    get_onnx_providers,
    mark_onnx_cuda_failed,
    preload_onnx_cuda_dlls,
)
from music2midi.utils.midi import TRACK_MIDI_SPECS

logger = logging.getLogger(__name__)

# Constants from Spotify basic_pitch.constants (Apache-2.0)
AUDIO_SAMPLE_RATE = 22050
FFT_HOP = 256
ANNOTATIONS_BASE_FREQUENCY = 27.5  # A0
ANNOTATIONS_N_SEMITONES = 88
CONTOURS_BINS_PER_SEMITONE = 3
N_FREQ_BINS_CONTOURS = ANNOTATIONS_N_SEMITONES * CONTOURS_BINS_PER_SEMITONE
AUDIO_WINDOW_LENGTH = 2
ANNOTATIONS_FPS = AUDIO_SAMPLE_RATE // FFT_HOP
ANNOT_N_FRAMES = ANNOTATIONS_FPS * AUDIO_WINDOW_LENGTH
AUDIO_N_SAMPLES = AUDIO_SAMPLE_RATE * AUDIO_WINDOW_LENGTH - FFT_HOP
DEFAULT_OVERLAPPING_FRAMES = 30
MIDI_OFFSET = 21
MAGIC_ALIGNMENT_OFFSET = 0.0018


def resolve_basic_pitch_onnx_path(model_dir: Path | None = None) -> Path:
    """Locate nmp.onnx without importing TensorFlow or basic_pitch top-level."""
    # 1. Explicit cache directory
    base = get_default_model_dir(model_dir)
    cached = base / "basic_pitch" / "nmp.onnx"
    if cached.is_file():
        return cached

    # 2. Check installed basic_pitch package directory via find_spec (no TF import!)
    spec = importlib.util.find_spec("basic_pitch")
    if spec is not None and spec.origin is not None:
        candidate = Path(spec.origin).parent / "saved_models" / "icassp_2022" / "nmp.onnx"
        if candidate.is_file():
            return candidate

    # 3. Download verified nmp.onnx via ModelRegistry
    registry = ModelRegistry.from_default()
    downloaded = registry.download_weights(
        "basic_pitch",
        license_policy="commercial_safe",
        model_dir=model_dir,
    )
    if downloaded is None or not downloaded.is_file():
        raise ModelLoadError("Could not resolve Basic Pitch ONNX model file 'nmp.onnx'.")
    return downloaded


def _model_frames_to_time(n_frames: int) -> np.ndarray:
    original_times = librosa.frames_to_time(
        np.arange(n_frames),
        sr=AUDIO_SAMPLE_RATE,
        hop_length=FFT_HOP,
    )
    window_numbers = np.floor(np.arange(n_frames) / ANNOT_N_FRAMES)
    window_offset = (FFT_HOP / AUDIO_SAMPLE_RATE) * (
        ANNOT_N_FRAMES - (AUDIO_N_SAMPLES / FFT_HOP)
    ) + MAGIC_ALIGNMENT_OFFSET
    times = original_times - (window_offset * window_numbers)
    return np.maximum(0.0, np.asarray(times, dtype=np.float64))


def _get_inferred_onsets(onsets: np.ndarray, frames: np.ndarray, n_diff: int = 2) -> np.ndarray:
    diffs: list[np.ndarray] = []
    for n in range(1, n_diff + 1):
        padded = np.concatenate([np.zeros((n, frames.shape[1]), dtype=frames.dtype), frames])
        diffs.append(padded[n:, :] - padded[:-n, :])
    frame_diff = np.min(diffs, axis=0)
    frame_diff[frame_diff < 0] = 0.0
    frame_diff[:n_diff, :] = 0.0
    max_diff = float(np.max(frame_diff))
    max_onset = float(np.max(onsets))
    if max_diff > 1e-8 and max_onset > 0.0:
        frame_diff = max_onset * frame_diff / max_diff
    return np.maximum(onsets, frame_diff)


def _decode_polyphonic_notes(
    frames: np.ndarray,
    onsets: np.ndarray,
    contours: np.ndarray,
    onset_thresh: float,
    frame_thresh: float,
    min_note_len_frames: int,
    min_midi: int,
    max_midi: int,
    include_pitch_bends: bool,
    energy_tol: int = 11,
) -> list[tuple[float, float, int, float, list[PitchBendPoint]]]:
    n_frames, n_freqs = frames.shape
    if n_frames == 0:
        return []

    onsets_c = onsets.copy()
    frames_c = frames.copy()

    lo_idx = max(0, min_midi - MIDI_OFFSET)
    hi_idx = min(n_freqs, (max_midi - MIDI_OFFSET) + 1)
    onsets_c[:, :lo_idx] = 0.0
    frames_c[:, :lo_idx] = 0.0
    onsets_c[:, hi_idx:] = 0.0
    frames_c[:, hi_idx:] = 0.0

    onsets_inf = _get_inferred_onsets(onsets_c, frames_c)
    peak_mat = np.zeros_like(onsets_inf)
    peaks = signal.argrelmax(onsets_inf, axis=0)
    peak_mat[peaks] = onsets_inf[peaks]

    onset_idx = np.where(peak_mat >= onset_thresh)
    onset_time_idx = onset_idx[0][::-1]
    onset_freq_idx = onset_idx[1][::-1]

    remaining = frames_c.copy()
    raw_notes: list[tuple[int, int, int, float]] = []

    for start_i, freq_i in zip(onset_time_idx, onset_freq_idx, strict=False):
        if start_i >= n_frames - 1:
            continue
        i = int(start_i) + 1
        k = 0
        while i < n_frames - 1 and k < energy_tol:
            if remaining[i, freq_i] < frame_thresh:
                k += 1
            else:
                k = 0
            i += 1
        end_i = i - k
        if end_i - int(start_i) <= min_note_len_frames:
            continue
        remaining[start_i:end_i, freq_i] = 0.0
        if freq_i + 1 < n_freqs:
            remaining[start_i:end_i, freq_i + 1] = 0.0
        if freq_i - 1 >= 0:
            remaining[start_i:end_i, freq_i - 1] = 0.0
        amp = float(np.mean(frames_c[start_i:end_i, freq_i]))
        raw_notes.append((int(start_i), int(end_i), int(freq_i) + MIDI_OFFSET, amp))

    # Melodia trick for missed sustained notes
    while float(np.max(remaining)) > frame_thresh:
        i_mid_raw, freq_i_raw = np.unravel_index(int(np.argmax(remaining)), remaining.shape)
        i_mid = int(i_mid_raw)
        freq_i = int(freq_i_raw)
        if i_mid >= n_frames - 1:
            break
        remaining[i_mid, freq_i] = 0.0

        i = int(i_mid) + 1
        k = 0
        while i < n_frames - 1 and k < energy_tol:
            if remaining[i, freq_i] < frame_thresh:
                k += 1
            else:
                k = 0
            remaining[i, freq_i] = 0.0
            if freq_i + 1 < n_freqs:
                remaining[i, freq_i + 1] = 0.0
            if freq_i - 1 >= 0:
                remaining[i, freq_i - 1] = 0.0
            i += 1
        end_i = i - k

        i = int(i_mid) - 1
        k = 0
        while i > 0 and k < energy_tol:
            if remaining[i, freq_i] < frame_thresh:
                k += 1
            else:
                k = 0
            remaining[i, freq_i] = 0.0
            if freq_i + 1 < n_freqs:
                remaining[i, freq_i + 1] = 0.0
            if freq_i - 1 >= 0:
                remaining[i, freq_i - 1] = 0.0
            i -= 1
        start_i = i + k
        if end_i - start_i <= min_note_len_frames:
            continue
        amp = float(np.mean(frames_c[start_i:end_i, freq_i]))
        raw_notes.append((int(start_i), int(end_i), int(freq_i) + MIDI_OFFSET, amp))

    times_s = _model_frames_to_time(contours.shape[0])
    n_tol = 25
    win_len = 2 * n_tol + 1
    gauss = signal.windows.gaussian(win_len, std=5.0)
    results: list[tuple[float, float, int, float, list[PitchBendPoint]]] = []

    for start_i, end_i, midi_p, amp in raw_notes:
        if start_i >= times_s.size or end_i <= start_i:
            continue
        t_on = float(times_s[min(start_i, times_s.size - 1)])
        t_off = float(times_s[min(end_i, times_s.size - 1)])
        if t_off <= t_on:
            continue
        bends: list[PitchBendPoint] = []
        if include_pitch_bends:
            pitch_hz = float(librosa.midi_to_hz(midi_p))
            freq_idx = int(
                round(
                    12.0
                    * CONTOURS_BINS_PER_SEMITONE
                    * np.log2(pitch_hz / ANNOTATIONS_BASE_FREQUENCY)
                )
            )
            f_lo = max(0, freq_idx - n_tol)
            f_hi = min(N_FREQ_BINS_CONTOURS, freq_idx + n_tol + 1)
            g_lo = max(0, n_tol - freq_idx)
            g_hi = win_len - max(0, freq_idx - (N_FREQ_BINS_CONTOURS - n_tol - 1))
            sub = contours[start_i:end_i, f_lo:f_hi] * gauss[g_lo:g_hi]
            if sub.size > 0 and sub.shape[1] > 0:
                pb_shift = n_tol - g_lo
                bins_rel = np.argmax(sub, axis=1) - pb_shift
                pb_times = np.linspace(0.0, t_off - t_on, num=len(bins_rel))
                # Downsample bends gently to keep IR compact (every ~20ms or significant move)
                last_cents: float | None = None
                for rt, bval in zip(pb_times, bins_rel, strict=False):
                    cents = float(
                        np.clip((float(bval) / CONTOURS_BINS_PER_SEMITONE) * 100.0, -2400.0, 2400.0)
                    )
                    if last_cents is None or abs(cents - last_cents) >= 4.0:
                        bends.append(PitchBendPoint(rel_time_sec=float(rt), cents=cents))
                        last_cents = cents
        results.append((t_on, t_off, midi_p, float(np.clip(amp, 0.0, 1.0)), bends))

    results.sort(key=lambda x: (x[0], x[2]))
    return results


def _unwrap_output(
    output: np.ndarray,
    audio_original_length: int,
    n_overlapping_frames: int,
    hop_size: int,
) -> np.ndarray:
    n_olap = int(0.5 * n_overlapping_frames)
    if n_olap > 0:
        output = output[:, n_olap:-n_olap, :]
    unwrapped = output.reshape(output.shape[0] * output.shape[1], output.shape[2])
    n_expected_windows = audio_original_length / hop_size
    n_frames_per_window = (AUDIO_WINDOW_LENGTH * ANNOTATIONS_FPS) - n_overlapping_frames
    limit = max(1, int(n_expected_windows * n_frames_per_window))
    return unwrapped[:limit, :]


class BasicPitchOnnxRunner:
    """Executes Basic Pitch nmp.onnx directly using onnxruntime without TensorFlow."""

    def __init__(
        self,
        model_path: Path | None = None,
        device: str = "cpu",
        model_dir: Path | None = None,
    ) -> None:
        self._model_path = model_path
        self._device = device
        self._model_dir = model_dir
        self._session: Any = None

    def _get_session(self) -> Any:
        if self._session is not None:
            return self._session
        ort = importlib.import_module("onnxruntime")
        path = self._model_path or resolve_basic_pitch_onnx_path(self._model_dir)
        if self._device.startswith("cuda"):
            preload_onnx_cuda_dlls(ort)
        providers = get_onnx_providers(self._device)
        wants_cuda = "CUDAExecutionProvider" in providers
        try:
            session = ort.InferenceSession(str(path), providers=providers)
        except Exception as exc:
            if not wants_cuda:
                raise
            mark_onnx_cuda_failed(str(exc))
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        else:
            if wants_cuda:
                get_providers_fn = getattr(session, "get_providers", None)
                active = list(get_providers_fn()) if callable(get_providers_fn) else []
                if active and "CUDAExecutionProvider" not in active:
                    mark_onnx_cuda_failed(f"fell back to {', '.join(active)}")
        self._session = session
        return self._session

    def close(self) -> None:
        self._session = None

    def predict_activations(
        self,
        mono_22k: np.ndarray,
        cancel_token: CancellationToken | None = None,
        on_progress: Callable[[float], None] | None = None,
    ) -> dict[str, np.ndarray]:
        """Run windowed ONNX inference returning {'note', 'onset', 'contour'} matrices."""
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        session = self._get_session()
        original_len = mono_22k.shape[0]
        if original_len == 0:
            return {
                "note": np.zeros((0, ANNOTATIONS_N_SEMITONES), dtype=np.float32),
                "onset": np.zeros((0, ANNOTATIONS_N_SEMITONES), dtype=np.float32),
                "contour": np.zeros((0, N_FREQ_BINS_CONTOURS), dtype=np.float32),
            }

        n_olap = DEFAULT_OVERLAPPING_FRAMES
        overlap_len = n_olap * FFT_HOP
        hop_size = AUDIO_N_SAMPLES - overlap_len
        padded = np.concatenate(
            [np.zeros((overlap_len // 2,), dtype=np.float32), mono_22k.astype(np.float32)]
        )

        input_name = session.get_inputs()[0].name
        out_names = [o.name for o in session.get_outputs()]
        # Standard nmp.onnx output ordering: 0=contour, 1=note, 2=onset
        if "StatefulPartitionedCall:1" in out_names:
            fetch_names = [
                "StatefulPartitionedCall:1",
                "StatefulPartitionedCall:2",
                "StatefulPartitionedCall:0",
            ]
        else:
            fetch_names = out_names[:3]

        note_chunks: list[np.ndarray] = []
        onset_chunks: list[np.ndarray] = []
        contour_chunks: list[np.ndarray] = []
        starts = range(0, padded.shape[0], hop_size)
        total_windows = max(1, len(starts))

        for wi, i in enumerate(starts):
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            win = padded[i : i + AUDIO_N_SAMPLES]
            if win.shape[0] < AUDIO_N_SAMPLES:
                win = np.pad(win, (0, AUDIO_N_SAMPLES - win.shape[0]))
            x = win[np.newaxis, :, np.newaxis].astype(np.float32)
            note_o, onset_o, contour_o = session.run(fetch_names, {input_name: x})
            note_chunks.append(np.asarray(note_o, dtype=np.float32))
            onset_chunks.append(np.asarray(onset_o, dtype=np.float32))
            contour_chunks.append(np.asarray(contour_o, dtype=np.float32))
            if on_progress is not None:
                on_progress(float(wi + 1) / float(total_windows))

        return {
            "note": _unwrap_output(
                np.concatenate(note_chunks, axis=0), original_len, n_olap, hop_size
            ),
            "onset": _unwrap_output(
                np.concatenate(onset_chunks, axis=0), original_len, n_olap, hop_size
            ),
            "contour": _unwrap_output(
                np.concatenate(contour_chunks, axis=0), original_len, n_olap, hop_size
            ),
        }

    def transcribe_notes(
        self,
        audio: np.ndarray,
        sr: int,
        track_name: TrackKind,
        onset_thresh: float = 0.5,
        frame_thresh: float = 0.3,
        min_note_len_ms: float = 58.0,
        pitch_range: tuple[int, int] | None = None,
        include_pitch_bends: bool = True,
        source_model: str = "basic_pitch",
        cancel_token: CancellationToken | None = None,
        on_progress: Callable[[float], None] | None = None,
    ) -> list[NoteEvent]:
        """Convert audio array directly into NoteEvent objects."""
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio
        if mono.size == 0:
            return []
        mono_22k = resample_audio(mono, sr, AUDIO_SAMPLE_RATE) if sr != AUDIO_SAMPLE_RATE else mono
        if cancel_token is not None or on_progress is not None:
            acts = self.predict_activations(
                mono_22k, cancel_token=cancel_token, on_progress=on_progress
            )
        else:
            acts = self.predict_activations(mono_22k)
        spec = TRACK_MIDI_SPECS[track_name]
        lo_p, hi_p = pitch_range if pitch_range is not None else spec.pitch_range
        min_frames = max(1, int(round((min_note_len_ms / 1000.0) * ANNOTATIONS_FPS)))
        decoded = _decode_polyphonic_notes(
            frames=acts["note"],
            onsets=acts["onset"],
            contours=acts["contour"],
            onset_thresh=onset_thresh,
            frame_thresh=frame_thresh,
            min_note_len_frames=min_frames,
            min_midi=lo_p,
            max_midi=hi_p,
            include_pitch_bends=include_pitch_bends,
        )
        notes: list[NoteEvent] = []
        for t_on, t_off, pitch, amp, bends in decoded:
            vel = max(1, min(127, int(round(amp * 127.0))))
            notes.append(
                NoteEvent(
                    pitch=pitch,
                    onset_sec=t_on,
                    offset_sec=t_off,
                    velocity=vel,
                    confidence=amp,
                    instrument=track_name,
                    gm_program=spec.gm_program,
                    is_drum=spec.is_drum,
                    pitch_bends=bends,
                    source_model=source_model,
                )
            )
        return notes
