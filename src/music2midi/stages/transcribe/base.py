"""Base transcriber interface, sliding-window chunk stitching, and fallback runner."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from music2midi.exceptions import JobCancelledError
from music2midi.schemas.events import CancellationToken
from music2midi.schemas.ir import ControlEvent, NoteEvent, PitchBendPoint, TrackIR, TrackKind
from music2midi.utils.device import gpu_stage_scope
from music2midi.utils.midi import TRACK_MIDI_SPECS

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionOutput:
    """Return bundle from a transcriber adapter."""

    notes: list[NoteEvent]
    controls: list[ControlEvent] = field(default_factory=list)
    source_model: str = ""
    vocal_f0: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    warnings: list[str] = field(default_factory=list)


def stitch_chunk_outputs(
    chunks: list[tuple[float, float, list[NoteEvent], list[ControlEvent]]],
    is_drum: bool = False,
) -> tuple[list[NoteEvent], list[ControlEvent]]:
    """Stitch overlapping sliding-window chunk predictions cleanly at t_mid.

    chunks: list of (chunk_start_sec, chunk_end_sec, notes, controls) in absolute seconds.
    """
    if not chunks:
        return [], []
    if len(chunks) == 1:
        return list(chunks[0][2]), list(chunks[0][3])

    merged_notes: list[NoteEvent] = []
    merged_controls: list[ControlEvent] = []
    active_cc_state: dict[int, int] = {}

    for idx, (c_start, c_end, notes, controls) in enumerate(chunks):
        if idx == 0:
            left_bound = 0.0
        else:
            prev_end = chunks[idx - 1][1]
            left_bound = 0.5 * (c_start + prev_end) if prev_end > c_start else c_start

        if idx == len(chunks) - 1:
            right_bound = float("inf")
        else:
            next_start = chunks[idx + 1][0]
            right_bound = 0.5 * (c_end + next_start) if c_end > next_start else c_end

        # Select notes whose onset lies inside [left_bound, right_bound).
        selected = [n for n in notes if left_bound <= n.onset_sec < right_bound]
        selected.sort(key=lambda n: (n.onset_sec, n.pitch))

        if idx > 0 and not is_drum:
            # Merge notes sustained across the boundary t_mid = left_bound.
            remaining: list[NoteEvent] = []
            for note in selected:
                merged = False
                if note.onset_sec <= left_bound + 0.08:
                    for j in range(len(merged_notes) - 1, -1, -1):
                        prev = merged_notes[j]
                        if prev.offset_sec < left_bound - 0.05:
                            if prev.offset_sec < left_bound - 0.5:
                                break
                            continue
                        if prev.pitch == note.pitch and prev.offset_sec >= left_bound - 0.05:
                            shift = note.onset_sec - prev.onset_sec
                            combined_bends = list(prev.pitch_bends) + [
                                PitchBendPoint(
                                    rel_time_sec=max(0.0, pb.rel_time_sec + shift),
                                    cents=pb.cents,
                                )
                                for pb in note.pitch_bends
                            ]
                            combined_bends.sort(key=lambda p: p.rel_time_sec)
                            new_offset = max(prev.offset_sec, note.offset_sec)
                            merged_notes[j] = prev.model_copy(
                                update={
                                    "offset_sec": new_offset,
                                    "confidence": max(prev.confidence, note.confidence),
                                    "pitch_bends": combined_bends,
                                }
                            )
                            merged = True
                            break
                if not merged:
                    remaining.append(note)
            merged_notes.extend(remaining)
        else:
            merged_notes.extend(selected)

        # Control events (e.g., CC64 sustain pedal) with boundary state continuity.
        selected_cc = [cc for cc in controls if left_bound <= cc.time_sec < right_bound]
        selected_cc.sort(key=lambda c: (c.time_sec, c.cc_number))

        if idx > 0 and active_cc_state:
            # If pedal was ON at boundary and next chunk starts cleanly with an OFF/ON discrepancy,
            # reconcile missing OFF event if the next chunk has no CC64 event right at boundary.
            for cc_num, last_val in list(active_cc_state.items()):
                if last_val >= 64:
                    first_next = next((c for c in selected_cc if c.cc_number == cc_num), None)
                    if first_next is None:
                        merged_controls.append(
                            ControlEvent(time_sec=left_bound, cc_number=cc_num, value=0)
                        )
                        active_cc_state[cc_num] = 0
                    elif first_next.value >= 64:
                        # Already ON across boundary: avoid duplicate ON right at the seam.
                        selected_cc = [c for c in selected_cc if c is not first_next]

        for cc in selected_cc:
            active_cc_state[cc.cc_number] = cc.value
            merged_controls.append(cc)

    merged_notes.sort(key=lambda n: (n.onset_sec, n.pitch))
    merged_controls.sort(key=lambda c: (c.time_sec, c.cc_number))
    return merged_notes, merged_controls


class BaseTranscriber(ABC):
    """Common interface for all Stage 4 instrument transcribers."""

    model_id: str = "base"
    requires_external_chunking: bool = True

    @abstractmethod
    def transcribe_chunk(
        self,
        audio: np.ndarray,
        sr: int,
        track_name: TrackKind,
        device: str = "cpu",
    ) -> TranscriptionOutput:
        """Transcribe a single audio chunk (N, 2) or (N,) float32."""

    def transcribe_full(
        self,
        audio: np.ndarray,
        sr: int,
        track_name: TrackKind,
        device: str = "cpu",
        cancel_token: CancellationToken | None = None,
        on_chunk_progress: Callable[[float], None] | None = None,
    ) -> TranscriptionOutput:
        """Transcribe a full track without external chunk stitching.

        Subclasses that process full tracks natively can override this to report
        fine-grained progress and check cancellation internally.
        """
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        return self.transcribe_chunk(audio, sr, track_name, device=device)

    def close(self) -> None:
        """Release any cached inference sessions."""
        return None

    def transcribe(
        self,
        audio: np.ndarray,
        sr: int,
        track_name: TrackKind,
        device: str = "cpu",
        window_sec: float = 25.0,
        overlap_sec: float = 4.0,
        cancel_token: CancellationToken | None = None,
        on_chunk_progress: Callable[[float], None] | None = None,
    ) -> TranscriptionOutput:
        """Run single-pass or sliding-window transcription with boundary stitching."""
        duration_sec = float(audio.shape[0]) / float(sr) if sr > 0 else 0.0
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        try:
            if (
                not self.requires_external_chunking
                or duration_sec <= window_sec
                or overlap_sec <= 0.0
                or window_sec <= overlap_sec
            ):
                out = self.transcribe_full(
                    audio,
                    sr,
                    track_name,
                    device=device,
                    cancel_token=cancel_token,
                    on_chunk_progress=on_chunk_progress,
                )
                if on_chunk_progress is not None:
                    on_chunk_progress(1.0)
                return out

            step_sec = window_sec - overlap_sec
            step_samples = max(1, int(round(step_sec * sr)))
            win_samples = max(1, int(round(window_sec * sr)))
            total_samples = audio.shape[0]

            chunks: list[tuple[float, float, list[NoteEvent], list[ControlEvent]]] = []
            warnings: list[str] = []
            vocal_f0_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            starts = list(range(0, total_samples, step_samples))

            for ci, start_idx in enumerate(starts):
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()
                end_idx = min(total_samples, start_idx + win_samples)
                offset_sec = float(start_idx) / float(sr)
                c_end_sec = float(end_idx) / float(sr)
                sub_audio = audio[start_idx:end_idx]

                chunk_out = self.transcribe_chunk(sub_audio, sr, track_name, device=device)
                warnings.extend(chunk_out.warnings)

                shifted_notes = [
                    n.model_copy(
                        update={
                            "onset_sec": n.onset_sec + offset_sec,
                            "offset_sec": n.offset_sec + offset_sec,
                        }
                    )
                    for n in chunk_out.notes
                ]
                shifted_cc = [
                    c.model_copy(update={"time_sec": c.time_sec + offset_sec})
                    for c in chunk_out.controls
                ]
                chunks.append((offset_sec, c_end_sec, shifted_notes, shifted_cc))

                if chunk_out.vocal_f0 is not None:
                    t_arr, f0_arr, vp_arr = chunk_out.vocal_f0
                    vocal_f0_parts.append((t_arr + offset_sec, f0_arr, vp_arr))

                if on_chunk_progress is not None:
                    on_chunk_progress(float(ci + 1) / float(len(starts)))

                if end_idx >= total_samples:
                    break

            is_drum = TRACK_MIDI_SPECS[track_name].is_drum
            notes, controls = stitch_chunk_outputs(chunks, is_drum=is_drum)

            merged_f0: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
            if vocal_f0_parts:
                all_t = np.concatenate([p[0] for p in vocal_f0_parts])
                all_f0 = np.concatenate([p[1] for p in vocal_f0_parts])
                all_vp = np.concatenate([p[2] for p in vocal_f0_parts])
                order = np.argsort(all_t)
                merged_f0 = (all_t[order], all_f0[order], all_vp[order])

            return TranscriptionOutput(
                notes=notes,
                controls=controls,
                source_model=self.model_id,
                vocal_f0=merged_f0,
                warnings=warnings,
            )
        finally:
            self.close()


def transcribe_track_with_fallback(
    primary: BaseTranscriber,
    fallback: BaseTranscriber | None,
    audio: np.ndarray,
    sr: int,
    track_name: TrackKind,
    stem_rms_db: float,
    voiced_ratio: float,
    device: str = "cpu",
    window_sec: float = 25.0,
    overlap_sec: float = 4.0,
    cancel_token: CancellationToken | None = None,
    on_chunk_progress: Callable[[float], None] | None = None,
) -> tuple[TrackIR, tuple[np.ndarray, np.ndarray, np.ndarray] | None, list[str]]:
    """Run primary transcriber with VRAM cleanup and graceful fallback on failure."""
    spec = TRACK_MIDI_SPECS[track_name]
    warnings: list[str] = []
    fallback_used = False

    try:
        with gpu_stage_scope(device):
            out = primary.transcribe(
                audio=audio,
                sr=sr,
                track_name=track_name,
                device=device,
                window_sec=window_sec,
                overlap_sec=overlap_sec,
                cancel_token=cancel_token,
                on_chunk_progress=on_chunk_progress,
            )
        warnings.extend(out.warnings)
        source_model = out.source_model or primary.model_id
    except JobCancelledError:
        raise
    except Exception as exc:
        if fallback is None:
            raise
        logger.warning(
            "Primary transcriber '%s' failed for track '%s' (%s); falling back to '%s'.",
            primary.model_id,
            track_name,
            exc,
            fallback.model_id,
        )
        warnings.append(
            f"Track '{track_name}': primary model '{primary.model_id}' failed ({exc}); "
            f"fell back to '{fallback.model_id}'."
        )
        fallback_used = True
        with gpu_stage_scope(device):
            out = fallback.transcribe(
                audio=audio,
                sr=sr,
                track_name=track_name,
                device=device,
                window_sec=window_sec,
                overlap_sec=overlap_sec,
                cancel_token=cancel_token,
                on_chunk_progress=on_chunk_progress,
            )
        warnings.extend(out.warnings)
        source_model = out.source_model or fallback.model_id

    ir = TrackIR(
        track_name=track_name,
        gm_program=spec.gm_program,
        midi_channel=spec.channel,
        is_drum=spec.is_drum,
        active=True,
        stem_rms_db=stem_rms_db,
        voiced_ratio=voiced_ratio,
        source_model=source_model,
        fallback_used=fallback_used,
        notes=out.notes,
        controls=out.controls,
    )
    return ir, out.vocal_f0, warnings
