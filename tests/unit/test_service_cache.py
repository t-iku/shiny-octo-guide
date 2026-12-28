"""Unit tests for JobCacheStore (FLAC stems, index, LRU), TranscriptionService, and cancellation."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from music2midi.cache import JobCacheStore
from music2midi.config import PipelineConfig, PostProcessConfig
from music2midi.exceptions import JobCancelledError
from music2midi.pipeline import Pipeline
from music2midi.schemas.events import CancellationToken, ProgressEvent
from music2midi.schemas.ir import NoteEvent, TrackKind
from music2midi.service import TranscriptionService
from music2midi.stages.separate import BaseSeparator
from music2midi.stages.transcribe.base import BaseTranscriber, TranscriptionOutput


class _MockSeparator(BaseSeparator):
    def separate(
        self, stereo: np.ndarray, sr: int, model_id: str, device: str
    ) -> dict[TrackKind, np.ndarray]:
        return {
            "piano": stereo * 0.5,
            "bass": stereo * 0.2,
            "drums": stereo * 0.2,
            "vocals": np.zeros_like(stereo),
            "guitar": np.zeros_like(stereo),
            "other": np.zeros_like(stereo),
        }


class _MockTranscriber(BaseTranscriber):
    model_id = "mock_model"

    def __init__(self, delay_sec: float = 0.0) -> None:
        self.calls = 0
        self.delay_sec = delay_sec

    def transcribe_chunk(
        self, audio: np.ndarray, sr: int, track_name: TrackKind, device: str = "cpu"
    ) -> TranscriptionOutput:
        self.calls += 1
        if self.delay_sec > 0.0:
            time.sleep(self.delay_sec)
        pitch = {"piano": 60, "bass": 40, "drums": 36}.get(track_name, 64)
        return TranscriptionOutput(
            notes=[
                NoteEvent(
                    pitch=pitch,
                    onset_sec=0.1,
                    offset_sec=0.6,
                    velocity=90,
                    confidence=0.9,
                    instrument=track_name,
                    gm_program=0,
                    is_drum=(track_name == "drums"),
                    source_model=self.model_id,
                )
            ],
            source_model=self.model_id,
        )


def _write_test_wav(path: Path, dur_sec: float = 2.0, sr: int = 22050) -> None:
    t = np.arange(int(dur_sec * sr), dtype=np.float32) / sr
    y = (0.4 * np.sin(2.0 * np.pi * 261.63 * t)).astype(np.float32)
    sf.write(str(path), np.stack([y, y], axis=1), sr)


def test_flac_cache_hit_refine_under_1s_and_lru(tmp_path: Path) -> None:
    audio_path = tmp_path / "song.wav"
    _write_test_wav(audio_path)
    cache_dir = tmp_path / "cache"
    mock_tr = _MockTranscriber()
    pipe = Pipeline(
        separator_override=_MockSeparator(),
        transcriber_overrides={"piano": mock_tr, "bass": mock_tr, "drums": mock_tr},
    )
    svc = TranscriptionService(cache_dir=cache_dir, pipeline=pipe)

    events: list[ProgressEvent] = []
    cfg = PipelineConfig.from_preset(
        "balanced",
        overrides={
            "structure": {"beat_model": "librosa"},
            "preprocessing": {"target_sr": 22050},
            "cache": {"cache_dir": str(cache_dir), "stem_cache_format": "flac"},
        },
    )
    res1 = svc.transcribe(audio_path, tmp_path / "out1.mid", config=cfg, on_progress=events.append)
    assert res1.artifacts.midi_path.is_file()
    assert mock_tr.calls == 3  # piano, bass, drums active
    assert any(p.suffix == ".flac" for p in res1.artifacts.stem_paths.values())
    assert events[-1].stage == "completed" and events[-1].progress == 1.0

    # Changing postprocess config hits IR cache without calling transcriber again!
    cfg2 = cfg.model_copy(
        update={"postprocessing": cfg.postprocessing.model_copy(update={"quantize_strength": 0.9})}
    )
    res2 = svc.transcribe(audio_path, tmp_path / "out2.mid", config=cfg2)
    assert res2.job_id == res1.job_id
    assert mock_tr.calls == 3  # unchanged!

    # refine() by audio path completes in < 1.0s and filters tracks.
    t0 = time.perf_counter()
    refined = svc.refine(
        job_id_or_audio=audio_path,
        output_midi=tmp_path / "refined.mid",
        postprocess_config=PostProcessConfig(quantize_strength=0.8),
        enabled_tracks=["piano"],
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert refined.report.track_note_counts == {"piano": 1}

    # Service job management + PianoRollPayload
    assert svc.get_job(res1.job_id).status == "completed"
    assert svc.get_job_artifacts(res1.job_id).midi_path.name == "refined.mid"
    payload = svc.get_pianoroll_payload(res1.job_id)
    assert payload.schema_version == "1.0"
    assert len(svc.list_jobs()) == 1

    # LRU eviction
    store = JobCacheStore(cache_dir)
    audio2 = tmp_path / "song2.wav"
    _write_test_wav(audio2, dur_sec=2.2)
    res_other = svc.transcribe(audio2, tmp_path / "other.mid", config=cfg)
    evicted = store.enforce_lru_limit(0.000001, protected_job_id=res_other.job_id)
    assert res1.job_id in evicted
    svc.delete_job(res_other.job_id)
    assert svc.list_jobs() == []


def test_multithreaded_cancellation_token(tmp_path: Path) -> None:
    audio_path = tmp_path / "cancel.wav"
    _write_test_wav(audio_path)
    cache_dir = tmp_path / "cache"
    slow_tr = _MockTranscriber(delay_sec=0.25)
    pipe = Pipeline(
        separator_override=_MockSeparator(),
        transcriber_overrides={"piano": slow_tr, "bass": slow_tr, "drums": slow_tr},
    )
    svc = TranscriptionService(cache_dir=cache_dir, pipeline=pipe)
    cfg = PipelineConfig.from_preset(
        "balanced",
        overrides={
            "structure": {"beat_model": "librosa"},
            "preprocessing": {"target_sr": 22050},
            "cache": {"cache_dir": str(cache_dir)},
        },
    )

    token = CancellationToken()

    def _cancel_later() -> None:
        time.sleep(0.12)
        token.cancel()

    thread = threading.Thread(target=_cancel_later)
    thread.start()
    with pytest.raises(JobCancelledError):
        svc.transcribe(audio_path, tmp_path / "out.mid", config=cfg, cancel_token=token)
    thread.join()
    jobs = svc.list_jobs()
    assert jobs and jobs[0].status == "cancelled"
