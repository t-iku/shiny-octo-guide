"""Unit tests boosting coverage across ONNX Basic Pitch, separator fallbacks, factory, device."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from music2midi.config import PipelineConfig, SeparationConfig, TranscriptionConfig
from music2midi.registry import ModelRegistry
from music2midi.stages.separate import (
    AudioSeparatorAdapter,
    SpectralFallbackSeparator,
    separate_audio,
)
from music2midi.stages.transcribe import (
    BasicPitchPolyTranscriber,
    BassTranscriber,
    SimpleThreeBandDrumTranscriber,
    SpectralDrumTranscriber,
    TranskunPianoTranscriber,
    VocalTranscriber,
    build_transcribers,
)
from music2midi.stages.transcribe._basic_pitch_onnx import (
    ANNOTATIONS_N_SEMITONES,
    AUDIO_N_SAMPLES,
    N_FREQ_BINS_CONTOURS,
    BasicPitchOnnxRunner,
    _decode_polyphonic_notes,
    _get_inferred_onsets,
    _model_frames_to_time,
    _unwrap_output,
    resolve_basic_pitch_onnx_path,
)
from music2midi.utils.audio import (
    bandpass_filter,
    db_to_linear,
    linear_to_db,
    lowpass_filter,
    resample_audio,
)
from music2midi.utils.device import (
    get_memory_profile,
    get_onnx_providers,
    get_vram_gb,
    gpu_stage_scope,
    resolve_device,
)


class _FakeOrtInput:
    name = "serving_default_input_2:0"


class _FakeOrtOutput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeOrtSession:
    def get_inputs(self) -> list[_FakeOrtInput]:
        return [_FakeOrtInput()]

    def get_outputs(self) -> list[_FakeOrtOutput]:
        return [
            _FakeOrtOutput("StatefulPartitionedCall:0"),
            _FakeOrtOutput("StatefulPartitionedCall:1"),
            _FakeOrtOutput("StatefulPartitionedCall:2"),
        ]

    def run(
        self,
        output_names: list[str],
        feeds: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        x = feeds["serving_default_input_2:0"]
        assert x.shape == (1, AUDIO_N_SAMPLES, 1)
        n_frames = 172
        note_o = np.zeros((1, n_frames, ANNOTATIONS_N_SEMITONES), dtype=np.float32)
        onset_o = np.zeros((1, n_frames, ANNOTATIONS_N_SEMITONES), dtype=np.float32)
        contour_o = np.zeros((1, n_frames, N_FREQ_BINS_CONTOURS), dtype=np.float32)
        # Inject one clear A4 (midi 69 -> note bin 48, contour bin 144)
        note_o[0, 30:90, 48] = 0.85
        onset_o[0, 30, 48] = 0.90
        contour_o[0, 30:90, 144] = 0.90
        return [note_o, onset_o, contour_o]


def test_basic_pitch_onnx_runner_and_decoding(tmp_path: Path) -> None:
    model_file = tmp_path / "basic_pitch" / "nmp.onnx"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"fake")
    assert resolve_basic_pitch_onnx_path(model_dir=tmp_path) == model_file

    times = _model_frames_to_time(100)
    assert times.shape == (100,) and np.all(np.diff(times) >= 0.0)

    unwrapped = _unwrap_output(np.ones((2, 172, 88), dtype=np.float32), 44100, 30, 40000)
    assert unwrapped.shape[1] == 88

    onsets = np.zeros((50, 88), dtype=np.float32)
    frames = np.zeros((50, 88), dtype=np.float32)
    onsets[10, 40] = 0.9
    frames[10:35, 40] = 0.8
    # Trigger melodia continuation note at bin 50 without onset peak
    frames[20:40, 50] = 0.7
    contours = np.zeros((50, N_FREQ_BINS_CONTOURS), dtype=np.float32)
    contours[10:40, 120] = 0.8
    contours[20:40, 150] = 0.8

    inferred = _get_inferred_onsets(onsets, frames)
    assert inferred.shape == onsets.shape
    decoded = _decode_polyphonic_notes(
        frames,
        onsets,
        contours,
        onset_thresh=0.5,
        frame_thresh=0.3,
        min_note_len_frames=5,
        min_midi=21,
        max_midi=108,
        include_pitch_bends=True,
    )
    assert len(decoded) >= 2

    fake_ort = SimpleNamespace(
        InferenceSession=lambda path, providers: _FakeOrtSession(),
        get_available_providers=lambda: ["CPUExecutionProvider"],
    )
    with patch("importlib.import_module", return_value=fake_ort):
        runner = BasicPitchOnnxRunner(model_path=model_file, device="cpu")
        sr = 22050
        audio = np.zeros(sr * 2, dtype=np.float32)
        notes = runner.transcribe_notes(audio, sr, "guitar", include_pitch_bends=True)
        assert any(n.pitch == 69 for n in notes)
        runner.close()

    # Exercise Poly, Bass, Vocal transcribers with injected runner
    class _StubRunner(BasicPitchOnnxRunner):
        def predict_activations(self, mono_22k: np.ndarray) -> dict[str, np.ndarray]:
            n_f = 172
            note_o = np.zeros((n_f, ANNOTATIONS_N_SEMITONES), dtype=np.float32)
            onset_o = np.zeros((n_f, ANNOTATIONS_N_SEMITONES), dtype=np.float32)
            contour_o = np.zeros((n_f, N_FREQ_BINS_CONTOURS), dtype=np.float32)
            # A4 (midi 69, bin 48) for guitar/vocal & E2 (midi 40, bin 19) for bass
            note_o[20:80, 48] = 0.85
            onset_o[20, 48] = 0.9
            contour_o[20:80, 144] = 0.9
            note_o[20:80, 19] = 0.85
            onset_o[20, 19] = 0.9
            contour_o[20:80, 57] = 0.9
            return {"note": note_o, "onset": onset_o, "contour": contour_o}

    stub = _StubRunner()
    sr = 22050
    t = np.arange(sr, dtype=np.float32) / sr
    tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    assert BasicPitchPolyTranscriber(runner=stub).transcribe_chunk(tone, sr, "guitar").notes
    assert BassTranscriber(runner=stub).transcribe_chunk(tone, sr, "bass").notes
    v_out = VocalTranscriber(runner=stub).transcribe_chunk(tone, sr, "vocals")
    assert v_out.notes and v_out.vocal_f0 is not None


def test_build_transcribers_all_roles() -> None:
    cfg = TranscriptionConfig()
    p, pf = build_transcribers("piano", "transkun_v2", cfg)
    assert isinstance(p, TranskunPianoTranscriber) and isinstance(pf, BasicPitchPolyTranscriber)
    p2, _ = build_transcribers("piano", "basic_pitch", cfg)
    assert isinstance(p2, BasicPitchPolyTranscriber)
    v, vf = build_transcribers("vocals", "basic_pitch_vocal", cfg)
    assert isinstance(v, VocalTranscriber) and isinstance(vf, BasicPitchPolyTranscriber)
    d, df = build_transcribers("drums", "spectral_drum", cfg)
    assert isinstance(d, SpectralDrumTranscriber) and isinstance(df, SimpleThreeBandDrumTranscriber)
    d2, _ = build_transcribers("drums", "simple_drum_3band", cfg)
    assert isinstance(d2, SimpleThreeBandDrumTranscriber)
    b, bf = build_transcribers("bass", "basic_pitch_bass", cfg)
    assert isinstance(b, BassTranscriber) and isinstance(bf, BasicPitchPolyTranscriber)
    g, _ = build_transcribers("guitar", "basic_pitch", cfg)
    assert isinstance(g, BasicPitchPolyTranscriber)
    o, _ = build_transcribers("other", "basic_pitch", cfg)
    assert isinstance(o, BasicPitchPolyTranscriber)


def test_spectral_separator_and_solo_bypass() -> None:
    sr = 22050
    t = np.arange(sr, dtype=np.float32) / sr
    tone = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([tone, tone], axis=1)

    dsp_sep = SpectralFallbackSeparator()
    stems = dsp_sep.separate(stereo, sr, "htdemucs_6s", "cpu")
    assert set(stems.keys()) == {"vocals", "drums", "bass", "piano", "guitar", "other"}
    assert all(arr.shape == stereo.shape for arr in stems.values())

    # Full separate_audio with solo bypass
    solo_cfg = PipelineConfig.from_preset("solo-piano")
    plan = ModelRegistry.from_default().resolve_plan(solo_cfg)
    solo_res = separate_audio(stereo, sr, solo_cfg.separation, ["piano"], plan)
    assert solo_res.stems["piano"].active is True

    # Full separate_audio with missing demucs triggers DSP fallback gracefully
    bal_cfg = PipelineConfig.from_preset("balanced")
    bal_plan = ModelRegistry.from_default().resolve_plan(bal_cfg)
    bal_res = separate_audio(
        stereo,
        sr,
        SeparationConfig(enabled=True, stem_model="htdemucs_6s"),
        ["vocals", "piano", "bass", "drums", "guitar", "other"],
        bal_plan,
    )
    assert any("fallback" in w.lower() for w in bal_res.warnings)
    assert AudioSeparatorAdapter._filename_for_model("bs_roformer_6s") == "BS-Roformer-SW.ckpt"
    assert AudioSeparatorAdapter._filename_for_model("uvr_dereverb") == "UVR-DeEcho-DeReverb.pth"


def test_device_and_audio_filter_helpers() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") == "cpu"
    assert resolve_device("cuda") == "cpu"
    assert resolve_device("mps") == "cpu"
    assert get_vram_gb("cpu") is None
    assert get_memory_profile("cpu").device == "cpu"
    assert "CPUExecutionProvider" in get_onnx_providers("cpu")
    with gpu_stage_scope("cpu"):
        pass

    assert linear_to_db(0.0) == -120.0
    assert abs(db_to_linear(0.0) - 1.0) < 1e-6
    sr = 22050
    sig = np.random.default_rng(0).normal(0.0, 0.2, sr).astype(np.float32)
    assert bandpass_filter(sig, sr, 100.0, 1000.0).shape == sig.shape
    assert lowpass_filter(sig, sr, 500.0).shape == sig.shape
    assert resample_audio(sig, sr, 16000).shape[0] > 0


def test_basic_pitch_runner_reused_across_chunks_and_closed_once() -> None:
    sr = 22050
    t = np.arange(sr * 9, dtype=np.float32) / sr
    audio_long = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    cases = [
        (
            "music2midi.stages.transcribe.poly.BasicPitchOnnxRunner",
            BasicPitchPolyTranscriber(),
            "guitar",
        ),
        ("music2midi.stages.transcribe.bass.BasicPitchOnnxRunner", BassTranscriber(), "bass"),
        ("music2midi.stages.transcribe.vocal.BasicPitchOnnxRunner", VocalTranscriber(), "vocals"),
    ]

    def _make_spy(counter: dict[str, int]) -> type[object]:
        class _SpyRunner:
            def __init__(self, *args: object, **kwargs: object) -> None:
                counter["init"] += 1

            def transcribe_notes(self, *args: object, **kwargs: object) -> list[object]:
                counter["transcribe"] += 1
                return []

            def close(self) -> None:
                counter["close"] += 1

        return _SpyRunner

    for target, transcriber, track in cases:
        counts = {"init": 0, "transcribe": 0, "close": 0}
        with patch(target, _make_spy(counts)):
            transcriber.transcribe(
                audio_long,
                sr=sr,
                track_name=track,  # type: ignore[arg-type]
                device="cpu",
                window_sec=4.0,
                overlap_sec=1.0,
            )

        assert counts["init"] == 1, f"{track}: expected 1 runner init, got {counts}"
        assert counts["transcribe"] == 1, (
            f"{track}: expected 1 full-track call (no external chunking), got {counts}"
        )
        assert counts["close"] == 1, f"{track}: expected 1 runner close, got {counts}"


def test_onnx_cuda_failure_warns_once_and_latches_cpu(tmp_path: Path, caplog: object) -> None:
    import logging

    import pytest

    from music2midi.utils.device import reset_onnx_cuda_state

    assert isinstance(caplog, pytest.LogCaptureFixture)
    model_file = tmp_path / "nmp.onnx"
    model_file.write_bytes(b"fake")

    # Case A: InferenceSession silently falls back to CPUExecutionProvider
    class _CpuOnlySession(_FakeOrtSession):
        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    fake_ort_silent = SimpleNamespace(
        InferenceSession=lambda path, providers: _CpuOnlySession(),
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    try:
        reset_onnx_cuda_state()
        with (
            caplog.at_level(logging.WARNING, logger="music2midi.utils.device"),
            patch("importlib.import_module", return_value=fake_ort_silent),
        ):
            r1 = BasicPitchOnnxRunner(model_path=model_file, device="cuda")
            r1._get_session()
            r1.close()
            assert get_onnx_providers("cuda") == ["CPUExecutionProvider"]
            r2 = BasicPitchOnnxRunner(model_path=model_file, device="cuda")
            r2._get_session()
            r2.close()
        cuda_warnings = [rec for rec in caplog.records if "CUDAExecutionProvider" in rec.message]
        assert len(cuda_warnings) == 1
    finally:
        reset_onnx_cuda_state()

    # Case B: InferenceSession raises on CUDA, retries on CPU, latches CPU
    caplog.clear()
    calls: list[list[str]] = []

    def _raise_on_cuda(path: str, providers: list[str]) -> _FakeOrtSession:
        calls.append(list(providers))
        if "CUDAExecutionProvider" in providers:
            raise RuntimeError("libcublasLt.so.13: cannot open shared object file")
        return _FakeOrtSession()

    fake_ort_err = SimpleNamespace(
        InferenceSession=_raise_on_cuda,
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    try:
        reset_onnx_cuda_state()
        with (
            caplog.at_level(logging.WARNING, logger="music2midi.utils.device"),
            patch("importlib.import_module", return_value=fake_ort_err),
        ):
            r1 = BasicPitchOnnxRunner(model_path=model_file, device="cuda")
            r1._get_session()
            r1.close()
            assert get_onnx_providers("cuda") == ["CPUExecutionProvider"]
            r2 = BasicPitchOnnxRunner(model_path=model_file, device="cuda")
            r2._get_session()
            r2.close()
        assert calls == [
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            ["CPUExecutionProvider"],
            ["CPUExecutionProvider"],
        ]
        cuda_warnings = [rec for rec in caplog.records if "libcublasLt.so.13" in rec.message]
        assert len(cuda_warnings) == 1
    finally:
        reset_onnx_cuda_state()


def test_minimal_onnx_identity_model_and_cuda_probe() -> None:
    import onnxruntime as ort

    from music2midi.utils.device import (
        _build_minimal_onnx_identity_model,
        probe_onnx_cuda_provider,
        reset_onnx_cuda_state,
    )

    model_bytes = _build_minimal_onnx_identity_model()
    sess = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    (out,) = sess.run(None, {"x": np.array([2.5], dtype=np.float32)})
    assert np.allclose(out, np.array([2.5], dtype=np.float32))

    try:
        reset_onnx_cuda_state()
        fake_ok = SimpleNamespace(
            get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
            InferenceSession=lambda b, providers: SimpleNamespace(
                get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
            ),
        )
        with patch("importlib.import_module", return_value=fake_ok):
            ok, msg = probe_onnx_cuda_provider()
        assert ok is True and "CUDAExecutionProvider OK" in msg

        reset_onnx_cuda_state()
        fake_fb = SimpleNamespace(
            get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
            InferenceSession=lambda b, providers: SimpleNamespace(
                get_providers=lambda: ["CPUExecutionProvider"]
            ),
        )
        with patch("importlib.import_module", return_value=fake_fb):
            ok2, msg2 = probe_onnx_cuda_provider()
        assert ok2 is False and "failed to load" in msg2
    finally:
        reset_onnx_cuda_state()


def test_cli_doctor_reports_pytorch_onnx_audio_separator_and_env(
    tmp_path: Path, monkeypatch: object
) -> None:
    import importlib.util as real_util

    from typer.testing import CliRunner

    from music2midi.cli import app

    monkeypatch.setenv("COLUMNS", "200")  # type: ignore[attr-defined]
    monkeypatch.setenv("MUSIC2MIDI_MODEL_DIR", str(tmp_path / "models"))  # type: ignore[attr-defined]
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))  # type: ignore[attr-defined]
    orig_find_spec = real_util.find_spec

    def _fake_find_spec(name: str, package: str | None = None) -> object:
        if name == "audio_separator":
            return SimpleNamespace(name="audio_separator")
        return orig_find_spec(name, package)

    runner = CliRunner()
    with (
        patch("music2midi.cli.importlib.util.find_spec", side_effect=_fake_find_spec),
        patch(
            "music2midi.cli._check_audio_separator_model_support",
            return_value=("0.30.2", False),
        ),
    ):
        res_warn = runner.invoke(app, ["doctor", "--cache-dir", str(tmp_path / "cache")])
    assert res_warn.exit_code == 0, res_warn.output
    assert "PyTorch / CUDA" in res_warn.output
    assert "ONNX Runtime" in res_warn.output
    assert "v0.30.2" in res_warn.output and "unsupported" in res_warn.output
    assert "TORCH_HOME" in res_warn.output and str(tmp_path / "torch") in res_warn.output

    with (
        patch("music2midi.cli.importlib.util.find_spec", side_effect=_fake_find_spec),
        patch(
            "music2midi.cli._check_audio_separator_model_support",
            return_value=("0.49.2", True),
        ),
    ):
        res_ok = runner.invoke(app, ["doctor", "--cache-dir", str(tmp_path / "cache")])
    assert res_ok.exit_code == 0, res_ok.output
    assert "v0.49.2" in res_ok.output and "supported" in res_ok.output


def test_transkun_caches_model_and_skips_external_chunking(tmp_path: Path) -> None:
    """Regression test for P0-3: Transkun loads checkpoint once and processes full track."""
    from contextlib import contextmanager

    load_calls: list[str] = []
    transcribe_lengths: list[int] = []

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr

        def to(self, device: str) -> _FakeTensor:
            return self

    class _FakeModel:
        fs = 22050

        def __init__(self, conf: object) -> None:
            self.conf = conf

        def to(self, device: str) -> _FakeModel:
            return self

        def load_state_dict(self, state: object, strict: bool = False) -> None:
            return None

        def eval(self) -> None:
            return None

        def transcribe(self, x: _FakeTensor, discardSecondHalf: bool = False) -> list[object]:
            transcribe_lengths.append(x.arr.shape[0])
            return [SimpleNamespace(pitch=60, start=0.2, end=0.8, velocity=90)]

    @contextmanager
    def _fake_inference_mode():  # type: ignore[no-untyped-def]
        yield

    def _fake_torch_load(path: str, map_location: str = "cpu") -> dict[str, object]:
        load_calls.append(path)
        return {"best_state_dict": {}}

    fake_torch = SimpleNamespace(
        load=_fake_torch_load,
        from_numpy=lambda arr: _FakeTensor(arr),
        inference_mode=_fake_inference_mode,
    )
    fake_moduleconf = SimpleNamespace(
        parseFromFile=lambda path: {
            "Model": SimpleNamespace(module=SimpleNamespace(TransKun=_FakeModel), config={})
        }
    )

    class _FakeTraversable:
        def __init__(self, p: Path) -> None:
            self._p = p

        def joinpath(self, rel: str) -> _FakeTraversable:
            return _FakeTraversable(self._p / rel)

    @contextmanager
    def _fake_as_file(trav: _FakeTraversable):  # type: ignore[no-untyped-def]
        yield trav._p

    import importlib as real_importlib

    import music2midi.stages.transcribe.piano as piano_mod

    real_import = real_importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> object:
        if name == "torch":
            return fake_torch
        if name == "moduleconf":
            return fake_moduleconf
        return real_import(name, package)

    sr = 22050
    long_audio = np.zeros((sr * 12, 2), dtype=np.float32)

    with (
        patch.object(piano_mod.importlib, "import_module", side_effect=_fake_import),
        patch.object(
            piano_mod.pkg_resources,
            "files",
            return_value=_FakeTraversable(tmp_path),
        ),
        patch.object(
            piano_mod.pkg_resources,
            "as_file",
            side_effect=_fake_as_file,
        ),
    ):
        tr = TranskunPianoTranscriber()
        # 1) Full-track transcribe() skips external chunking (window_sec=5 < 12s audio).
        out = tr.transcribe(long_audio, sr=sr, track_name="piano", window_sec=5.0, overlap_sec=1.0)
        assert len(out.notes) == 1
        assert len(load_calls) == 1
        assert transcribe_lengths == [sr * 12]
        assert tr._model is None  # Released by close() in transcribe() finally block.

        # 2) Repeated transcribe_chunk() calls reuse the cached model until close().
        tr.transcribe_chunk(long_audio[:sr], sr=sr, track_name="piano")
        tr.transcribe_chunk(long_audio[:sr], sr=sr, track_name="piano")
        assert len(load_calls) == 2
        tr.close()
        assert tr._model is None


def test_basic_pitch_transcribers_decode_full_track_without_chunk_seams() -> None:
    """Regression test for P0-4: Basic Pitch transcribers run full-track activations once."""
    import pytest

    from music2midi.exceptions import JobCancelledError
    from music2midi.schemas.events import CancellationToken

    sr = 22050
    long_audio = np.zeros(sr * 12, dtype=np.float32)
    call_lengths: list[int] = []

    class _FullTrackStubRunner(BasicPitchOnnxRunner):
        def predict_activations(
            self,
            mono_22k: np.ndarray,
            cancel_token: CancellationToken | None = None,
            on_progress: object = None,
        ) -> dict[str, np.ndarray]:
            call_lengths.append(mono_22k.shape[0])
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            if callable(on_progress):
                on_progress(0.5)
                on_progress(1.0)
            n_f = int(round((mono_22k.shape[0] / sr) * 86))
            note_o = np.zeros((n_f, ANNOTATIONS_N_SEMITONES), dtype=np.float32)
            onset_o = np.zeros((n_f, ANNOTATIONS_N_SEMITONES), dtype=np.float32)
            contour_o = np.zeros((n_f, N_FREQ_BINS_CONTOURS), dtype=np.float32)
            # One sustained A4 note spanning across t=3s..7s (would cross a 5s chunk seam!)
            note_o[260:600, 48] = 0.85
            onset_o[260, 48] = 0.90
            contour_o[260:600, 144] = 0.90
            return {"note": note_o, "onset": onset_o, "contour": contour_o}

    stub = _FullTrackStubRunner()
    progress_vals: list[float] = []
    poly = BasicPitchPolyTranscriber(runner=stub)
    out = poly.transcribe(
        long_audio,
        sr=sr,
        track_name="guitar",
        window_sec=5.0,
        overlap_sec=1.0,
        on_chunk_progress=progress_vals.append,
    )
    assert call_lengths == [sr * 12]
    assert len(out.notes) == 1
    assert out.notes[0].pitch == 69
    assert out.notes[0].offset_sec - out.notes[0].onset_sec > 3.5
    assert 0.5 in progress_vals and progress_vals[-1] == 1.0

    # Bass and Vocal also bypass external chunking
    call_lengths.clear()
    BassTranscriber(runner=stub).transcribe(
        long_audio, sr=sr, track_name="bass", window_sec=5.0, overlap_sec=1.0
    )
    assert call_lengths == [sr * 12]

    call_lengths.clear()
    VocalTranscriber(runner=stub, include_pitch_bends=False).transcribe(
        long_audio, sr=sr, track_name="vocals", window_sec=5.0, overlap_sec=1.0
    )
    assert call_lengths == [sr * 12]

    # Cancellation propagates immediately
    tok = CancellationToken()
    tok.cancel()
    with pytest.raises(JobCancelledError):
        poly.transcribe(long_audio, sr=sr, track_name="guitar", cancel_token=tok)


