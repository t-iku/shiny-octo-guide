"""Device selection, memory profiles, and explicit GPU VRAM release helpers."""

from __future__ import annotations

import gc
import importlib
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MemoryProfile:
    """Chunking and batching profile derived from available device memory."""

    device: str
    vram_gb: float | None
    demucs_segment_sec: float | None
    transcribe_window_sec: float
    transcribe_overlap_sec: float
    batch_size: int
    use_fp16: bool


def _import_torch() -> Any | None:
    try:
        return importlib.import_module("torch")
    except Exception:
        return None


def resolve_device(requested: str = "auto") -> str:
    """Resolve runtime device ('cuda', 'mps', or 'cpu') safely without hard torch dependency."""
    req = requested.lower()
    if req == "cpu":
        return "cpu"

    torch = _import_torch()
    if torch is None:
        if req in ("cuda", "mps"):
            logger.warning("PyTorch not installed; falling back from '%s' to 'cpu'.", req)
        return "cpu"

    if req == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        logger.warning("CUDA requested but unavailable; falling back to 'cpu'.")
        return "cpu"

    if req == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        logger.warning("MPS requested but unavailable; falling back to 'cpu'.")
        return "cpu"

    # auto
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_vram_gb(device: str) -> float | None:
    """Return total VRAM in GiB for CUDA devices, otherwise None."""
    if not device.startswith("cuda"):
        return None
    torch = _import_torch()
    if torch is None or not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return float(props.total_memory) / float(1024**3)


def get_memory_profile(device: str) -> MemoryProfile:
    """Select chunk/batch profile suited to T4 (<=16GB), L4/A100 (>16GB), MPS, or CPU."""
    vram_gb = get_vram_gb(device)
    if device.startswith("cuda") and vram_gb is not None:
        if vram_gb <= 16.5:
            return MemoryProfile(
                device=device,
                vram_gb=vram_gb,
                demucs_segment_sec=7.0,
                transcribe_window_sec=20.0,
                transcribe_overlap_sec=4.0,
                batch_size=1,
                use_fp16=True,
            )
        return MemoryProfile(
            device=device,
            vram_gb=vram_gb,
            demucs_segment_sec=None,
            transcribe_window_sec=30.0,
            transcribe_overlap_sec=4.0,
            batch_size=2,
            use_fp16=True,
        )

    if device == "mps":
        return MemoryProfile(
            device=device,
            vram_gb=None,
            demucs_segment_sec=7.0,
            transcribe_window_sec=20.0,
            transcribe_overlap_sec=4.0,
            batch_size=1,
            use_fp16=False,
        )

    return MemoryProfile(
        device="cpu",
        vram_gb=None,
        demucs_segment_sec=7.0,
        transcribe_window_sec=20.0,
        transcribe_overlap_sec=4.0,
        batch_size=1,
        use_fp16=False,
    )


_onnx_cuda_failed: bool = False
_onnx_cuda_warning_emitted: bool = False
_onnx_dlls_preloaded: bool = False


def reset_onnx_cuda_state() -> None:
    """Reset process-wide ONNX CUDA latch and preload flags (primarily for tests)."""
    global _onnx_cuda_failed, _onnx_cuda_warning_emitted, _onnx_dlls_preloaded
    _onnx_cuda_failed = False
    _onnx_cuda_warning_emitted = False
    _onnx_dlls_preloaded = False


def preload_onnx_cuda_dlls(ort: Any | None = None) -> None:
    """Preload PyTorch CUDA/cuDNN libraries once before creating a CUDA ONNX session."""
    global _onnx_dlls_preloaded
    if _onnx_dlls_preloaded:
        return
    _onnx_dlls_preloaded = True
    _import_torch()
    if ort is None:
        try:
            ort = importlib.import_module("onnxruntime")
        except Exception:
            return
    preload_fn = getattr(ort, "preload_dlls", None)
    if callable(preload_fn):
        try:
            preload_fn()
        except Exception as exc:
            logger.debug("onnxruntime.preload_dlls() skipped: %s", exc)


def mark_onnx_cuda_failed(reason: str | None = None) -> None:
    """Latch ONNX Runtime to CPU for this process and log a single actionable warning."""
    global _onnx_cuda_failed, _onnx_cuda_warning_emitted
    _onnx_cuda_failed = True
    if _onnx_cuda_warning_emitted:
        return
    _onnx_cuda_warning_emitted = True
    detail = f" ({reason})" if reason else ""
    logger.warning(
        "ONNX Runtime CUDAExecutionProvider unavailable%s; falling back to CPUExecutionProvider "
        "for the rest of this process. For CUDA 12.x (e.g. PyTorch cu128), install "
        "'onnxruntime-gpu>=1.21,<1.27'.",
        detail,
    )


def _pb_varint(value: int) -> bytes:
    out = bytearray()
    v = value
    while True:
        byte = v & 0x7F
        v >>= 7
        if v:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _pb_bytes(field_num: int, payload: bytes) -> bytes:
    tag = (field_num << 3) | 2
    return _pb_varint(tag) + _pb_varint(len(payload)) + payload


def _pb_value_info(name: str) -> bytes:
    dim = _pb_varint((1 << 3) | 0) + _pb_varint(1)  # dim_value = 1
    shape = _pb_bytes(1, dim)
    tensor_type = _pb_varint((1 << 3) | 0) + _pb_varint(1) + _pb_bytes(2, shape)  # elem_type=FLOAT
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_bytes(1, name.encode("ascii")) + _pb_bytes(2, type_proto)


def _build_minimal_onnx_identity_model() -> bytes:
    """Build a minimal valid ONNX IR v7 (opset 13) Identity graph in pure Python."""
    node = (
        _pb_bytes(1, b"x")
        + _pb_bytes(2, b"y")
        + _pb_bytes(4, b"Identity")
    )
    graph = (
        _pb_bytes(1, node)
        + _pb_bytes(2, b"probe")
        + _pb_bytes(11, _pb_value_info("x"))
        + _pb_bytes(12, _pb_value_info("y"))
    )
    opset = _pb_varint((2 << 3) | 0) + _pb_varint(13)  # version = 13
    return (
        _pb_varint((1 << 3) | 0)
        + _pb_varint(7)  # ir_version = 7
        + _pb_bytes(7, graph)
        + _pb_bytes(8, opset)
    )


def get_onnx_providers(device: str) -> list[str]:
    """Return ordered ONNX Runtime execution providers matching the target device."""
    try:
        ort = importlib.import_module("onnxruntime")
        available = list(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]

    providers: list[str] = []
    if device.startswith("cuda") and "CUDAExecutionProvider" in available and not _onnx_cuda_failed:
        providers.append("CUDAExecutionProvider")
    if device == "mps" and "CoreMLExecutionProvider" in available:
        providers.append("CoreMLExecutionProvider")
    if "CPUExecutionProvider" in available or not providers:
        providers.append("CPUExecutionProvider")
    return providers


def probe_onnx_cuda_provider() -> tuple[bool, str]:
    """Verify ONNX Runtime can actually initialize a CUDAExecutionProvider session."""
    try:
        ort = importlib.import_module("onnxruntime")
    except Exception:
        return False, "onnxruntime not installed"

    try:
        available = list(ort.get_available_providers())
    except Exception as exc:
        return False, f"Failed to query ONNX Runtime providers: {exc}"

    if "CUDAExecutionProvider" not in available:
        return (
            False,
            f"CUDAExecutionProvider not built in (available: {', '.join(available)})",
        )

    preload_onnx_cuda_dlls(ort)
    try:
        session = ort.InferenceSession(
            _build_minimal_onnx_identity_model(),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        get_providers_fn = getattr(session, "get_providers", None)
        active = list(get_providers_fn()) if callable(get_providers_fn) else []
        if "CUDAExecutionProvider" in active:
            return True, "CUDAExecutionProvider OK"
        return (
            False,
            "CUDAExecutionProvider failed to load "
            f"(active: {', '.join(active) or 'none'}; check CUDA/onnxruntime-gpu compatibility)",
        )
    except Exception as exc:
        return False, f"CUDAExecutionProvider load error: {exc}"


@contextmanager
def gpu_stage_scope(device: str) -> Iterator[None]:
    """Force garbage collection and GPU cache release at stage boundaries."""
    try:
        yield
    finally:
        gc.collect()
        torch = _import_torch()
        if torch is not None:
            try:
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                elif device == "mps" and hasattr(torch, "mps") and torch.mps.is_available():
                    torch.mps.empty_cache()
            except Exception as exc:
                logger.debug("GPU cache cleanup skipped: %s", exc)
