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


def get_onnx_providers(device: str) -> list[str]:
    """Return ordered ONNX Runtime execution providers matching the target device."""
    try:
        ort = importlib.import_module("onnxruntime")
        available = list(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]

    providers: list[str] = []
    if device.startswith("cuda") and "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    if device == "mps" and "CoreMLExecutionProvider" in available:
        providers.append("CoreMLExecutionProvider")
    if "CPUExecutionProvider" in available or not providers:
        providers.append("CPUExecutionProvider")
    return providers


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
