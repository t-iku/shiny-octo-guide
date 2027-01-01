"""IR cache store with 16-bit FLAC stem persistence, index lookup, and LRU cleanup."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf
from pydantic import BaseModel, Field

from music2midi.exceptions import JobNotFoundError
from music2midi.schemas.events import JobArtifacts, JobSummary
from music2midi.schemas.ir import BeatGrid, LicensePolicy, TrackIR, TrackKind
from music2midi.schemas.pianoroll import PianoRollPayload
from music2midi.schemas.report import ModelLicenseAudit, TranscriptionReport

logger = logging.getLogger(__name__)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_default_cache_dir(explicit: Path | None = None) -> Path:
    """Resolve IR cache directory from explicit path, MUSIC2MIDI_CACHE_DIR, or home default."""
    if explicit is not None:
        return explicit.expanduser().resolve()
    env_val = os.environ.get("MUSIC2MIDI_CACHE_DIR")
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (Path.home() / ".cache" / "music2midi" / "jobs").resolve()


class JobManifest(BaseModel):
    """Metadata persisted inside each job directory."""

    job_id: str
    audio_sha256: str
    upstream_hash: str
    source_audio_name: str
    source_audio_path: str | None = None
    preset: str
    license_policy: LicensePolicy
    status: Literal["running", "completed", "failed", "cancelled"] = "running"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_accessed_ts: float = Field(default_factory=time.time)
    sample_rate: int = 44100
    duration_sec: float = 0.0
    tuning_offset_cents: float = 0.0
    active_start_sec: float = 0.0
    active_end_sec: float = 0.0
    is_silent: bool = False
    warnings: list[str] = Field(default_factory=list)
    models_audit: list[ModelLicenseAudit] = Field(default_factory=list)
    stage_timings_sec: dict[str, float] = Field(default_factory=dict)
    stem_cache_format: Literal["flac", "wav"] = "flac"


class CacheIndex(BaseModel):
    """Lookup index mapping audio SHA-256 and resolved paths to latest job IDs."""

    by_audio_sha256: dict[str, str] = Field(default_factory=dict)
    by_audio_path: dict[str, str] = Field(default_factory=dict)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


class JobCacheStore:
    """Manages persistent IR cache directories and LRU eviction."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.root = get_default_cache_dir(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root / "index.json"

    @staticmethod
    def build_job_id(audio_sha256: str, upstream_hash: str) -> str:
        """Build deterministic job ID from audio and Stage 1-4 upstream hashes."""
        return f"{audio_sha256[:12]}_{upstream_hash[:12]}"

    def job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def _load_index(self) -> CacheIndex:
        if not self._index_path.is_file():
            return CacheIndex()
        try:
            data = json.loads(self._index_path.read_text(encoding="utf-8"))
            return CacheIndex.model_validate(data)
        except Exception as exc:
            logger.warning("Corrupt cache index (%s); rebuilding empty index.", exc)
            return CacheIndex()

    def _save_index(self, index: CacheIndex) -> None:
        tmp = self._index_path.with_suffix(".json.tmp")
        tmp.write_text(index.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self._index_path)

    def resolve_job_id(self, job_id_or_audio: str | Path) -> str:
        """Resolve either a literal job_id or an audio file path to a cached job_id."""
        raw = str(job_id_or_audio)
        candidate_dir = self.job_dir(raw)
        if candidate_dir.is_dir() and (candidate_dir / "manifest.json").is_file():
            return raw

        index = self._load_index()
        if raw in index.by_audio_sha256:
            resolved = index.by_audio_sha256[raw]
            if self.job_dir(resolved).is_dir():
                return resolved

        path = Path(job_id_or_audio)
        if path.is_file():
            resolved_path = str(path.resolve())
            if resolved_path in index.by_audio_path:
                sha = index.by_audio_path[resolved_path]
                jid = index.by_audio_sha256.get(sha)
                if jid and self.job_dir(jid).is_dir():
                    return jid

            sha = compute_file_sha256(path)
            if sha in index.by_audio_sha256:
                jid = index.by_audio_sha256[sha]
                if self.job_dir(jid).is_dir():
                    return jid

            prefix = f"{sha[:12]}_"
            matches = sorted(
                (p for p in self.root.iterdir() if p.is_dir() and p.name.startswith(prefix)),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if matches:
                return matches[0].name

        raise JobNotFoundError(f"Could not find cached job for '{job_id_or_audio}'.")

    def has_complete_ir(self, job_id: str) -> bool:
        """Return True if structure.json and manifest.json indicate completed Stage 1-4 IR."""
        jdir = self.job_dir(job_id)
        if not (jdir / "manifest.json").is_file() or not (jdir / "structure.json").is_file():
            return False
        manifest = self.load_manifest(job_id)
        return manifest.status == "completed"

    def create_job_dir(self, manifest: JobManifest, audio_path: Path | None = None) -> Path:
        """Create job subdirectories, persist manifest.json, and update index.json."""
        jdir = self.job_dir(manifest.job_id)
        (jdir / "stems").mkdir(parents=True, exist_ok=True)
        (jdir / "raw_transcription").mkdir(parents=True, exist_ok=True)
        self.save_manifest(manifest)

        index = self._load_index()
        index.by_audio_sha256[manifest.audio_sha256] = manifest.job_id
        if audio_path is not None:
            index.by_audio_path[str(audio_path.resolve())] = manifest.audio_sha256
        self._save_index(index)
        return jdir

    def save_manifest(self, manifest: JobManifest) -> None:
        jdir = self.job_dir(manifest.job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        path = jdir / "manifest.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    def load_manifest(self, job_id: str) -> JobManifest:
        path = self.job_dir(job_id) / "manifest.json"
        if not path.is_file():
            raise JobNotFoundError(f"Manifest not found for job '{job_id}'.")
        return JobManifest.model_validate_json(path.read_text(encoding="utf-8"))

    def touch_job(self, job_id: str) -> None:
        manifest = self.load_manifest(job_id)
        manifest.last_accessed_ts = time.time()
        self.save_manifest(manifest)

    def save_structure(self, job_id: str, beat_grid: BeatGrid) -> Path:
        path = self.job_dir(job_id) / "structure.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(beat_grid.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_structure(self, job_id: str) -> BeatGrid:
        path = self.job_dir(job_id) / "structure.json"
        if not path.is_file():
            raise JobNotFoundError(f"structure.json not found for job '{job_id}'.")
        return BeatGrid.model_validate_json(path.read_text(encoding="utf-8"))

    def save_stem(
        self,
        job_id: str,
        track_name: TrackKind,
        audio: np.ndarray,
        sr: int,
        stem_cache_format: Literal["flac", "wav"] = "flac",
    ) -> Path:
        """Persist a stem audio array as 16-bit FLAC (default) or WAV."""
        stems_dir = self.job_dir(job_id) / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
        ext = "flac" if stem_cache_format == "flac" else "wav"
        path = stems_dir / f"{track_name}.{ext}"
        fmt = "FLAC" if stem_cache_format == "flac" else "WAV"
        sf.write(str(path), clipped, sr, subtype="PCM_16", format=fmt)
        return path

    def list_stems(self, job_id: str) -> dict[str, Path]:
        stems_dir = self.job_dir(job_id) / "stems"
        if not stems_dir.is_dir():
            return {}
        out: dict[str, Path] = {}
        for p in sorted(stems_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".flac", ".wav"}:
                out[p.stem] = p
        return out

    def load_stem(self, job_id: str, track_name: str) -> tuple[np.ndarray, int] | None:
        stems = self.list_stems(job_id)
        path = stems.get(track_name)
        if path is None or not path.is_file():
            return None
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return np.asarray(data, dtype=np.float32), int(sr)

    def save_track_ir(self, job_id: str, track_ir: TrackIR) -> Path:
        out_dir = self.job_dir(job_id) / "raw_transcription"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{track_ir.track_name}.json"
        path.write_text(track_ir.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_all_track_irs(self, job_id: str) -> dict[TrackKind, TrackIR]:
        raw_dir = self.job_dir(job_id) / "raw_transcription"
        if not raw_dir.is_dir():
            return {}
        out: dict[TrackKind, TrackIR] = {}
        for p in sorted(raw_dir.glob("*.json")):
            ir = TrackIR.model_validate_json(p.read_text(encoding="utf-8"))
            out[ir.track_name] = ir
        return out

    def save_vocal_f0(
        self,
        job_id: str,
        times_sec: np.ndarray,
        f0_hz: np.ndarray,
        voiced_prob: np.ndarray,
    ) -> Path:
        out_dir = self.job_dir(job_id) / "raw_transcription"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "vocals_f0.npz"
        np.savez_compressed(
            str(path),
            times_sec=np.asarray(times_sec, dtype=np.float32),
            f0_hz=np.asarray(f0_hz, dtype=np.float32),
            voiced_prob=np.asarray(voiced_prob, dtype=np.float32),
        )
        return path

    def get_vocal_f0_path(self, job_id: str) -> Path | None:
        """Return cached vocals_f0.npz path if present."""
        path = self.job_dir(job_id) / "raw_transcription" / "vocals_f0.npz"
        return path if path.is_file() else None

    def get_preprocessed_wav_path(self, job_id: str) -> Path | None:
        """Return cached preprocessed.wav path if present."""
        path = self.job_dir(job_id) / "preprocessed.wav"
        return path if path.is_file() else None

    def save_pianoroll(self, job_id: str, payload: PianoRollPayload) -> Path:
        path = self.job_dir(job_id) / "pianoroll.json"
        path.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_pianoroll(self, job_id: str) -> PianoRollPayload:
        path = self.job_dir(job_id) / "pianoroll.json"
        if not path.is_file():
            raise JobNotFoundError(f"pianoroll.json not found for job '{job_id}'.")
        return PianoRollPayload.model_validate_json(path.read_text(encoding="utf-8"))

    def save_artifacts(self, job_id: str, artifacts: JobArtifacts) -> Path:
        path = self.job_dir(job_id) / "artifacts.json"
        path.write_text(artifacts.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_artifacts(self, job_id: str) -> JobArtifacts:
        path = self.job_dir(job_id) / "artifacts.json"
        if not path.is_file():
            raise JobNotFoundError(f"artifacts.json not found for job '{job_id}'.")
        return JobArtifacts.model_validate_json(path.read_text(encoding="utf-8"))

    def save_report(self, job_id: str, report: TranscriptionReport) -> Path:
        path = self.job_dir(job_id) / "report.json"
        path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return path

    def get_summary(self, job_id: str) -> JobSummary:
        manifest = self.load_manifest(job_id)
        return JobSummary(
            job_id=manifest.job_id,
            source_audio_name=manifest.source_audio_name,
            audio_sha256=manifest.audio_sha256,
            preset=manifest.preset,
            license_policy=manifest.license_policy,
            status=manifest.status,
            created_at=manifest.created_at,
            cache_size_bytes=_dir_size_bytes(self.job_dir(job_id)),
        )

    def list_jobs(self) -> list[JobSummary]:
        summaries: list[JobSummary] = []
        for entry in sorted(self.root.iterdir()):
            if entry.is_dir() and (entry / "manifest.json").is_file():
                try:
                    summaries.append(self.get_summary(entry.name))
                except Exception as exc:
                    logger.warning("Skipping corrupt job entry '%s': %s", entry.name, exc)
        summaries.sort(key=lambda s: s.created_at, reverse=True)
        return summaries

    def delete_job(self, job_id: str) -> None:
        jdir = self.job_dir(job_id)
        if not jdir.exists():
            raise JobNotFoundError(f"Job '{job_id}' does not exist.")
        shutil.rmtree(jdir)
        index = self._load_index()
        index.by_audio_sha256 = {k: v for k, v in index.by_audio_sha256.items() if v != job_id}
        self._save_index(index)

    def total_size_bytes(self) -> int:
        return sum(_dir_size_bytes(p) for p in self.root.iterdir() if p.is_dir())

    def enforce_lru_limit(
        self,
        max_cache_size_gb: float,
        protected_job_id: str | None = None,
    ) -> list[str]:
        """Evict least-recently-accessed jobs until total cache size <= max_cache_size_gb."""
        limit_bytes = int(max_cache_size_gb * (1024**3))
        items: list[tuple[float, str, int]] = []
        total = 0
        for entry in self.root.iterdir():
            if not entry.is_dir() or not (entry / "manifest.json").is_file():
                continue
            size = _dir_size_bytes(entry)
            total += size
            try:
                manifest = self.load_manifest(entry.name)
                atime = manifest.last_accessed_ts
            except Exception:
                atime = entry.stat().st_mtime
            items.append((atime, entry.name, size))

        if total <= limit_bytes:
            return []

        items.sort(key=lambda x: x[0])
        evicted: list[str] = []
        for _, jid, size in items:
            if total <= limit_bytes:
                break
            if jid == protected_job_id:
                continue
            self.delete_job(jid)
            total -= size
            evicted.append(jid)
            logger.info("Evicted cached job '%s' (%d bytes) for LRU limit.", jid, size)
        return evicted

    def metadata_snapshot(self) -> dict[str, Any]:
        """Return lightweight stats for CLI/doctor inspection."""
        jobs = self.list_jobs()
        return {
            "cache_dir": str(self.root),
            "job_count": len(jobs),
            "total_size_bytes": self.total_size_bytes(),
        }
