"""Stage 3: Hierarchical source separation and active stem gating."""

from __future__ import annotations

import importlib
import logging
import shutil
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from music2midi.config import SeparationConfig
from music2midi.exceptions import JobCancelledError
from music2midi.registry import ResolvedPlan
from music2midi.schemas.events import CancellationToken
from music2midi.schemas.ir import TrackKind
from music2midi.utils.audio import (
    bandpass_filter,
    frame_voiced_ratio,
    lowpass_filter,
    resample_audio,
    rms_db,
)
from music2midi.utils.device import get_memory_profile, gpu_stage_scope

logger = logging.getLogger(__name__)


@dataclass
class StemData:
    """Separated stem audio and activity metrics."""

    track_name: TrackKind
    audio: np.ndarray  # shape (N, 2) float32, original pitch, t=0.0s aligned
    sample_rate: int
    rms_db: float
    voiced_ratio: float
    active: bool


@dataclass
class SeparationResult:
    """Output of Stage 3 separation."""

    stems: dict[TrackKind, StemData]
    warnings: list[str] = field(default_factory=list)


def _match_length(audio: np.ndarray, target_len: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    if arr.shape[0] > target_len:
        return arr[:target_len]
    if arr.shape[0] < target_len:
        pad_rows = target_len - arr.shape[0]
        return np.pad(arr, ((0, pad_rows), (0, 0)), mode="constant")
    return arr


def evaluate_stem_activity(
    audio: np.ndarray,
    sr: int,
    min_rms_db: float = -45.0,
    min_voiced_ratio: float = 0.01,
) -> tuple[bool, float, float]:
    """Return (active, overall_rms_db, voiced_ratio) using spec Section 3 Stage 3 rule."""
    level_db = rms_db(audio)
    voiced = frame_voiced_ratio(audio, sr, frame_ms=50.0, threshold_db=-50.0)
    active = not (level_db < min_rms_db and voiced < min_voiced_ratio)
    return active, level_db, voiced


class BaseSeparator(ABC):
    """Abstract interface for stem separation backends."""

    @abstractmethod
    def separate(
        self,
        stereo: np.ndarray,
        sr: int,
        model_id: str,
        device: str,
    ) -> dict[TrackKind, np.ndarray]:
        """Separate (N, 2) float32 stereo into track-keyed (N, 2) stems."""

    def dereverb(
        self,
        stereo: np.ndarray,
        sr: int,
        device: str,
    ) -> np.ndarray:
        """Optionally apply de-reverb; default is identity bypass."""
        return stereo


class HTDemucsSeparator(BaseSeparator):
    """Commercial-safe Meta HTDemucs separator (htdemucs, htdemucs_ft, htdemucs_6s)."""

    def separate(
        self,
        stereo: np.ndarray,
        sr: int,
        model_id: str,
        device: str,
    ) -> dict[TrackKind, np.ndarray]:
        torch = importlib.import_module("torch")
        demucs_apply = importlib.import_module("demucs.apply")
        demucs_pretrained = importlib.import_module("demucs.pretrained")

        profile = get_memory_profile(device)
        target_len = stereo.shape[0]
        with gpu_stage_scope(device):
            model = demucs_pretrained.get_model(model_id)
            model.to(device)
            model.eval()
            model_sr = int(getattr(model, "samplerate", 44100))
            audio_in = resample_audio(stereo, sr, model_sr) if sr != model_sr else stereo
            wav = torch.from_numpy(audio_in.T.copy()).float().unsqueeze(0).to(device)

            max_seg = getattr(model, "segment", None)
            segment = profile.demucs_segment_sec
            if segment is not None and max_seg is not None:
                segment = min(float(segment), float(max_seg))

            with torch.inference_mode():
                sources = demucs_apply.apply_model(
                    model,
                    wav,
                    shifts=1,
                    split=True,
                    overlap=0.25,
                    progress=False,
                    segment=segment,
                )[0]

            sources_np = sources.detach().cpu().numpy()
            source_names = list(model.sources)
            out: dict[TrackKind, np.ndarray] = {}
            for idx, name in enumerate(source_names):
                if name in ("vocals", "drums", "bass", "piano", "guitar", "other"):
                    stem = sources_np[idx].T.astype(np.float32)
                    if model_sr != sr:
                        stem = resample_audio(stem, model_sr, sr)
                    out[name] = _match_length(stem, target_len)  # type: ignore[index]
            del model, wav, sources
            return out


class AudioSeparatorAdapter(BaseSeparator):
    """Research/all-policy adapter backed by python-audio-separator (RoFormer / De-Reverb)."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir

    @staticmethod
    def _filename_for_model(model_id: str) -> str:
        mapping = {
            "bs_roformer_6s": "BS-Roformer-SW.ckpt",
            "mel_band_roformer": "vocals_mel_band_roformer.ckpt",
            "uvr_dereverb": "UVR-DeEcho-DeReverb.pth",
        }
        return mapping.get(model_id, model_id)

    def _run_audio_separator(
        self,
        stereo: np.ndarray,
        sr: int,
        filename: str,
    ) -> dict[str, np.ndarray]:
        sep_mod = importlib.import_module("audio_separator.separator")
        target_len = stereo.shape[0]
        with tempfile.TemporaryDirectory(prefix="m2m_sep_") as tmp:
            tmp_path = Path(tmp)
            in_wav = tmp_path / "input.wav"
            out_dir = tmp_path / "out"
            out_dir.mkdir()
            sf.write(str(in_wav), stereo, sr, subtype="FLOAT")

            kwargs: dict[str, object] = {
                "output_dir": str(out_dir),
                "output_format": "WAV",
            }
            if self._model_dir is not None:
                kwargs["model_file_dir"] = str(self._model_dir)
            separator = sep_mod.Separator(**kwargs)
            separator.load_model(model_filename=filename)
            output_files = separator.separate(str(in_wav))

            stems: dict[str, np.ndarray] = {}
            for rel_or_abs in output_files:
                fpath = Path(rel_or_abs)
                if not fpath.is_absolute():
                    fpath = out_dir / fpath
                if not fpath.is_file():
                    continue
                data, file_sr = sf.read(str(fpath), dtype="float32", always_2d=True)
                if int(file_sr) != sr:
                    data = resample_audio(data, int(file_sr), sr)
                stems[fpath.stem.lower()] = _match_length(data, target_len)
            return stems

    def separate(
        self,
        stereo: np.ndarray,
        sr: int,
        model_id: str,
        device: str,
    ) -> dict[TrackKind, np.ndarray]:
        with gpu_stage_scope(device):
            raw = self._run_audio_separator(stereo, sr, self._filename_for_model(model_id))
        out: dict[TrackKind, np.ndarray] = {}
        for label, audio in raw.items():
            for track in ("vocals", "drums", "bass", "piano", "guitar", "other"):
                if f"({track})" in label or label.endswith(f"_{track}") or label == track:
                    out[track] = audio  # type: ignore[index]
                    break
        if model_id == "mel_band_roformer" and "vocals" in out and "other" not in out:
            out["other"] = (stereo - out["vocals"]).astype(np.float32)
        return out

    def dereverb(self, stereo: np.ndarray, sr: int, device: str) -> np.ndarray:
        with gpu_stage_scope(device):
            raw = self._run_audio_separator(stereo, sr, self._filename_for_model("uvr_dereverb"))
        for label, audio in raw.items():
            if "no reverb" in label or "noreverb" in label or "dry" in label:
                return audio
        return stereo


class SpectralFallbackSeparator(BaseSeparator):
    """Lightweight HPSS/band DSP fallback when deep separation packages are absent."""

    def separate(
        self,
        stereo: np.ndarray,
        sr: int,
        model_id: str,
        device: str,
    ) -> dict[TrackKind, np.ndarray]:
        target_len = stereo.shape[0]
        mono = np.mean(stereo, axis=1, dtype=np.float32)
        if mono.size < 2048:
            zeros = np.zeros((target_len, 2), dtype=np.float32)
            base: dict[TrackKind, np.ndarray] = {
                "vocals": zeros.copy(),
                "drums": zeros.copy(),
                "bass": zeros.copy(),
                "other": stereo.astype(np.float32, copy=True),
            }
            if "6s" in model_id:
                base["piano"] = zeros.copy()
                base["guitar"] = zeros.copy()
            return base

        y_harm, y_perc = librosa.effects.hpss(mono, margin=1.5)
        bass_1d = lowpass_filter(y_harm, sr, cutoff_hz=260.0, order=4)
        mid_harm = np.clip(y_harm - bass_1d, -1.0, 1.0)
        voc_1d = bandpass_filter(mid_harm, sr, low_hz=260.0, high_hz=3800.0, order=3)
        other_1d = (mid_harm - voc_1d).astype(np.float32)

        def _to_st(x: np.ndarray) -> np.ndarray:
            return _match_length(np.stack([x, x], axis=1).astype(np.float32), target_len)

        out: dict[TrackKind, np.ndarray] = {
            "drums": _to_st(y_perc),
            "bass": _to_st(bass_1d),
            "vocals": _to_st(voc_1d),
            "other": _to_st(other_1d),
        }
        if "6s" in model_id:
            zeros = np.zeros((target_len, 2), dtype=np.float32)
            out["piano"] = zeros.copy()
            out["guitar"] = zeros.copy()
        return out


def _is_roformer_model(model_id: str) -> bool:
    return model_id in ("bs_roformer_6s", "mel_band_roformer")


def _select_separator(
    model_id: str,
    model_dir: Path | None,
    custom_separator: BaseSeparator | None = None,
) -> tuple[BaseSeparator, str, list[str]]:
    if custom_separator is not None:
        return custom_separator, model_id, []
    warnings: list[str] = []
    if _is_roformer_model(model_id):
        try:
            importlib.import_module("audio_separator.separator")
            return AudioSeparatorAdapter(model_dir=model_dir), model_id, warnings
        except Exception as exc:
            logger.warning(
                "audio-separator unavailable for '%s' (%s); falling back to htdemucs_6s.",
                model_id,
                exc,
            )
            fallback_id = "htdemucs_ft" if model_id == "mel_band_roformer" else "htdemucs_6s"
            warnings.append(
                f"audio-separator unavailable for '{model_id}'; fell back to '{fallback_id}'."
            )
            model_id = fallback_id

    try:
        importlib.import_module("demucs.apply")
        importlib.import_module("demucs.pretrained")
        return HTDemucsSeparator(), model_id, warnings
    except Exception as exc:
        logger.warning(
            "demucs unavailable for '%s' (%s); using DSP spectral fallback separator.",
            model_id,
            exc,
        )
        warnings.append(
            f"demucs package unavailable for '{model_id}'; used lightweight HPSS/band fallback."
        )
        return SpectralFallbackSeparator(), model_id, warnings


def _empty_stereo(length: int) -> np.ndarray:
    return np.zeros((length, 2), dtype=np.float32)


def separate_audio(
    stereo: np.ndarray,
    sr: int,
    config: SeparationConfig,
    tracks: list[TrackKind],
    resolved_plan: ResolvedPlan,
    device: str = "cpu",
    is_silent: bool = False,
    model_dir: Path | None = None,
    cancel_token: CancellationToken | None = None,
    separator_override: BaseSeparator | None = None,
) -> SeparationResult:
    """Execute Stage 3 hierarchical separation and active stem gating."""
    warnings: list[str] = []
    target_len = stereo.shape[0]

    if cancel_token is not None:
        cancel_token.raise_if_cancelled()

    if is_silent:
        stems_silent: dict[TrackKind, StemData] = {}
        for tr in tracks:
            stems_silent[tr] = StemData(
                track_name=tr,
                audio=_empty_stereo(target_len),
                sample_rate=sr,
                rms_db=-120.0,
                voiced_ratio=0.0,
                active=False,
            )
        return SeparationResult(stems=stems_silent, warnings=warnings)

    # Solo preset bypass: route full input stereo directly to target track.
    if not config.enabled:
        stems_solo: dict[TrackKind, StemData] = {}
        for tr in tracks:
            active, level_db, voiced = evaluate_stem_activity(
                stereo,
                sr,
                min_rms_db=config.min_stem_rms_db,
                min_voiced_ratio=config.min_voiced_ratio,
            )
            stems_solo[tr] = StemData(
                track_name=tr,
                audio=stereo.astype(np.float32, copy=True),
                sample_rate=sr,
                rms_db=level_db,
                voiced_ratio=voiced,
                active=active,
            )
        return SeparationResult(stems=stems_solo, warnings=warnings)

    resolved_stem_id = resolved_plan.models["separation"].spec.model_id
    # Never allow RoFormer model unless license_policy explicitly resolved it (all).
    if _is_roformer_model(resolved_stem_id) and resolved_plan.license_policy != "all":
        resolved_stem_id = "htdemucs_6s"

    raw_stems: dict[TrackKind, np.ndarray] = {}

    if config.cascade_vocal_first and "separation_vocal_first" in resolved_plan.models:
        vocal_model_id = resolved_plan.models["separation_vocal_first"].spec.model_id
        if _is_roformer_model(vocal_model_id) and resolved_plan.license_policy != "all":
            vocal_model_id = "htdemucs_ft"

        sep1, eff_vocal_id, w1 = _select_separator(vocal_model_id, model_dir, separator_override)
        warnings.extend(w1)
        try:
            with gpu_stage_scope(device):
                pass1 = sep1.separate(stereo, sr, eff_vocal_id, device)
        except JobCancelledError:
            raise
        except Exception as exc:
            logger.warning("Pass 1 separation '%s' failed (%s); falling back.", eff_vocal_id, exc)
            warnings.append(f"Pass 1 separation '{eff_vocal_id}' failed; used fallback separator.")
            pass1 = SpectralFallbackSeparator().separate(stereo, sr, eff_vocal_id, device)

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        pass1_vocals = pass1.get("vocals", _empty_stereo(target_len))
        instrumental = _match_length(stereo - pass1_vocals, target_len)

        sep2, eff_stem_id, w2 = _select_separator(resolved_stem_id, model_dir, separator_override)
        warnings.extend(w2)
        try:
            with gpu_stage_scope(device):
                pass2 = sep2.separate(instrumental, sr, eff_stem_id, device)
        except JobCancelledError:
            raise
        except Exception as exc:
            logger.warning("Pass 2 separation '%s' failed (%s); falling back.", eff_stem_id, exc)
            warnings.append(f"Pass 2 separation '{eff_stem_id}' failed; used fallback separator.")
            pass2 = SpectralFallbackSeparator().separate(instrumental, sr, eff_stem_id, device)

        # Discard Pass 2 residual 'vocals' stem and retain Pass 1 'vocals'.
        for k, v in pass2.items():
            if k == "vocals":
                continue
            raw_stems[k] = _match_length(v, target_len)
        raw_stems["vocals"] = _match_length(pass1_vocals, target_len)
    else:
        sep, eff_stem_id, w = _select_separator(resolved_stem_id, model_dir, separator_override)
        warnings.extend(w)
        try:
            with gpu_stage_scope(device):
                pass_out = sep.separate(stereo, sr, eff_stem_id, device)
        except JobCancelledError:
            raise
        except Exception as exc:
            logger.warning("Separation '%s' failed (%s); falling back.", eff_stem_id, exc)
            warnings.append(f"Separation '{eff_stem_id}' failed; used fallback separator.")
            pass_out = SpectralFallbackSeparator().separate(stereo, sr, eff_stem_id, device)

        for k, v in pass_out.items():
            raw_stems[k] = _match_length(v, target_len)

    # Optional De-Reverb only when resolved dereverb model is uvr_dereverb under policy='all'.
    dereverb_resolved = resolved_plan.models.get("dereverb")
    if (
        config.de_reverb_stems
        and dereverb_resolved is not None
        and dereverb_resolved.spec.model_id == "uvr_dereverb"
        and resolved_plan.license_policy == "all"
    ):
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        try:
            adapter = AudioSeparatorAdapter(model_dir=model_dir)
            for stem_key in config.de_reverb_stems:
                if stem_key in raw_stems:
                    raw_stems[stem_key] = _match_length(
                        adapter.dereverb(raw_stems[stem_key], sr, device),
                        target_len,
                    )
        except Exception as exc:
            warnings.append(f"UVR De-Reverb skipped due to error: {exc}")

    # Evaluate activity for all requested tracks.
    stems_out: dict[TrackKind, StemData] = {}
    for tr in tracks:
        audio = raw_stems.get(tr, _empty_stereo(target_len))
        active, level_db, voiced = evaluate_stem_activity(
            audio,
            sr,
            min_rms_db=config.min_stem_rms_db,
            min_voiced_ratio=config.min_voiced_ratio,
        )
        stems_out[tr] = StemData(
            track_name=tr,
            audio=audio.astype(np.float32, copy=False),
            sample_rate=sr,
            rms_db=level_db,
            voiced_ratio=voiced,
            active=active,
        )

    if stems_out and not any(s.active for s in stems_out.values()):
        warnings.append(
            "All separated stems were below activity threshold; outputting empty Track-0 MIDI."
        )

    return SeparationResult(stems=stems_out, warnings=warnings)


def check_ffmpeg_available() -> str | None:
    """Return path to ffmpeg executable if present."""
    return shutil.which("ffmpeg")
