"""Six-stage Audio-to-MIDI pipeline orchestrator."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from music2midi.cache import JobCacheStore, JobManifest, compute_file_sha256
from music2midi.config import PipelineConfig, PostProcessConfig
from music2midi.exceptions import ConfigurationError, JobCancelledError
from music2midi.registry import ModelRegistry, ResolvedPlan, compute_upstream_hash
from music2midi.schemas.events import (
    CancellationToken,
    JobArtifacts,
    ProgressEvent,
    StageName,
    TranscriptionResult,
)
from music2midi.schemas.ir import BeatGrid, TempoMode, TrackIR, TrackKind
from music2midi.schemas.report import ModelLicenseAudit, TranscriptionReport
from music2midi.stages.export import (
    build_pianoroll_payload,
    export_intermediates,
    export_midi_files,
    render_audit_audio,
    render_pianoroll_png,
    resolve_intermediates_dir,
)
from music2midi.stages.postprocess import ProcessedTrack, postprocess_ensemble
from music2midi.stages.preprocess import preprocess_audio, shift_pitch_preserve_length
from music2midi.stages.separate import BaseSeparator, StemData, separate_audio
from music2midi.stages.structure import analyze_structure, recompute_beat_grid_tempo
from music2midi.stages.transcribe import (
    BaseTranscriber,
    build_transcribers,
    transcribe_track_with_fallback,
)
from music2midi.utils.device import get_memory_profile, resolve_device
from music2midi.utils.midi import TRACK_MIDI_SPECS

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[ProgressEvent], None]


def _emit(
    callback: ProgressCallback | None,
    job_id: str,
    stage: StageName,
    progress: float,
    stage_progress: float,
    message: str,
    t0: float,
) -> None:
    if callback is None:
        return
    callback(
        ProgressEvent(
            job_id=job_id,
            stage=stage,
            progress=max(0.0, min(1.0, progress)),
            stage_progress=max(0.0, min(1.0, stage_progress)),
            message=message,
            elapsed_sec=max(0.0, time.perf_counter() - t0),
        )
    )


def _median_bpm(beat_grid: BeatGrid) -> float:
    bpms = [seg.bpm for seg in beat_grid.tempo_map]
    return float(np.median(bpms)) if bpms else 120.0


def _apply_runtime_audit_fallbacks(
    audits: list[ModelLicenseAudit],
    fallbacks: dict[str, tuple[str, str]],
    registry: ModelRegistry,
) -> list[ModelLicenseAudit]:
    """Update models_audit entries with actual fallback models triggered at runtime."""
    if not fallbacks:
        return audits
    updated: list[ModelLicenseAudit] = []
    for entry in audits:
        if entry.role not in fallbacks:
            updated.append(entry)
            continue
        eff_model_id, reason = fallbacks[entry.role]
        combined_reason = f"{entry.fallback_reason}; {reason}" if entry.fallback_reason else reason
        if eff_model_id == "spectral_fallback":
            updated.append(
                entry.model_copy(
                    update={
                        "resolved_model_id": "spectral_fallback",
                        "fallback_reason": combined_reason,
                        "code_license": "MIT",
                        "weights_license": "N/A (DSP)",
                        "commercial_safe": True,
                        "license_notes": "Lightweight HPSS/band DSP fallback separator.",
                    }
                )
            )
            continue
        try:
            spec = registry.get(eff_model_id)
        except ConfigurationError:
            updated.append(
                entry.model_copy(
                    update={
                        "resolved_model_id": eff_model_id,
                        "fallback_reason": combined_reason,
                    }
                )
            )
        else:
            updated.append(
                entry.model_copy(
                    update={
                        "resolved_model_id": spec.model_id,
                        "fallback_reason": combined_reason,
                        "code_license": spec.code_license,
                        "weights_license": spec.weights_license,
                        "commercial_safe": spec.commercial_safe,
                        "license_notes": spec.license_notes,
                    }
                )
            )
    return updated


class Pipeline:
    """Executes Stage 1-6 orchestration with IR cache reuse, progress, and cancellation."""

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        separator_override: BaseSeparator | None = None,
        transcriber_overrides: dict[TrackKind, BaseTranscriber] | None = None,
    ) -> None:
        self.registry = registry or ModelRegistry.from_default()
        self._separator_override = separator_override
        self._transcriber_overrides = transcriber_overrides or {}

    def _run_stage5_and_6(
        self,
        *,
        cache: JobCacheStore,
        job_id: str,
        manifest: JobManifest,
        beat_grid: BeatGrid,
        track_irs: dict[TrackKind, TrackIR],
        output_midi: Path,
        postprocess_config: PostProcessConfig,
        output_config: Any,
        enabled_tracks: list[str] | None,
        tempo_mode: TempoMode | None,
        render_audit: bool,
        stage_timings: dict[str, float],
        warnings: list[str],
        t0: float,
        on_progress: ProgressCallback | None,
        cancel_token: CancellationToken | None,
        recalibrate_with_stems: bool,
    ) -> TranscriptionResult:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        effective_grid = (
            recompute_beat_grid_tempo(beat_grid, tempo_mode, ppq=output_config.ppq)
            if tempo_mode is not None
            else beat_grid
        )
        stage2_grid = effective_grid
        should_export_intermediates = bool(
            output_config.export_intermediates or output_config.intermediates_dir is not None
        )

        # Stage 5: Post-processing
        _emit(on_progress, job_id, "postprocess", 0.80, 0.0, "Post-processing notes...", t0)
        t_s5 = time.perf_counter()
        target_set = set(enabled_tracks) if enabled_tracks is not None else None
        out_of_scale_map: dict[str, float] = {}

        ordered_names: list[TrackKind] = [
            tr
            for tr in ("piano", "bass", "guitar", "vocals", "other", "drums")
            if tr in track_irs and (target_set is None or tr in target_set)
        ]

        ordered_irs: list[TrackIR] = [track_irs[name] for name in ordered_names]
        stem_audios: dict[TrackKind, tuple[np.ndarray, int]] = {}
        if recalibrate_with_stems and postprocess_config.recalibrate_velocity_from_audio:
            for ir in ordered_irs:
                if ir.active and ir.notes and not ir.is_drum and ir.source_model != "transkun_v2":
                    loaded_stem = cache.load_stem(job_id, ir.track_name)
                    if loaded_stem is not None:
                        stem_audios[ir.track_name] = loaded_stem

        ensemble_res = postprocess_ensemble(
            ordered_irs=ordered_irs,
            beat_grid=effective_grid,
            config=postprocess_config,
            ppq=output_config.ppq,
            stem_audios=stem_audios,
            default_sr=manifest.sample_rate,
            capture_intermediates=should_export_intermediates,
        )
        processed_tracks: list[ProcessedTrack] = ensemble_res.tracks
        effective_grid = ensemble_res.beat_grid
        for proc in processed_tracks:
            if not proc.track_ir.is_drum and proc.notes:
                out_of_scale_map[proc.track_ir.track_name] = round(proc.out_of_scale_ratio, 4)

        stage_timings["postprocess"] = round(time.perf_counter() - t_s5, 4)
        _emit(on_progress, job_id, "postprocess", 0.90, 1.0, "Post-processing complete.", t0)

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        # Stage 6: Export MIDI, PianoRoll JSON/PNG, Audit WAV, and Report JSON
        _emit(on_progress, job_id, "export", 0.91, 0.0, "Exporting MIDI and artifacts...", t0)
        t_s6 = time.perf_counter()
        midi_path, split_midi_paths = export_midi_files(
            processed_tracks=processed_tracks,
            beat_grid=effective_grid,
            output_midi=output_midi,
            config=output_config,
            poly_bend_policy=postprocess_config.poly_bend_policy,
        )

        stem_paths = cache.list_stems(job_id)
        output_stem = output_midi.with_suffix("")
        pianoroll_json_path: Path | None = None
        pianoroll_png_path: Path | None = None

        pianoroll = build_pianoroll_payload(
            job_id=job_id,
            processed_tracks=processed_tracks,
            beat_grid=effective_grid,
            ppq=output_config.ppq,
            stem_paths=stem_paths,
        )
        # Always persist pianoroll.json inside IR cache so get_pianoroll_payload() works.
        cached_pr_path = cache.save_pianoroll(job_id, pianoroll)
        if output_config.export_pianoroll_json:
            pianoroll_json_path = output_stem.with_suffix(".pianoroll.json")
            pianoroll_json_path.parent.mkdir(parents=True, exist_ok=True)
            pianoroll_json_path.write_text(pianoroll.model_dump_json(indent=2), encoding="utf-8")
        else:
            pianoroll_json_path = cached_pr_path

        if output_config.export_pianoroll_png:
            png_target = output_stem.with_suffix(".pianoroll.png")
            pianoroll_png_path = render_pianoroll_png(pianoroll, png_target)

        audit_wav_path: Path | None = None
        ab_mix_wav_path: Path | None = None
        if render_audit or output_config.render_audit_wav:
            source_path = Path(manifest.source_audio_path) if manifest.source_audio_path else None
            audit_wav_path, ab_mix_wav_path, audit_warnings = render_audit_audio(
                midi_path=midi_path,
                source_audio_path=source_path,
                output_stem=output_stem,
                config=output_config,
                model_dir=None,
                sample_rate=manifest.sample_rate,
            )
            warnings.extend(audit_warnings)

        intermediates_out: Path | None = None
        if should_export_intermediates:
            target_dir = resolve_intermediates_dir(output_midi, output_config.intermediates_dir)
            intermediates_out = export_intermediates(
                job_id=job_id,
                output_midi=midi_path,
                intermediates_dir=target_dir,
                beat_grid=stage2_grid,
                effective_beat_grid=effective_grid,
                ordered_irs=ordered_irs,
                stem_paths=stem_paths,
                intermediate_tracks=ensemble_res.intermediate_tracks,
                ppq=output_config.ppq,
                poly_bend_policy=postprocess_config.poly_bend_policy,
                preprocessed_wav_src=cache.get_preprocessed_wav_path(job_id),
                vocal_f0_src=cache.get_vocal_f0_path(job_id),
            )

        stage_timings["export"] = round(time.perf_counter() - t_s6, 4)

        note_counts: dict[str, int] = {
            proc.track_ir.track_name: len(proc.notes) for proc in processed_tracks
        }
        report_path = output_stem.with_suffix(".report.json")
        report = TranscriptionReport(
            job_id=job_id,
            preset=manifest.preset,
            license_policy=manifest.license_policy,
            duration_sec=effective_grid.duration_sec,
            median_bpm=round(_median_bpm(effective_grid), 2),
            estimated_key=effective_grid.estimated_key,
            tuning_offset_cents=round(manifest.tuning_offset_cents, 2),
            stage_timings_sec=dict(stage_timings),
            track_note_counts=note_counts,
            models_audit=list(manifest.models_audit),
            warnings=list(warnings),
            out_of_scale_ratio=out_of_scale_map,
            theory_applied_steps=list(ensemble_res.theory_diagnostics.applied_steps),
            theory_stats=dict(ensemble_res.theory_diagnostics.stats),
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        cache.save_report(job_id, report)

        artifacts = JobArtifacts(
            job_id=job_id,
            midi_path=midi_path,
            split_midi_paths=split_midi_paths,
            stem_paths=stem_paths,
            audit_wav_path=audit_wav_path,
            ab_mix_wav_path=ab_mix_wav_path,
            pianoroll_json_path=pianoroll_json_path,
            pianoroll_png_path=pianoroll_png_path,
            report_json_path=report_path,
            intermediates_dir=intermediates_out,
        )
        cache.save_artifacts(job_id, artifacts)
        _emit(on_progress, job_id, "completed", 1.0, 1.0, "Conversion completed.", t0)

        return TranscriptionResult(job_id=job_id, artifacts=artifacts, report=report)

    def run(
        self,
        audio_path: Path,
        output_midi: Path,
        config: PipelineConfig,
        cache: JobCacheStore,
        on_progress: ProgressCallback | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> TranscriptionResult:
        """Run full 6-stage pipeline (or reuse completed Stage 1-4 IR cache on hash hit)."""
        t0 = time.perf_counter()
        resolved_plan: ResolvedPlan = self.registry.resolve_plan(config)
        audio_sha = compute_file_sha256(audio_path) if audio_path.is_file() else "missing"
        upstream_hash = compute_upstream_hash(config, resolved_plan)
        job_id = cache.build_job_id(audio_sha, upstream_hash)

        if config.cache.enabled and cache.has_complete_ir(job_id):
            logger.info("IR cache hit for job '%s'; skipping Stage 1-4.", job_id)
            manifest = cache.load_manifest(job_id)
            beat_grid = cache.load_structure(job_id)
            cached_irs = cache.load_all_track_irs(job_id)
            cache.touch_job(job_id)
            _emit(on_progress, job_id, "preprocess", 0.15, 1.0, "Loaded IR cache.", t0)
            _emit(on_progress, job_id, "structure", 0.30, 1.0, "Loaded cached beat grid.", t0)
            _emit(on_progress, job_id, "separate", 0.50, 1.0, "Loaded cached stems.", t0)
            _emit(on_progress, job_id, "transcribe", 0.78, 1.0, "Loaded cached raw notes.", t0)
            return self._run_stage5_and_6(
                cache=cache,
                job_id=job_id,
                manifest=manifest,
                beat_grid=beat_grid,
                track_irs=cached_irs,
                output_midi=output_midi,
                postprocess_config=config.postprocessing,
                output_config=config.output,
                enabled_tracks=list(config.transcription.tracks),
                tempo_mode=config.structure.tempo_mode,
                render_audit=config.output.render_audit_wav,
                stage_timings=dict(manifest.stage_timings_sec),
                warnings=list(manifest.warnings),
                t0=t0,
                on_progress=on_progress,
                cancel_token=cancel_token,
                recalibrate_with_stems=True,
            )

        device = resolve_device(config.device)
        mem_profile = get_memory_profile(device)
        stage_timings: dict[str, float] = {}
        warnings: list[str] = []

        manifest = JobManifest(
            job_id=job_id,
            audio_sha256=audio_sha,
            upstream_hash=upstream_hash,
            source_audio_name=audio_path.name,
            source_audio_path=str(audio_path.resolve()) if audio_path.exists() else None,
            preset=config.preset,
            license_policy=config.license_policy,
            status="running",
            sample_rate=config.preprocessing.target_sr,
            models_audit=resolved_plan.audits(),
            stem_cache_format=config.cache.stem_cache_format,
        )
        cache.create_job_dir(manifest, audio_path=audio_path if audio_path.exists() else None)

        try:
            # Stage 1: Preprocessing
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            _emit(on_progress, job_id, "preprocess", 0.02, 0.0, "Decoding and normalizing...", t0)
            t_s1 = time.perf_counter()
            prep = preprocess_audio(audio_path, config.preprocessing)
            warnings.extend(prep.warnings)
            stage_timings["preprocess"] = round(time.perf_counter() - t_s1, 4)

            manifest.sample_rate = prep.sample_rate
            manifest.duration_sec = prep.duration_sec
            manifest.tuning_offset_cents = prep.tuning_offset_cents
            manifest.active_start_sec = prep.active_start_sec
            manifest.active_end_sec = prep.active_end_sec
            manifest.is_silent = prep.is_silent
            cache.save_manifest(manifest)

            if config.cache.keep_preprocessed_wav:
                import soundfile as sf

                prep_wav = cache.job_dir(job_id) / "preprocessed.wav"
                sf.write(str(prep_wav), prep.stereo, prep.sample_rate, subtype="FLOAT")

            if config.output.export_intermediates or config.output.intermediates_dir is not None:
                import soundfile as sf

                target_prep = (
                    resolve_intermediates_dir(output_midi, config.output.intermediates_dir)
                    / "01_preprocess"
                    / "preprocessed.wav"
                )
                target_prep.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(target_prep), prep.stereo, prep.sample_rate, subtype="FLOAT")

            _emit(on_progress, job_id, "preprocess", 0.15, 1.0, "Preprocessing complete.", t0)

            # Stage 2: Global musical structure analysis
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            _emit(on_progress, job_id, "structure", 0.16, 0.0, "Analyzing beats & key...", t0)
            t_s2 = time.perf_counter()
            beat_model_id = resolved_plan.models["beat"].spec.model_id
            eff_struct_cfg = config.structure.model_copy(update={"beat_model": beat_model_id})
            beat_grid, s2_warnings = analyze_structure(
                mono=prep.mono,
                sr=prep.sample_rate,
                duration_sec=prep.duration_sec,
                tuning_offset_cents=prep.tuning_offset_cents,
                tuning_shifted=prep.tuning_shifted,
                config=eff_struct_cfg,
                device=device,
                ppq=config.output.ppq,
                is_silent=prep.is_silent,
            )
            warnings.extend(s2_warnings)
            cache.save_structure(job_id, beat_grid)
            stage_timings["structure"] = round(time.perf_counter() - t_s2, 4)
            _emit(on_progress, job_id, "structure", 0.30, 1.0, "Structure analysis complete.", t0)

            # Stage 3: Hierarchical stem separation
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            _emit(on_progress, job_id, "separate", 0.31, 0.0, "Separating stems...", t0)
            t_s3 = time.perf_counter()
            sep_res = separate_audio(
                stereo=prep.stereo,
                sr=prep.sample_rate,
                config=config.separation,
                tracks=list(config.transcription.tracks),
                resolved_plan=resolved_plan,
                device=device,
                is_silent=prep.is_silent,
                model_dir=config.cache.model_dir,
                cancel_token=cancel_token,
                separator_override=self._separator_override,
            )
            warnings.extend(sep_res.warnings)
            if sep_res.runtime_fallbacks:
                manifest.models_audit = _apply_runtime_audit_fallbacks(
                    manifest.models_audit,
                    sep_res.runtime_fallbacks,
                    self.registry,
                )

            for tr_name, stem_data in sep_res.stems.items():
                if stem_data.active:
                    cache.save_stem(
                        job_id,
                        tr_name,
                        stem_data.audio,
                        stem_data.sample_rate,
                        stem_cache_format=config.cache.stem_cache_format,
                    )

            stage_timings["separate"] = round(time.perf_counter() - t_s3, 4)
            _emit(on_progress, job_id, "separate", 0.50, 1.0, "Stem separation complete.", t0)

            # Stage 4: Instrument-specialized transcription
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            _emit(on_progress, job_id, "transcribe", 0.51, 0.0, "Transcribing tracks...", t0)
            t_s4 = time.perf_counter()
            track_irs: dict[TrackKind, TrackIR] = {}
            total_tracks = max(1, len(config.transcription.tracks))
            win_sec = min(config.transcription.chunk_window_sec, mem_profile.transcribe_window_sec)
            ovl_sec = min(
                config.transcription.chunk_overlap_sec,
                mem_profile.transcribe_overlap_sec,
                win_sec * 0.4,
            )

            for ti, tr_name in enumerate(config.transcription.tracks):
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()
                stem_data = (
                    sep_res.stems[tr_name]
                    if tr_name in sep_res.stems
                    else StemData(
                        track_name=tr_name,
                        audio=np.zeros((prep.stereo.shape[0], 2), dtype=np.float32),
                        sample_rate=prep.sample_rate,
                        rms_db=-120.0,
                        voiced_ratio=0.0,
                        active=False,
                    )
                )
                spec = TRACK_MIDI_SPECS[tr_name]
                resolved_tr = resolved_plan.models[f"transcribe:{tr_name}"]

                if not stem_data.active:
                    ir = TrackIR(
                        track_name=tr_name,
                        gm_program=spec.gm_program,
                        midi_channel=spec.channel,
                        is_drum=spec.is_drum,
                        active=False,
                        stem_rms_db=stem_data.rms_db,
                        voiced_ratio=stem_data.voiced_ratio,
                        source_model=resolved_tr.spec.model_id,
                    )
                    track_irs[tr_name] = ir
                    cache.save_track_ir(job_id, ir)
                    continue

                # Apply length-invariant tuning shift ONLY to transcription input (not saved stem!).
                transcribe_audio = stem_data.audio
                if prep.tuning_shifted and not spec.is_drum:
                    transcribe_audio = shift_pitch_preserve_length(
                        transcribe_audio,
                        stem_data.sample_rate,
                        -prep.tuning_offset_cents,
                    )

                if tr_name in self._transcriber_overrides:
                    primary = self._transcriber_overrides[tr_name]
                    fallback: BaseTranscriber | None = None
                else:
                    primary, fallback = build_transcribers(
                        track_name=tr_name,
                        resolved_model_id=resolved_tr.spec.model_id,
                        config=config.transcription,
                        model_dir=config.cache.model_dir,
                    )

                base_p = 0.51 + 0.27 * (float(ti) / float(total_tracks))
                span_p = 0.27 / float(total_tracks)

                def _chunk_cb(
                    cp: float, bp: float = base_p, sp: float = span_p, tn: str = tr_name
                ) -> None:
                    _emit(
                        on_progress,
                        job_id,
                        "transcribe",
                        bp + sp * cp,
                        cp,
                        f"Transcribing {tn}...",
                        t0,
                    )

                ir, vocal_f0, tr_warnings = transcribe_track_with_fallback(
                    primary=primary,
                    fallback=fallback,
                    audio=transcribe_audio,
                    sr=stem_data.sample_rate,
                    track_name=tr_name,
                    stem_rms_db=stem_data.rms_db,
                    voiced_ratio=stem_data.voiced_ratio,
                    device=device,
                    window_sec=win_sec,
                    overlap_sec=ovl_sec,
                    cancel_token=cancel_token,
                    on_chunk_progress=_chunk_cb,
                )
                warnings.extend(tr_warnings)
                if ir.fallback_used:
                    fb_reason = tr_warnings[-1] if tr_warnings else "runtime fallback"
                    manifest.models_audit = _apply_runtime_audit_fallbacks(
                        manifest.models_audit,
                        {f"transcribe:{tr_name}": (ir.source_model, fb_reason)},
                        self.registry,
                    )
                track_irs[tr_name] = ir
                cache.save_track_ir(job_id, ir)
                if tr_name == "vocals" and vocal_f0 is not None:
                    cache.save_vocal_f0(job_id, vocal_f0[0], vocal_f0[1], vocal_f0[2])

            stage_timings["transcribe"] = round(time.perf_counter() - t_s4, 4)
            _emit(on_progress, job_id, "transcribe", 0.78, 1.0, "Transcription complete.", t0)

            manifest.status = "completed"
            manifest.warnings = list(warnings)
            manifest.stage_timings_sec = dict(stage_timings)
            manifest.last_accessed_ts = time.time()
            cache.save_manifest(manifest)

            if config.cache.enabled:
                cache.enforce_lru_limit(config.cache.max_cache_size_gb, protected_job_id=job_id)

            return self._run_stage5_and_6(
                cache=cache,
                job_id=job_id,
                manifest=manifest,
                beat_grid=beat_grid,
                track_irs=track_irs,
                output_midi=output_midi,
                postprocess_config=config.postprocessing,
                output_config=config.output,
                enabled_tracks=list(config.transcription.tracks),
                tempo_mode=config.structure.tempo_mode,
                render_audit=config.output.render_audit_wav,
                stage_timings=stage_timings,
                warnings=warnings,
                t0=t0,
                on_progress=on_progress,
                cancel_token=cancel_token,
                recalibrate_with_stems=True,
            )

        except JobCancelledError:
            manifest.status = "cancelled"
            manifest.warnings = list(warnings)
            cache.save_manifest(manifest)
            _emit(on_progress, job_id, "cancelled", 0.0, 0.0, "Job cancelled.", t0)
            raise
        except Exception as exc:
            manifest.status = "failed"
            manifest.warnings = list(warnings) + [str(exc)]
            cache.save_manifest(manifest)
            _emit(on_progress, job_id, "failed", 0.0, 0.0, f"Job failed: {exc}", t0)
            raise

    def refine(
        self,
        job_id_or_audio: str | Path,
        output_midi: Path,
        cache: JobCacheStore,
        postprocess_config: PostProcessConfig | None = None,
        enabled_tracks: list[str] | None = None,
        tempo_mode: TempoMode | None = None,
        render_audit: bool = False,
        export_intermediates: bool = False,
        intermediates_dir: Path | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> TranscriptionResult:
        """Fast (< 1s) Stage 5-6 regeneration directly from cached IR without re-inference."""
        t0 = time.perf_counter()
        job_id = cache.resolve_job_id(job_id_or_audio)
        manifest = cache.load_manifest(job_id)
        beat_grid = cache.load_structure(job_id)
        track_irs = cache.load_all_track_irs(job_id)
        cache.touch_job(job_id)

        from music2midi.config import OutputConfig

        pp_cfg = postprocess_config or PostProcessConfig()
        # Skip heavy stem FLAC reload during refine unless caller requests audio recalibration;
        # raw notes already carry calibrated velocities from initial transcription.
        out_cfg = OutputConfig(
            render_audit_wav=render_audit,
            export_pianoroll_json=True,
            export_intermediates=export_intermediates or intermediates_dir is not None,
            intermediates_dir=intermediates_dir,
        )
        return self._run_stage5_and_6(
            cache=cache,
            job_id=job_id,
            manifest=manifest,
            beat_grid=beat_grid,
            track_irs=track_irs,
            output_midi=output_midi,
            postprocess_config=pp_cfg,
            output_config=out_cfg,
            enabled_tracks=enabled_tracks,
            tempo_mode=tempo_mode,
            render_audit=render_audit,
            stage_timings=dict(manifest.stage_timings_sec),
            warnings=list(manifest.warnings),
            t0=t0,
            on_progress=on_progress,
            cancel_token=None,
            recalibrate_with_stems=False,
        )
