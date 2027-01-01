"""Typer + Rich CLI entrypoint for music2midi."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.resources
import importlib.util
import json
import os
import shutil
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from music2midi.cache import JobCacheStore
from music2midi.config import (
    PipelineConfig,
    PostProcessConfig,
    TheoryConfig,
    parse_theory_steps_spec,
)
from music2midi.exceptions import Music2MidiError
from music2midi.registry import ModelRegistry, get_default_model_dir
from music2midi.schemas.events import ProgressEvent
from music2midi.schemas.ir import LicensePolicy, TempoMode
from music2midi.service import TranscriptionService
from music2midi.stages.export import resolve_soundfont_path
from music2midi.utils.audio import SUPPORTED_EXTENSIONS
from music2midi.utils.device import (
    get_onnx_providers,
    get_vram_gb,
    probe_onnx_cuda_provider,
    resolve_device,
)

app = typer.Typer(
    name="music2midi",
    help="High-accuracy multi-track Audio-to-MIDI converter.",
    no_args_is_help=True,
)
models_app = typer.Typer(help="Inspect and download models from the license registry.")
cache_app = typer.Typer(help="Manage cached IR jobs and disk usage.")
app.add_typer(models_app, name="models")
app.add_typer(cache_app, name="cache")

console = Console()


def _parse_tracks(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    return items or None


def _build_theory_overrides(
    *,
    theory_steps: str | None,
    theory_step1: bool | None,
    theory_step2: bool | None,
    theory_step3: bool | None,
) -> dict[str, bool]:
    flags: dict[str, bool] = {}
    if theory_steps is not None:
        flags.update(parse_theory_steps_spec(theory_steps))
    if theory_step1 is not None:
        flags["step1_harmony"] = theory_step1
    if theory_step2 is not None:
        flags["step2_idiom"] = theory_step2
    if theory_step3 is not None:
        flags["step3_groove"] = theory_step3
    return flags


def _build_overrides(
    *,
    quantize: float | None,
    tempo_mode: TempoMode | None,
    beat_model: str | None,
    tracks: str | None,
    render_audit: bool,
    split_tracks: bool,
    pianoroll_png: bool,
    cache_dir: Path | None,
    device: str | None,
    theory_steps: str | None = None,
    theory_step1: bool | None = None,
    theory_step2: bool | None = None,
    theory_step3: bool | None = None,
    save_intermediates: bool = False,
    intermediates_dir: Path | None = None,
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if device is not None:
        overrides["device"] = device
    if quantize is not None:
        overrides.setdefault("postprocessing", {})["quantize_strength"] = quantize
    theory_flags = _build_theory_overrides(
        theory_steps=theory_steps,
        theory_step1=theory_step1,
        theory_step2=theory_step2,
        theory_step3=theory_step3,
    )
    if theory_flags:
        overrides.setdefault("postprocessing", {})["theory"] = theory_flags
    if tempo_mode is not None:
        overrides.setdefault("structure", {})["tempo_mode"] = tempo_mode
    if beat_model is not None:
        overrides.setdefault("structure", {})["beat_model"] = beat_model
    parsed_tracks = _parse_tracks(tracks)
    if parsed_tracks is not None:
        overrides.setdefault("transcription", {})["tracks"] = parsed_tracks
    if render_audit:
        overrides.setdefault("output", {})["render_audit_wav"] = True
    if split_tracks:
        overrides.setdefault("output", {})["split_tracks"] = True
    if pianoroll_png:
        overrides.setdefault("output", {})["export_pianoroll_png"] = True
    if save_intermediates or intermediates_dir is not None:
        overrides.setdefault("output", {})["export_intermediates"] = True
    if intermediates_dir is not None:
        overrides.setdefault("output", {})["intermediates_dir"] = str(intermediates_dir)
    if cache_dir is not None:
        overrides.setdefault("cache", {})["cache_dir"] = str(cache_dir)
    return overrides


def _print_result_summary(result: Any) -> None:
    rep = result.report
    table = Table(title=f"Transcription Summary ({result.job_id})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("MIDI Output", str(result.artifacts.midi_path))
    table.add_row("Preset / Policy", f"{rep.preset} / {rep.license_policy}")
    table.add_row(
        "Duration / Tempo / Key",
        f"{rep.duration_sec:.2f}s / {rep.median_bpm:.1f} BPM / {rep.estimated_key}",
    )
    table.add_row("Tuning Offset", f"{rep.tuning_offset_cents:+.1f} cents")
    notes_str = ", ".join(f"{k}:{v}" for k, v in rep.track_note_counts.items()) or "(none)"
    table.add_row("Track Notes", notes_str)
    if rep.theory_applied_steps:
        table.add_row("Theory Steps", ", ".join(rep.theory_applied_steps))
        stats_str = ", ".join(f"{k}={v}" for k, v in rep.theory_stats.items()) or "no edits needed"
        table.add_row("Theory Refinements", stats_str)
    if result.artifacts.audit_wav_path:
        table.add_row("Audit WAV", str(result.artifacts.audit_wav_path))
    if result.artifacts.ab_mix_wav_path:
        table.add_row("A/B Mix WAV", str(result.artifacts.ab_mix_wav_path))
    if result.artifacts.intermediates_dir:
        table.add_row("Intermediates", str(result.artifacts.intermediates_dir))
    console.print(table)

    lic_table = Table(title="Models License Audit")
    lic_table.add_column("Role")
    lic_table.add_column("Model")
    lic_table.add_column("Code / Weights")
    lic_table.add_column("Safe")
    lic_table.add_column("Notes")
    for entry in rep.models_audit:
        safe_txt = "[green]yes[/green]" if entry.commercial_safe else "[yellow]no[/yellow]"
        note_txt = entry.fallback_reason or ""
        lic_table.add_row(
            entry.role,
            entry.resolved_model_id,
            f"{entry.code_license} / {entry.weights_license}",
            safe_txt,
            note_txt,
        )
    console.print(lic_table)

    for w in rep.warnings:
        console.print(f"[yellow]Warning:[/yellow] {w}")


@app.command()
def transcribe(
    audio: Annotated[Path, typer.Argument(help="Input audio file (WAV/FLAC/MP3/M4A/OGG/AAC).")],
    output: Annotated[Path, typer.Option("-o", "--output", help="Output MIDI file path.")],
    preset: Annotated[str, typer.Option("--preset", help="Preset name.")] = "balanced",
    license_policy: Annotated[
        LicensePolicy,
        typer.Option("--license-policy", help="commercial_safe | strict_commercial | all"),
    ] = "commercial_safe",
    config_file: Annotated[
        Path | None,
        typer.Option("--config", help="Optional YAML config file."),
    ] = None,
    quantize: Annotated[
        float | None,
        typer.Option("--quantize", min=0.0, max=1.0, help="Quantize strength (0.0-1.0)."),
    ] = None,
    theory_steps: Annotated[
        str | None,
        typer.Option(
            "--theory-steps",
            help="Optional music-theory steps: none | all | comma-separated 1,2,3.",
        ),
    ] = None,
    theory_step1: Annotated[
        bool | None,
        typer.Option(
            "--theory-step1/--no-theory-step1",
            help="Step 1: Hybrid harmony, local key, pitch snap & chord-boundary bleed trim.",
        ),
    ] = None,
    theory_step2: Annotated[
        bool | None,
        typer.Option(
            "--theory-step2/--no-theory-step2",
            help="Step 2: Guitar 6-string idiom, drum 4-limb limit & melodic leap smoothing.",
        ),
    ] = None,
    theory_step3: Annotated[
        bool | None,
        typer.Option(
            "--theory-step3/--no-theory-step3",
            help="Step 3: Kick x Bass sync, swing/metrical quantize & duration normalization.",
        ),
    ] = None,
    tempo_mode: Annotated[
        TempoMode | None,
        typer.Option("--tempo-mode", help="constant | piecewise | expressive"),
    ] = None,
    beat_model: Annotated[
        str | None,
        typer.Option("--beat-model", help="beat_this | librosa"),
    ] = None,
    tracks: Annotated[
        str | None,
        typer.Option("--tracks", help="Comma-separated track list."),
    ] = None,
    render_audit: Annotated[
        bool,
        typer.Option("--render-audit", help="Render FluidSynth audit and A/B WAV."),
    ] = False,
    split_tracks: Annotated[
        bool,
        typer.Option("--split-tracks", help="Also emit per-track MIDI files."),
    ] = False,
    pianoroll_png: Annotated[
        bool,
        typer.Option("--pianoroll-png", help="Also render piano-roll PNG image."),
    ] = False,
    save_intermediates: Annotated[
        bool,
        typer.Option(
            "--save-intermediates",
            help="Export stage-by-stage intermediate artifacts (audio, IR JSON, comparison MIDIs).",
        ),
    ] = False,
    intermediates_dir: Annotated[
        Path | None,
        typer.Option(
            "--intermediates-dir",
            help="Destination directory for intermediate artifacts (implies --save-intermediates).",
        ),
    ] = None,
    device: Annotated[str | None, typer.Option("--device", help="auto|cuda|mps|cpu")] = None,
    cache_dir: Annotated[Path | None, typer.Option("--cache-dir", help="IR cache path.")] = None,
) -> None:
    """Convert an audio file to a synchronized multi-track MIDI file."""
    try:
        overrides = _build_overrides(
            quantize=quantize,
            tempo_mode=tempo_mode,
            beat_model=beat_model,
            tracks=tracks,
            render_audit=render_audit,
            split_tracks=split_tracks,
            pianoroll_png=pianoroll_png,
            cache_dir=cache_dir,
            device=device,
            theory_steps=theory_steps,
            theory_step1=theory_step1,
            theory_step2=theory_step2,
            theory_step3=theory_step3,
            save_intermediates=save_intermediates,
            intermediates_dir=intermediates_dir,
        )
        cfg = (
            PipelineConfig.from_yaml(config_file, overrides=overrides)
            if config_file is not None
            else PipelineConfig.from_preset(
                preset=preset,
                license_policy=license_policy,
                overrides=overrides,
            )
        )
        svc = TranscriptionService(cache_dir=cache_dir)
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Starting...", total=100.0)

            def _cb(ev: ProgressEvent) -> None:
                progress.update(
                    task,
                    completed=ev.progress * 100.0,
                    description=f"[{ev.stage}] {ev.message}",
                )

            result = svc.transcribe(audio, output, config=cfg, on_progress=_cb)
        _print_result_summary(result)
    except Music2MidiError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def refine(
    target: Annotated[str, typer.Argument(help="Cached job_id or source audio path.")],
    output: Annotated[Path, typer.Option("-o", "--output", help="Output MIDI file path.")],
    job_id: Annotated[
        str | None,
        typer.Option("--job-id", help="Explicit job_id override."),
    ] = None,
    quantize: Annotated[
        float,
        typer.Option("--quantize", min=0.0, max=1.0, help="Quantize strength (0.0-1.0)."),
    ] = 0.5,
    quantize_grid: Annotated[
        str,
        typer.Option("--quantize-grid", help="auto | 16th | 32nd | triplet"),
    ] = "auto",
    harmonic_suppression: Annotated[
        bool,
        typer.Option("--harmonic-suppression/--no-harmonic-suppression"),
    ] = True,
    scale_snap: Annotated[str, typer.Option("--scale-snap", help="none | soft")] = "none",
    theory_steps: Annotated[
        str | None,
        typer.Option(
            "--theory-steps",
            help="Optional music-theory steps: none | all | comma-separated 1,2,3.",
        ),
    ] = None,
    theory_step1: Annotated[
        bool | None,
        typer.Option(
            "--theory-step1/--no-theory-step1",
            help="Step 1: Hybrid harmony, local key, pitch snap & chord-boundary bleed trim.",
        ),
    ] = None,
    theory_step2: Annotated[
        bool | None,
        typer.Option(
            "--theory-step2/--no-theory-step2",
            help="Step 2: Guitar 6-string idiom, drum 4-limb limit & melodic leap smoothing.",
        ),
    ] = None,
    theory_step3: Annotated[
        bool | None,
        typer.Option(
            "--theory-step3/--no-theory-step3",
            help="Step 3: Kick x Bass sync, swing/metrical quantize & duration normalization.",
        ),
    ] = None,
    tracks: Annotated[
        str | None,
        typer.Option("--tracks", help="Comma-separated enabled tracks."),
    ] = None,
    tempo_mode: Annotated[
        TempoMode | None,
        typer.Option("--tempo-mode", help="constant | piecewise | expressive"),
    ] = None,
    render_audit: Annotated[
        bool,
        typer.Option("--render-audit", help="Render FluidSynth audit WAV."),
    ] = False,
    save_intermediates: Annotated[
        bool,
        typer.Option(
            "--save-intermediates",
            help="Export stage-by-stage intermediate artifacts (IR JSON, stems, comparison MIDIs).",
        ),
    ] = False,
    intermediates_dir: Annotated[
        Path | None,
        typer.Option(
            "--intermediates-dir",
            help="Destination directory for intermediate artifacts (implies --save-intermediates).",
        ),
    ] = None,
    cache_dir: Annotated[Path | None, typer.Option("--cache-dir", help="IR cache path.")] = None,
) -> None:
    """Regenerate MIDI in < 1s from cached IR without re-running ML models."""
    try:
        svc = TranscriptionService(cache_dir=cache_dir)
        theory_flags = _build_theory_overrides(
            theory_steps=theory_steps,
            theory_step1=theory_step1,
            theory_step2=theory_step2,
            theory_step3=theory_step3,
        )
        pp_cfg = PostProcessConfig(
            quantize_strength=quantize,
            quantize_grid=quantize_grid,  # type: ignore[arg-type]
            harmonic_suppression=harmonic_suppression,
            scale_snap=scale_snap,  # type: ignore[arg-type]
            theory=TheoryConfig(**theory_flags),
        )
        result = svc.refine(
            job_id_or_audio=job_id or target,
            output_midi=output,
            postprocess_config=pp_cfg,
            enabled_tracks=_parse_tracks(tracks),
            tempo_mode=tempo_mode,
            render_audit=render_audit,
            export_intermediates=save_intermediates or intermediates_dir is not None,
            intermediates_dir=intermediates_dir,
        )
        _print_result_summary(result)
    except Music2MidiError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def batch(
    input_dir: Annotated[Path, typer.Argument(help="Directory containing input audio files.")],
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Output directory for MIDI files.")],
    preset: Annotated[str, typer.Option("--preset", help="Preset name.")] = "balanced",
    license_policy: Annotated[
        LicensePolicy,
        typer.Option("--license-policy", help="commercial_safe | strict_commercial | all"),
    ] = "commercial_safe",
    theory_steps: Annotated[
        str | None,
        typer.Option(
            "--theory-steps",
            help="Optional music-theory steps: none | all | comma-separated 1,2,3.",
        ),
    ] = None,
    save_intermediates: Annotated[
        bool,
        typer.Option(
            "--save-intermediates",
            help="Export stage-by-stage intermediate artifacts per file under --out-dir.",
        ),
    ] = False,
    continue_on_error: Annotated[
        bool,
        typer.Option("--continue-on-error", help="Skip failing files and continue."),
    ] = False,
    cache_dir: Annotated[Path | None, typer.Option("--cache-dir", help="IR cache path.")] = None,
) -> None:
    """Batch-convert all supported audio files inside a directory."""
    if not input_dir.is_dir():
        console.print(f"[red]Input directory not found:[/red] {input_dir}")
        raise typer.Exit(code=1)
    files = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        console.print(f"[yellow]No supported audio files found in {input_dir}.[/yellow]")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    svc = TranscriptionService(cache_dir=cache_dir)
    try:
        overrides = _build_overrides(
            quantize=None,
            tempo_mode=None,
            beat_model=None,
            tracks=None,
            render_audit=False,
            split_tracks=False,
            pianoroll_png=False,
            cache_dir=cache_dir,
            device=None,
            theory_steps=theory_steps,
            save_intermediates=save_intermediates,
        )
        cfg = PipelineConfig.from_preset(
            preset=preset,
            license_policy=license_policy,
            overrides=overrides,
        )
    except Music2MidiError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    ok = 0
    failed = 0
    for fpath in files:
        midi_out = out_dir / f"{fpath.stem}.mid"
        try:
            svc.transcribe(fpath, midi_out, config=cfg)
            console.print(f"[green]OK[/green] {fpath.name} -> {midi_out.name}")
            ok += 1
        except Exception as exc:
            failed += 1
            console.print(f"[red]FAIL[/red] {fpath.name}: {exc}")
            if not continue_on_error:
                raise typer.Exit(code=1) from exc
    console.print(f"Batch complete: {ok} succeeded, {failed} failed.")


@models_app.command("list")
def models_list() -> None:
    """List all registered models with code/weight licenses and commercial safety status."""
    reg = ModelRegistry.from_default()
    table = Table(title="music2midi Model Registry")
    table.add_column("ID", style="cyan")
    table.add_column("Role")
    table.add_column("Phase")
    table.add_column("Code License")
    table.add_column("Weights License")
    table.add_column("Commercial Safe")
    table.add_column("Fallback")
    for spec in reg.list_models():
        safe = "[green]yes[/green]" if spec.commercial_safe else "[red]no[/red]"
        table.add_row(
            spec.model_id,
            spec.role,
            str(spec.phase),
            spec.code_license,
            spec.weights_license,
            safe,
            spec.fallback_model_id or "-",
        )
    console.print(table)


@models_app.command("download")
def models_download(
    preset: Annotated[str, typer.Option("--preset", help="Preset name.")] = "balanced",
    license_policy: Annotated[
        LicensePolicy,
        typer.Option("--license-policy", help="commercial_safe | strict_commercial | all"),
    ] = "commercial_safe",
    model_dir: Annotated[
        Path | None,
        typer.Option("--model-dir", help="Destination model cache directory."),
    ] = None,
) -> None:
    """Pre-download verified weights for a preset respecting license policy."""
    reg = ModelRegistry.from_default()
    cfg = PipelineConfig.from_preset(preset=preset, license_policy=license_policy)
    plan = reg.resolve_plan(cfg)
    seen: set[str] = set()
    for resolved in plan.models.values():
        mid = resolved.spec.model_id
        if mid in seen:
            continue
        seen.add(mid)
        try:
            dest = reg.download_weights(mid, license_policy=license_policy, model_dir=model_dir)
            if dest is not None:
                console.print(f"[green]Downloaded[/green] {mid} -> {dest}")
            else:
                console.print(f"[dim]Skipped[/dim] {mid} (managed by package or DSP)")
        except Music2MidiError as exc:
            console.print(f"[red]Failed[/red] {mid}: {exc}")
            raise typer.Exit(code=1) from exc


@cache_app.command("list")
def cache_list(
    cache_dir: Annotated[Path | None, typer.Option("--cache-dir", help="IR cache path.")] = None,
) -> None:
    """List cached jobs and disk consumption."""
    store = JobCacheStore(cache_dir)
    jobs = store.list_jobs()
    table = Table(title=f"IR Cache ({store.root})")
    table.add_column("Job ID", style="cyan")
    table.add_column("Audio")
    table.add_column("Preset")
    table.add_column("Policy")
    table.add_column("Status")
    table.add_column("Size (MB)", justify="right")
    for j in jobs:
        table.add_row(
            j.job_id,
            j.source_audio_name,
            j.preset,
            j.license_policy,
            j.status,
            f"{j.cache_size_bytes / (1024 * 1024):.2f}",
        )
    console.print(table)
    total_mb = store.total_size_bytes() / (1024 * 1024)
    console.print(f"Total jobs: {len(jobs)} | Total size: {total_mb:.2f} MB")


@cache_app.command("clean")
def cache_clean(
    max_gb: Annotated[
        float | None,
        typer.Option("--max-gb", help="Evict LRU jobs until cache <= max_gb GB."),
    ] = None,
    all_jobs: Annotated[
        bool,
        typer.Option("--all", help="Delete all cached jobs."),
    ] = False,
    cache_dir: Annotated[Path | None, typer.Option("--cache-dir", help="IR cache path.")] = None,
) -> None:
    """Clean IR cache either by LRU target size or full wipe."""
    store = JobCacheStore(cache_dir)
    if all_jobs:
        jobs = store.list_jobs()
        for j in jobs:
            store.delete_job(j.job_id)
        console.print(f"Deleted {len(jobs)} cached jobs.")
        return
    target = max_gb if max_gb is not None else 0.0
    evicted = store.enforce_lru_limit(target)
    console.print(f"Evicted {len(evicted)} cached job(s).")


def _json_contains_filename(obj: Any, filename: str) -> bool:
    if isinstance(obj, str):
        return obj == filename
    if isinstance(obj, dict):
        return any(
            _json_contains_filename(k, filename) or _json_contains_filename(v, filename)
            for k, v in obj.items()
        )
    if isinstance(obj, list):
        return any(_json_contains_filename(item, filename) for item in obj)
    return False


def _check_audio_separator_model_support(
    filename: str = "BS-Roformer-SW.ckpt",
) -> tuple[str, bool | None]:
    """Return (version, supports_model_or_none) without hitting the network when possible."""
    version = "unknown"
    try:
        version = importlib.metadata.version("audio-separator")
    except Exception:
        try:
            mod = importlib.import_module("audio_separator")
            version = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            pass

    try:
        models_res = importlib.resources.files("audio_separator").joinpath("models.json")
        if models_res.is_file():
            data = json.loads(models_res.read_text(encoding="utf-8"))
            return version, _json_contains_filename(data, filename)
    except Exception:
        pass

    try:
        sep_mod = importlib.import_module("audio_separator.separator")
        model_dir = str(get_default_model_dir())
        try:
            sep = sep_mod.Separator(model_file_dir=model_dir, info_only=True)
        except TypeError:
            sep = sep_mod.Separator(model_file_dir=model_dir)
        supported = sep.list_supported_model_files()
        return version, _json_contains_filename(supported, filename)
    except Exception:
        return version, None


@app.command()
def doctor(
    cache_dir: Annotated[Path | None, typer.Option("--cache-dir", help="IR cache path.")] = None,
) -> None:
    """Diagnose GPU/VRAM, ONNX providers, FFmpeg, FluidSynth/SoundFont, cache, and TensorFlow."""
    table = Table(title="music2midi Environment Doctor")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Details")

    dev = resolve_device("auto")
    vram = get_vram_gb(dev)
    vram_txt = f"{vram:.1f} GB" if vram is not None else "N/A"
    table.add_row("Device / VRAM", "[green]OK[/green]", f"{dev} (VRAM: {vram_txt})")

    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        table.add_row("PyTorch / CUDA", "[dim]NOT INSTALLED[/dim]", "torch not installed")
    else:
        try:
            torch_mod = importlib.import_module("torch")
            torch_ver = getattr(torch_mod, "__version__", "unknown")
            cuda_ver = getattr(getattr(torch_mod, "version", None), "cuda", None) or "CPU only"
            cuda_avail = bool(torch_mod.cuda.is_available())
            table.add_row(
                "PyTorch / CUDA",
                "[green]OK[/green]",
                f"{torch_ver} (CUDA: {cuda_ver}, available={cuda_avail})",
            )
        except Exception as exc:
            table.add_row("PyTorch / CUDA", "[yellow]WARNING[/yellow]", f"Import failed: {exc}")

    ort_spec = importlib.util.find_spec("onnxruntime")
    if ort_spec is None:
        table.add_row("ONNX Runtime", "[yellow]MISSING[/yellow]", "onnxruntime not installed")
    else:
        try:
            ort_mod = importlib.import_module("onnxruntime")
            ort_ver = str(getattr(ort_mod, "__version__", "unknown"))
        except Exception:
            ort_ver = "unknown"
        if dev.startswith("cuda"):
            cuda_ok, cuda_detail = probe_onnx_cuda_provider()
            table.add_row(
                "ONNX Runtime",
                "[green]OK[/green]" if cuda_ok else "[yellow]WARNING[/yellow]",
                f"v{ort_ver} ({cuda_detail})",
            )
        else:
            providers = get_onnx_providers(dev)
            table.add_row(
                "ONNX Runtime",
                "[green]OK[/green]",
                f"v{ort_ver} ({', '.join(providers)})",
            )

    sep_spec = importlib.util.find_spec("audio_separator")
    if sep_spec is None:
        table.add_row(
            "audio-separator",
            "[dim]NOT INSTALLED[/dim]",
            "Not installed (HTDemucs fallback active)",
        )
    else:
        sep_ver, supports_bs = _check_audio_separator_model_support("BS-Roformer-SW.ckpt")
        if supports_bs is True:
            table.add_row(
                "audio-separator",
                "[green]OK[/green]",
                f"v{sep_ver} (BS-Roformer-SW.ckpt supported)",
            )
        elif supports_bs is False:
            table.add_row(
                "audio-separator",
                "[yellow]WARNING[/yellow]",
                f"v{sep_ver} (BS-Roformer-SW.ckpt unsupported; will fall back to htdemucs_6s)",
            )
        else:
            table.add_row(
                "audio-separator",
                "[green]INSTALLED[/green]",
                f"v{sep_ver} (BS-Roformer-SW.ckpt check unavailable)",
            )

    tf_spec = importlib.util.find_spec("tensorflow")
    table.add_row(
        "TensorFlow Check",
        "[green]CLEAN[/green]" if tf_spec is None else "[yellow]DETECTED[/yellow]",
        "Not installed (expected)" if tf_spec is None else "tensorflow is present in env",
    )

    ffmpeg_path = shutil.which("ffmpeg")
    table.add_row(
        "FFmpeg",
        "[green]OK[/green]" if ffmpeg_path else "[yellow]MISSING[/yellow]",
        ffmpeg_path or "Not found on PATH",
    )

    fs_path = shutil.which("fluidsynth")
    table.add_row(
        "FluidSynth",
        "[green]OK[/green]" if fs_path else "[yellow]OPTIONAL[/yellow]",
        fs_path or "Not found (needed only for --render-audit)",
    )

    sf_path = resolve_soundfont_path()
    table.add_row(
        "SoundFont (.sf2)",
        "[green]OK[/green]" if sf_path else "[yellow]OPTIONAL[/yellow]",
        str(sf_path) if sf_path else "Not found",
    )

    for pkg in ("demucs", "beat_this", "transkun", "matplotlib"):
        present = importlib.util.find_spec(pkg) is not None
        table.add_row(
            f"Optional: {pkg}",
            "[green]INSTALLED[/green]" if present else "[dim]NOT INSTALLED[/dim]",
            "Available" if present else "Fallback active",
        )

    store = JobCacheStore(cache_dir)
    model_dir = get_default_model_dir()
    table.add_row("IR Cache Dir", "[green]OK[/green]", str(store.root))
    table.add_row("Model Cache Dir", "[green]OK[/green]", str(model_dir))
    for env_key in ("MUSIC2MIDI_CACHE_DIR", "MUSIC2MIDI_MODEL_DIR", "TORCH_HOME"):
        raw_val = os.environ.get(env_key)
        table.add_row(
            f"Env: {env_key}",
            "[green]SET[/green]" if raw_val else "[dim]UNSET[/dim]",
            raw_val or "(unset)",
        )
    console.print(table)


if __name__ == "__main__":
    app()
