"""Typer CLI entry point for change-voice."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from change_voice.config import PipelineConfig, load_config
from change_voice.media import find_binary
from change_voice.paths import WorkspaceLayout
from change_voice.pipeline import run_batch
from change_voice.report import VideoReport
from change_voice.stretch import has_rubberband
from change_voice.synth import Synthesizer

app = typer.Typer(
    name="change-voice",
    help="Batch video voice replacement pipeline powered by VieNeu-TTS v3 Turbo.",
    add_completion=False,
)
console = Console()


def _load_cfg_with_overrides(
    config_path: Path | None,
    device: str,
    keep_bg: bool | None = None,
    voice: str | None = None,
    ref_audio: str | None = None,
) -> PipelineConfig:
    cfg = load_config(config_path)
    cfg.device = device
    if keep_bg is not None:
        cfg.keep_bg = keep_bg
    if voice is not None:
        cfg.tts.voice = voice
    if ref_audio is not None:
        cfg.tts.ref_audio = ref_audio
    return cfg


def _print_summary(reports: list[VideoReport]) -> None:
    if not reports:
        console.print("No videos found in input directory.")
        return

    table = Table(title="change-voice summary")
    table.add_column("stem")
    table.add_column("status")
    table.add_column("cues", justify="right")
    table.add_column("stretched", justify="right")
    table.add_column("max_ratio", justify="right")
    table.add_column("max_shift_s", justify="right")
    table.add_column("freeze_s", justify="right")
    table.add_column("note")

    for r in reports:
        status_label = f"{r.status} (cached)" if r.skipped else r.status
        note = r.error or ""
        table.add_row(
            r.stem,
            status_label,
            str(r.n_cues),
            str(r.stretched),
            f"{r.max_ratio:.2f}",
            f"{r.max_shift_s:.2f}",
            f"{r.freeze_s:.2f}",
            note,
        )
    console.print(table)


@app.command()
def check() -> None:
    """Check external binaries, CUDA availability, and Python dependencies."""
    table = Table(title="Environment Check")
    table.add_column("Component")
    table.add_column("Status")
    table.add_column("Details")

    ffmpeg_path = find_binary("ffmpeg")
    ffprobe_path = find_binary("ffprobe")
    table.add_row("ffmpeg", "OK" if ffmpeg_path else "MISSING", ffmpeg_path or "Install ffmpeg")
    table.add_row("ffprobe", "OK" if ffprobe_path else "MISSING", ffprobe_path or "Install ffmpeg")
    table.add_row(
        "rubberband",
        "OK" if has_rubberband() else "FALLBACK",
        "pyrubberband active" if has_rubberband() else "Will fall back to ffmpeg atempo",
    )

    cuda_info = "CPU only"
    try:
        import ctranslate2

        cnt = ctranslate2.get_cuda_device_count()
        if cnt > 0:
            cuda_info = f"{cnt} CUDA device(s) detected via ctranslate2"
    except Exception:  # noqa: BLE001
        pass
    table.add_row("CUDA (ASR)", "OK" if "CUDA" in cuda_info else "CPU", cuda_info)

    torch_cuda = "Not installed (ONNX CPU mode)"
    try:
        import torch

        torch_cuda = (
            f"torch {torch.__version__} CUDA ({torch.cuda.get_device_name(0)})"
            if torch.cuda.is_available()
            else f"torch {torch.__version__} (CPU)"
        )
    except ImportError:
        pass
    table.add_row("PyTorch (TTS/Demucs)", "OK" if "CUDA" in torch_cuda else "CPU", torch_cuda)

    try:
        import vieneu

        table.add_row("vieneu", "OK", str(getattr(vieneu, "__file__", "installed")))
    except ImportError as exc:
        table.add_row("vieneu", "MISSING", str(exc))

    try:
        import demucs  # noqa: F401

        table.add_row("demucs (--keep-bg)", "OK", "Installed")
    except ImportError:
        table.add_row("demucs (--keep-bg)", "OPTIONAL", "Install with extra \\[bg] if needed")

    console.print(table)


@app.command()
def voices(
    config: Annotated[Path | None, typer.Option("--config", help="Optional YAML config")] = None,
    device: Annotated[str, typer.Option("--device", help="auto|cuda|cpu")] = "cpu",
) -> None:
    """List built-in preset voices in VieNeu-TTS v3 Turbo."""
    cfg = _load_cfg_with_overrides(config, device=device)
    synth = Synthesizer(cfg.tts, device=cfg.device)
    try:
        preset_list = synth.list_preset_voices()
    finally:
        synth.close()

    table = Table(title=f"VieNeu-TTS v3 Turbo Preset Voices ({len(preset_list)})")
    table.add_column("ID")
    table.add_column("Description")
    for label, voice_id in preset_list:
        table.add_row(str(voice_id), str(label))
    console.print(table)


@app.command()
def transcribe(
    root: Annotated[
        Path, typer.Option("--root", help="Workspace root containing input/work/output")
    ],
    keep_bg: Annotated[
        bool, typer.Option("--keep-bg", help="Separate background with Demucs")
    ] = False,
    only: Annotated[str | None, typer.Option("--only", help="Process only one video stem")] = None,
    force: Annotated[bool, typer.Option("--force", help="Ignore cached transcription")] = False,
    config: Annotated[Path | None, typer.Option("--config", help="Custom YAML config path")] = None,
    device: Annotated[str, typer.Option("--device", help="auto|cuda|cpu")] = "auto",
) -> None:
    """Phase 1: extract audio and generate editable work/<stem>/transcript.srt files."""
    cfg = _load_cfg_with_overrides(config, device=device, keep_bg=keep_bg)
    reports = run_batch(WorkspaceLayout(root), cfg, mode="transcribe", only=only, force=force)
    _print_summary(reports)


@app.command()
def dub(
    root: Annotated[
        Path, typer.Option("--root", help="Workspace root containing input/work/output")
    ],
    voice: Annotated[str | None, typer.Option("--voice", help="Preset voice name")] = None,
    ref_audio: Annotated[
        str | None, typer.Option("--ref-audio", help="Reference WAV for cloning")
    ] = None,
    keep_bg: Annotated[
        bool, typer.Option("--keep-bg", help="Mix preserved background audio")
    ] = False,
    only: Annotated[str | None, typer.Option("--only", help="Process only one video stem")] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Re-synthesize and overwrite outputs")
    ] = False,
    config: Annotated[Path | None, typer.Option("--config", help="Custom YAML config path")] = None,
    device: Annotated[str, typer.Option("--device", help="auto|cuda|cpu")] = "auto",
) -> None:
    """Phase 2: synthesize voices from transcript.srt, align timing, mix, and mux videos."""
    cfg = _load_cfg_with_overrides(
        config, device=device, keep_bg=keep_bg, voice=voice, ref_audio=ref_audio
    )
    reports = run_batch(WorkspaceLayout(root), cfg, mode="dub", only=only, force=force)
    _print_summary(reports)


@app.command()
def run(
    root: Annotated[
        Path, typer.Option("--root", help="Workspace root containing input/work/output")
    ],
    voice: Annotated[str | None, typer.Option("--voice", help="Preset voice name")] = None,
    ref_audio: Annotated[
        str | None, typer.Option("--ref-audio", help="Reference WAV for cloning")
    ] = None,
    keep_bg: Annotated[
        bool, typer.Option("--keep-bg", help="Preserve background audio via Demucs")
    ] = False,
    only: Annotated[str | None, typer.Option("--only", help="Process only one video stem")] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Re-run all stages ignoring cache")
    ] = False,
    config: Annotated[Path | None, typer.Option("--config", help="Custom YAML config path")] = None,
    device: Annotated[str, typer.Option("--device", help="auto|cuda|cpu")] = "auto",
) -> None:
    """Single-phase command: transcribe and dub all videos in input/."""
    cfg = _load_cfg_with_overrides(
        config, device=device, keep_bg=keep_bg, voice=voice, ref_audio=ref_audio
    )
    reports = run_batch(WorkspaceLayout(root), cfg, mode="run", only=only, force=force)
    _print_summary(reports)


if __name__ == "__main__":
    app()
