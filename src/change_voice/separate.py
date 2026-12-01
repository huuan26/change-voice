"""Optional Demucs vocal/background separation (--keep-bg)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from change_voice.config import SeparateConfig
from change_voice.media import MediaError


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def separate_stems(
    audio_48k_path: Path,
    vocals_out: Path,
    no_vocals_out: Path,
    cfg: SeparateConfig,
    device: str = "auto",
) -> None:
    """Split audio into vocals and no_vocals using Demucs (lazy optional dependency)."""
    try:
        import demucs  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Demucs is required when --keep-bg is enabled. "
            "Install optional extra: uv pip install -e '.[bg]'"
        ) from exc

    resolved_dev = resolve_device(device)
    vocals_out.parent.mkdir(parents=True, exist_ok=True)
    no_vocals_out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="demucs_") as tmp_dir:
        cmd = [
            sys.executable,
            "-m",
            "demucs.separate",
            "-n",
            cfg.model,
            "--two-stems",
            "vocals",
            "-d",
            resolved_dev,
            "-o",
            tmp_dir,
            str(audio_48k_path),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise MediaError(f"Demucs failed ({proc.returncode}): {proc.stderr.strip()}")

        stem_dir = Path(tmp_dir) / cfg.model / audio_48k_path.stem
        src_vocals = stem_dir / "vocals.wav"
        src_no_vocals = stem_dir / "no_vocals.wav"
        if not src_vocals.exists() or not src_no_vocals.exists():
            raise MediaError(f"Demucs did not produce expected stems in {stem_dir}")

        shutil.copy2(src_vocals, vocals_out)
        shutil.copy2(src_no_vocals, no_vocals_out)
