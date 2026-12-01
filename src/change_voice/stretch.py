"""Pitch-preserving time-stretching via pyrubberband with ffmpeg atempo fallback."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from change_voice.media import MediaError, find_binary


def has_rubberband() -> bool:
    return shutil.which("rubberband") is not None


def _build_atempo_chain(ratio: float) -> str:
    """Build chained ffmpeg atempo filters for any positive ratio."""
    filters: list[str] = []
    remaining = ratio
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.6f}")
    return ",".join(filters)


def _stretch_ffmpeg(wav: np.ndarray, sr: int, ratio: float) -> np.ndarray:
    ffmpeg = find_binary("ffmpeg")
    if ffmpeg is None:
        raise MediaError("Neither rubberband nor ffmpeg is available on PATH for time-stretching.")

    with tempfile.TemporaryDirectory(prefix="stretch_") as tmp_dir:
        in_path = Path(tmp_dir) / "in.wav"
        out_path = Path(tmp_dir) / "out.wav"
        sf.write(str(in_path), wav, sr, subtype="FLOAT")

        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(in_path),
                "-af",
                _build_atempo_chain(ratio),
                "-c:a",
                "pcm_f32le",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise MediaError(f"ffmpeg atempo failed: {proc.stderr.strip()}")
        stretched, _ = sf.read(str(out_path), dtype="float32")
        return np.ascontiguousarray(stretched, dtype=np.float32)


def time_stretch_clip(wav: np.ndarray, sr: int, ratio: float) -> np.ndarray:
    """Speed up a mono float32 clip by `ratio` (> 1.0 means faster, shorter)."""
    if wav.size == 0 or abs(ratio - 1.0) <= 1e-3:
        return np.ascontiguousarray(wav, dtype=np.float32)

    if has_rubberband():
        import pyrubberband as pyrb

        out = pyrb.time_stretch(wav, sr, ratio)
        return np.ascontiguousarray(out, dtype=np.float32)

    return _stretch_ffmpeg(wav, sr, ratio)
