"""FFmpeg and FFprobe wrappers for media probing, extraction, muxing, and freeze-frame."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from change_voice.config import VideoConfig


class MediaError(RuntimeError):
    """Raised when ffmpeg or ffprobe fails or media lacks required streams."""


@dataclass(frozen=True)
class MediaInfo:
    duration_s: float
    fps: float
    width: int
    height: int
    video_codec: str
    has_audio: bool
    audio_sample_rate: int | None


def find_binary(name: str) -> str | None:
    return shutil.which(name)


def _run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise MediaError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}"
        )
    return proc.stdout


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f > 0 else 30.0
    return float(rate_str)


def probe_media(video_path: Path) -> MediaInfo:
    """Inspect video/audio stream metadata using ffprobe."""
    ffprobe = find_binary("ffprobe")
    if ffprobe is None:
        raise MediaError("ffprobe not found on PATH. Install ffmpeg first.")

    out = _run_cmd(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
    )
    data = json.loads(out)
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise MediaError(f"No video stream found in {video_path}")

    fmt_dur = data.get("format", {}).get("duration")
    v_dur = v_stream.get("duration")
    duration_s = float(fmt_dur if fmt_dur is not None else (v_dur or 0.0))
    fps = _parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1")
    sr = int(a_stream["sample_rate"]) if a_stream and a_stream.get("sample_rate") else None

    return MediaInfo(
        duration_s=duration_s,
        fps=fps,
        width=int(v_stream.get("width", 0)),
        height=int(v_stream.get("height", 0)),
        video_codec=str(v_stream.get("codec_name", "")),
        has_audio=a_stream is not None,
        audio_sample_rate=sr,
    )


def extract_audio(
    video_path: Path,
    audio_16k_path: Path,
    audio_48k_path: Path,
) -> None:
    """Extract 16 kHz mono WAV for ASR and 48 kHz stereo WAV for separation/reference."""
    ffmpeg = find_binary("ffmpeg")
    if ffmpeg is None:
        raise MediaError("ffmpeg not found on PATH. Install ffmpeg first.")

    audio_16k_path.parent.mkdir(parents=True, exist_ok=True)
    audio_48k_path.parent.mkdir(parents=True, exist_ok=True)

    _run_cmd(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(audio_16k_path),
            "-vn",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(audio_48k_path),
        ]
    )


def mux_copy_video(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
    cfg: VideoConfig,
) -> None:
    """Replace audio track while stream-copying the original video without re-encoding."""
    ffmpeg = find_binary("ffmpeg")
    if ffmpeg is None:
        raise MediaError("ffmpeg not found on PATH. Install ffmpeg first.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _run_cmd(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            cfg.audio_bitrate,
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_path),
        ]
    )


def mux_with_content_freeze(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
    freeze_at_s: float,
    freeze_duration_s: float,
    video_duration_s: float,
    cfg: VideoConfig,
) -> None:
    """Insert a freeze-frame at freeze_at_s (before outro) and mux with new audio.

    If freeze_at_s is within 0.1s of video_duration_s, simply clone the last frame.
    """
    ffmpeg = find_binary("ffmpeg")
    if ffmpeg is None:
        raise MediaError("ffmpeg not found on PATH. Install ffmpeg first.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clamped_at = max(0.1, min(freeze_at_s, video_duration_s))

    if video_duration_s - clamped_at <= 0.1:
        filter_complex = f"[0:v]tpad=stop_mode=clone:stop_duration={freeze_duration_s:.4f}[vout]"
    else:
        filter_complex = (
            f"[0:v]split=2[v1][v2];"
            f"[v1]trim=0:{clamped_at:.4f},setpts=PTS-STARTPTS,"
            f"tpad=stop_mode=clone:stop_duration={freeze_duration_s:.4f}[v1p];"
            f"[v2]trim=start={clamped_at:.4f},setpts=PTS-STARTPTS[v2p];"
            f"[v1p][v2p]concat=n=2:v=1:a=0[vout]"
        )

    _run_cmd(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            cfg.preset,
            "-crf",
            str(cfg.crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            cfg.audio_bitrate,
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
