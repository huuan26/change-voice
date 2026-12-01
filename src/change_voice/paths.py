"""Workspace directory layout, hashing, and idempotent phase state tracking."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".mkv", ".webm")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest for a file without loading it all into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest for a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest for JSON-serializable data."""
    dumped = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256_text(dumped)


@dataclass(frozen=True)
class WorkspaceLayout:
    """Top-level Google Drive / local workspace directories."""

    root: Path

    @property
    def input_dir(self) -> Path:
        return self.root / "input"

    @property
    def work_dir(self) -> Path:
        return self.root / "work"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    @property
    def voices_dir(self) -> Path:
        return self.root / "voices"

    def ensure_dirs(self) -> None:
        for d in (self.input_dir, self.work_dir, self.output_dir, self.voices_dir):
            d.mkdir(parents=True, exist_ok=True)

    def list_videos(self, only: str | None = None) -> list[Path]:
        if not self.input_dir.exists():
            return []
        videos = sorted(
            p
            for p in self.input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        if only is not None:
            videos = [p for p in videos if p.stem == only or p.name == only]
        return videos

    def video_paths(self, video_path: Path) -> VideoPaths:
        return VideoPaths(layout=self, video_path=video_path)


@dataclass(frozen=True)
class VideoPaths:
    """All intermediate and output file paths for one video stem."""

    layout: WorkspaceLayout
    video_path: Path

    @property
    def stem(self) -> str:
        return self.video_path.stem

    @property
    def work_dir(self) -> Path:
        return self.layout.work_dir / self.stem

    @property
    def clips_dir(self) -> Path:
        return self.work_dir / "clips"

    @property
    def audio_16k(self) -> Path:
        return self.work_dir / "audio_16k.wav"

    @property
    def audio_48k(self) -> Path:
        return self.work_dir / "audio_48k.wav"

    @property
    def vocals_wav(self) -> Path:
        return self.work_dir / "vocals.wav"

    @property
    def no_vocals_wav(self) -> Path:
        return self.work_dir / "no_vocals.wav"

    @property
    def words_json(self) -> Path:
        return self.work_dir / "words.json"

    @property
    def transcript_srt(self) -> Path:
        return self.work_dir / "transcript.srt"

    @property
    def tts_text_json(self) -> Path:
        return self.work_dir / "tts_text.json"

    @property
    def voice_track_wav(self) -> Path:
        return self.work_dir / "voice_track.wav"

    @property
    def mixed_wav(self) -> Path:
        return self.work_dir / "mixed.wav"

    @property
    def state_json(self) -> Path:
        return self.work_dir / "state.json"

    @property
    def output_video(self) -> Path:
        return self.layout.output_dir / f"{self.stem}.mp4"

    @property
    def output_report(self) -> Path:
        return self.layout.output_dir / f"{self.stem}.report.json"

    @property
    def output_dub_srt(self) -> Path:
        return self.layout.output_dir / f"{self.stem}.dub.srt"

    def ensure_dirs(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.layout.output_dir.mkdir(parents=True, exist_ok=True)

    def clip_path(self, index: int, clip_key: str) -> Path:
        return self.clips_dir / f"{index:04d}_{clip_key[:12]}.wav"


def load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
