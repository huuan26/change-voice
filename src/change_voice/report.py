"""Structured per-video JSON report and dubbed SRT generation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from change_voice.segment import Cue, write_srt
from change_voice.timing import Placement


@dataclass
class CueReport:
    i: int
    start: float
    end: float
    placed: float
    placed_end: float
    raw_dur: float
    ratio: float
    shift_s: float
    cached: bool
    retries: int
    text: str
    tts_text: str


@dataclass
class VideoReport:
    stem: str
    status: str
    voice: str
    n_cues: int = 0
    duration_in: float = 0.0
    duration_out: float = 0.0
    stretched: int = 0
    max_ratio: float = 1.0
    shifted: int = 0
    max_shift_s: float = 0.0
    freeze_s: float = 0.0
    retries: int = 0
    skipped: bool = False
    error: str | None = None
    cues: list[CueReport] = field(default_factory=list)
    timings_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_report(report: VideoReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_report(path: Path) -> VideoReport | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cues = [CueReport(**c) for c in data.get("cues", [])]
        return VideoReport(
            stem=str(data.get("stem", "")),
            status=str(data.get("status", "ok")),
            voice=str(data.get("voice", "")),
            n_cues=int(data.get("n_cues", 0)),
            duration_in=float(data.get("duration_in", 0.0)),
            duration_out=float(data.get("duration_out", 0.0)),
            stretched=int(data.get("stretched", 0)),
            max_ratio=float(data.get("max_ratio", 1.0)),
            shifted=int(data.get("shifted", 0)),
            max_shift_s=float(data.get("max_shift_s", 0.0)),
            freeze_s=float(data.get("freeze_s", 0.0)),
            retries=int(data.get("retries", 0)),
            skipped=bool(data.get("skipped", False)),
            error=data.get("error"),
            cues=cues,
            timings_s={str(k): float(v) for k, v in (data.get("timings_s") or {}).items()},
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def write_dub_srt(cues: list[Cue], placements: list[Placement], path: Path) -> None:
    dub_cues = [
        Cue(
            index=pl.index,
            start=pl.placed_start,
            end=max(pl.placed_end, pl.placed_start + 0.1),
            text=cue.text,
        )
        for cue, pl in zip(cues, placements, strict=True)
    ]
    write_srt(dub_cues, path)
