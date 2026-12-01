"""Hybrid timeline alignment: anchor start -> borrow silence -> stretch <= cap -> shift."""

from __future__ import annotations

from dataclasses import dataclass

from change_voice.config import TimingConfig
from change_voice.segment import Cue


@dataclass(frozen=True)
class Placement:
    index: int
    orig_start: float
    orig_end: float
    placed_start: float
    placed_end: float
    raw_duration: float
    ratio: float
    shift_s: float
    warn_shift: bool
    warn_ratio: bool


@dataclass(frozen=True)
class TimelinePlan:
    placements: list[Placement]
    voice_end_s: float
    stretched_count: int
    max_ratio: float
    shifted_count: int
    max_shift_s: float
    needs_review: bool


def plan_timeline(
    cues: list[Cue],
    clip_durations: list[float],
    video_duration_s: float,
    cfg: TimingConfig,
) -> TimelinePlan:
    """Compute non-overlapping clip placements on the video timeline.

    Rules per cue i:
    - Anchor at max(orig_start, cursor) where cursor = prev_end + min_gap_s.
    - Available slot extends to the next cue's original start (or video_duration_s
      for the final cue), naturally borrowing trailing silence.
    - Never slow down clips that already fit (ratio = 1.0).
    - If a clip overflows its slot, speed up by up to cfg.max_stretch; any
      remaining overflow pushes subsequent cues later and records shift warnings.
    """
    if len(cues) != len(clip_durations):
        raise ValueError("cues and clip_durations must have the same length")
    if not cues:
        return TimelinePlan(
            placements=[],
            voice_end_s=0.0,
            stretched_count=0,
            max_ratio=1.0,
            shifted_count=0,
            max_shift_s=0.0,
            needs_review=False,
        )

    placements: list[Placement] = []
    cursor = 0.0
    stretched_count = 0
    shifted_count = 0
    max_ratio = 1.0
    max_shift_s = 0.0
    needs_review = False

    for i, (cue, raw_dur) in enumerate(zip(cues, clip_durations, strict=True)):
        dur = max(0.0, float(raw_dur))
        placed_start = max(cue.start, cursor)
        shift_s = max(0.0, placed_start - cue.start)

        next_boundary = (
            cues[i + 1].start - cfg.min_gap_s
            if i + 1 < len(cues)
            else max(video_duration_s, cue.end)
        )
        slot = next_boundary - placed_start

        if dur <= 0.0 or slot <= 0.0:
            ratio = cfg.max_stretch if dur > 0.0 and slot <= 0.0 else 1.0
        elif dur <= slot:
            ratio = 1.0
        else:
            needed = dur / slot
            ratio = min(needed, cfg.max_stretch)

        effective_dur = dur / ratio if ratio > 0.0 else dur
        placed_end = placed_start + effective_dur
        cursor = placed_end + cfg.min_gap_s

        if ratio > 1.001:
            stretched_count += 1
        if shift_s > 1e-3:
            shifted_count += 1
        max_ratio = max(max_ratio, ratio)
        max_shift_s = max(max_shift_s, shift_s)

        warn_shift = shift_s > cfg.warn_shift_s
        warn_ratio = ratio > cfg.warn_ratio
        if warn_shift or warn_ratio:
            needs_review = True

        placements.append(
            Placement(
                index=cue.index,
                orig_start=cue.start,
                orig_end=cue.end,
                placed_start=round(placed_start, 4),
                placed_end=round(placed_end, 4),
                raw_duration=round(dur, 4),
                ratio=round(ratio, 4),
                shift_s=round(shift_s, 4),
                warn_shift=warn_shift,
                warn_ratio=warn_ratio,
            )
        )

    voice_end_s = max(p.placed_end for p in placements)
    return TimelinePlan(
        placements=placements,
        voice_end_s=round(voice_end_s, 4),
        stretched_count=stretched_count,
        max_ratio=round(max_ratio, 4),
        shifted_count=shifted_count,
        max_shift_s=round(max_shift_s, 4),
        needs_review=needs_review,
    )
