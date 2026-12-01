"""Unit tests for the hybrid timeline alignment algorithm."""

from __future__ import annotations

from change_voice.config import TimingConfig
from change_voice.segment import Cue
from change_voice.timing import plan_timeline


def test_fits_without_stretch_or_shift() -> None:
    cues = [
        Cue(1, 0.0, 4.0, "c1"),
        Cue(2, 5.0, 9.0, "c2"),
    ]
    cfg = TimingConfig(max_stretch=1.15, min_gap_s=0.12)
    plan = plan_timeline(cues, [3.5, 3.8], video_duration_s=12.0, cfg=cfg)

    assert plan.stretched_count == 0
    assert plan.shifted_count == 0
    assert plan.max_ratio == 1.0
    assert not plan.needs_review
    assert plan.placements[0].placed_start == 0.0
    assert plan.placements[1].placed_start == 5.0


def test_borrows_trailing_silence_before_stretching() -> None:
    cues = [
        Cue(1, 0.0, 4.0, "c1"),
        Cue(2, 5.5, 9.0, "c2"),
    ]
    cfg = TimingConfig(max_stretch=1.15, min_gap_s=0.12)
    # Clip 1 is 5.0s: longer than orig 4.0s, but fits inside slot (5.5 - 0.12 = 5.38s)
    plan = plan_timeline(cues, [5.0, 3.0], video_duration_s=12.0, cfg=cfg)

    assert plan.stretched_count == 0
    assert plan.shifted_count == 0
    assert plan.placements[0].ratio == 1.0
    assert plan.placements[1].placed_start == 5.5


def test_stretches_within_cap_without_shifting_next() -> None:
    cues = [
        Cue(1, 0.0, 5.0, "c1"),
        Cue(2, 5.12, 10.0, "c2"),
    ]
    cfg = TimingConfig(max_stretch=1.15, min_gap_s=0.12, warn_ratio=1.10)
    # Slot is 5.0s; raw clip is 5.6s -> needed ratio = 1.12 <= 1.15
    plan = plan_timeline(cues, [5.6, 4.0], video_duration_s=12.0, cfg=cfg)

    assert plan.stretched_count == 1
    assert abs(plan.placements[0].ratio - 1.12) < 1e-3
    assert plan.shifted_count == 0
    assert plan.placements[0].warn_ratio is True
    assert plan.needs_review is True


def test_caps_stretch_at_1_15_and_shifts_next_cue() -> None:
    cues = [
        Cue(1, 0.0, 5.0, "c1"),
        Cue(2, 5.12, 10.0, "c2"),
    ]
    cfg = TimingConfig(max_stretch=1.15, min_gap_s=0.12, warn_shift_s=0.5)
    # Slot is 5.0s; clip is 6.5s (1.3x) -> capped at 1.15 -> dur 5.6522s -> cue 2 at 5.7722s
    plan = plan_timeline(cues, [6.5, 3.0], video_duration_s=12.0, cfg=cfg)

    assert plan.placements[0].ratio == 1.15
    expected_placed_2 = round(6.5 / 1.15 + 0.12, 4)
    assert abs(plan.placements[1].placed_start - expected_placed_2) < 1e-3
    assert plan.shifted_count == 1
    assert plan.placements[1].shift_s > 0.5
    assert plan.placements[1].warn_shift is True
    assert plan.needs_review is True
