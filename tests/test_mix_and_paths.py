"""Unit tests for audio mixing, loudness normalization, and workspace paths."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

from change_voice.config import MixConfig
from change_voice.mix import assemble_voice_track, mix_tracks, normalize_loudness
from change_voice.paths import WorkspaceLayout, load_state, save_state
from change_voice.timing import Placement


def test_normalize_loudness_hits_target_lufs() -> None:
    sr = 48000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    tone = 0.05 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

    norm = normalize_loudness(tone, sr, target_lufs=-16.0, true_peak_db=-1.0)
    meter = pyln.Meter(sr)
    measured = float(meter.integrated_loudness(norm.astype(np.float64)))

    assert abs(measured - (-16.0)) <= 1.0
    assert float(np.max(np.abs(norm))) <= 10.0 ** (-1.0 / 20.0) + 1e-4


def test_assemble_and_mix_with_ducked_background(tmp_path: Path) -> None:
    sr = 48000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    clip = 0.2 * np.sin(2.0 * np.pi * 300.0 * t).astype(np.float32)
    pl = Placement(
        index=1,
        orig_start=1.0,
        orig_end=2.0,
        placed_start=1.0,
        placed_end=2.0,
        raw_duration=1.0,
        ratio=1.0,
        shift_s=0.0,
        warn_shift=False,
        warn_ratio=False,
    )
    voice = assemble_voice_track([clip], [pl], sr, min_duration_s=3.0)
    assert voice.shape[0] == sr * 3

    bg = 0.1 * np.ones((sr * 3, 2), dtype=np.float32)
    bg_path = tmp_path / "no_vocals.wav"
    sf.write(str(bg_path), bg, sr)

    mixed = mix_tracks(voice, [pl], sr, MixConfig(), no_vocals_path=bg_path)
    assert mixed.ndim == 2 and mixed.shape == (sr * 3, 2)
    # Silence region (0.2s..0.5s) should carry base background gain (-6 dB -> ~0.05)
    bg_unmasked = float(np.mean(np.abs(mixed[int(0.2 * sr) : int(0.5 * sr)])))
    assert 0.04 < bg_unmasked < 0.06


def test_workspace_layout_and_state_roundtrip(tmp_path: Path) -> None:
    layout = WorkspaceLayout(tmp_path)
    layout.ensure_dirs()
    v1 = layout.input_dir / "lesson_01.mp4"
    v2 = layout.input_dir / "lesson_02.mp4"
    v1.write_bytes(b"a")
    v2.write_bytes(b"b")
    (layout.input_dir / "notes.txt").write_text("ignore", encoding="utf-8")

    assert [p.stem for p in layout.list_videos()] == ["lesson_01", "lesson_02"]
    assert [p.stem for p in layout.list_videos(only="lesson_02")] == ["lesson_02"]

    vp = layout.video_paths(v1)
    save_state(vp.state_json, {"video_hash": "abc", "dub_sig": "xyz"})
    loaded = load_state(vp.state_json)
    assert loaded == {"video_hash": "abc", "dub_sig": "xyz"}
