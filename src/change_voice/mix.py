"""Audio timeline assembly, LUFS loudness normalization, and ducked background mixing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

from change_voice.config import MixConfig
from change_voice.timing import Placement


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _limit_true_peak(audio: np.ndarray, true_peak_db: float) -> np.ndarray:
    ceiling = _db_to_linear(true_peak_db)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > ceiling and peak > 0.0:
        return np.ascontiguousarray(audio * (ceiling / peak), dtype=np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def normalize_loudness(
    audio: np.ndarray,
    sr: int,
    target_lufs: float,
    true_peak_db: float,
) -> np.ndarray:
    """Normalize integrated loudness to target_lufs and clamp to true_peak_db."""
    if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-6:
        return np.ascontiguousarray(audio, dtype=np.float32)

    # pyloudnorm requires >= 0.4s for ITU-R BS.1770 gating; skip LUFS if shorter.
    if audio.shape[0] >= int(sr * 0.4):
        meter = pyln.Meter(sr)
        loudness = float(meter.integrated_loudness(audio.astype(np.float64)))
        if np.isfinite(loudness):
            normalized = pyln.normalize.loudness(audio.astype(np.float64), loudness, target_lufs)
            return _limit_true_peak(normalized.astype(np.float32), true_peak_db)

    return _limit_true_peak(audio, true_peak_db)


def assemble_voice_track(
    clips: list[np.ndarray],
    placements: list[Placement],
    sr: int,
    min_duration_s: float,
) -> np.ndarray:
    """Lay mono clips onto a zero-initialized float32 timeline."""
    if len(clips) != len(placements):
        raise ValueError("clips and placements must have the same length")

    end_samples = int(round(min_duration_s * sr))
    for clip, pl in zip(clips, placements, strict=True):
        start_idx = max(0, int(round(pl.placed_start * sr)))
        end_samples = max(end_samples, start_idx + clip.size)

    track = np.zeros(max(1, end_samples), dtype=np.float32)
    for clip, pl in zip(clips, placements, strict=True):
        if clip.size == 0:
            continue
        start_idx = max(0, int(round(pl.placed_start * sr)))
        end_idx = start_idx + clip.size
        if end_idx > track.size:
            track = np.pad(track, (0, end_idx - track.size))
        track[start_idx:end_idx] += clip
    return track


def _build_duck_envelope(
    n_samples: int,
    placements: list[Placement],
    sr: int,
    cfg: MixConfig,
) -> np.ndarray:
    """Create a smooth linear gain curve for background audio ducking."""
    base_gain = _db_to_linear(cfg.bg_gain_db)
    duck_gain = _db_to_linear(cfg.bg_gain_db + cfg.duck_db)
    env = np.full(n_samples, base_gain, dtype=np.float32)
    fade_n = max(1, int(round(sr * cfg.fade_ms / 1000.0)))

    for pl in placements:
        s = max(0, min(n_samples, int(round(pl.placed_start * sr))))
        e = max(s, min(n_samples, int(round(pl.placed_end * sr))))
        if e <= s:
            continue
        env[s:e] = duck_gain

        # Fade down before speech start
        pre_s = max(0, s - fade_n)
        if s > pre_s:
            ramp_down = np.linspace(base_gain, duck_gain, s - pre_s, dtype=np.float32)
            env[pre_s:s] = np.minimum(env[pre_s:s], ramp_down)

        # Fade up after speech end
        post_e = min(n_samples, e + fade_n)
        if post_e > e:
            ramp_up = np.linspace(duck_gain, base_gain, post_e - e, dtype=np.float32)
            env[e:post_e] = np.minimum(env[e:post_e], ramp_up)

    return env


def mix_tracks(
    voice_mono: np.ndarray,
    placements: list[Placement],
    sr: int,
    cfg: MixConfig,
    no_vocals_path: Path | None = None,
) -> np.ndarray:
    """Normalize voice loudness and optionally mix with ducked stereo background."""
    norm_voice = normalize_loudness(voice_mono, sr, cfg.target_lufs, cfg.true_peak_db)
    if no_vocals_path is None or not no_vocals_path.exists():
        return norm_voice

    bg, bg_sr = sf.read(str(no_vocals_path), dtype="float32")
    if bg_sr != sr:
        # Linear resampling fallback if background sample rate differs
        new_len = int(round(bg.shape[0] * sr / bg_sr))
        old_x = np.linspace(0.0, 1.0, bg.shape[0], dtype=np.float64)
        new_x = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
        if bg.ndim == 1:
            bg = np.interp(new_x, old_x, bg).astype(np.float32)
        else:
            bg = np.stack(
                [np.interp(new_x, old_x, bg[:, ch]) for ch in range(bg.shape[1])],
                axis=-1,
            ).astype(np.float32)

    if bg.ndim == 1:
        bg = np.stack([bg, bg], axis=-1)

    n_samples = norm_voice.shape[0]
    if bg.shape[0] < n_samples:
        bg = np.pad(bg, ((0, n_samples - bg.shape[0]), (0, 0)))
    elif bg.shape[0] > n_samples:
        bg = bg[:n_samples]

    env = _build_duck_envelope(n_samples, placements, sr, cfg)[:, None]
    voice_stereo = np.stack([norm_voice, norm_voice], axis=-1)
    mixed = voice_stereo + bg * env
    return _limit_true_peak(mixed, cfg.true_peak_db)
