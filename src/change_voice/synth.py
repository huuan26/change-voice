"""VieNeu-TTS v3 Turbo synthesis wrapper with per-cue caching, silence trim, and retry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from change_voice.config import TTSConfig
from change_voice.paths import VideoPaths, sha256_file, sha256_json
from change_voice.segment import Cue


@dataclass(frozen=True)
class ClipResult:
    index: int
    audio: np.ndarray
    sample_rate: int
    clip_path: Path
    cached: bool
    retries: int


def to_mono_float32(wav: np.ndarray) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1) if arr.shape[-1] <= 8 else arr.mean(axis=0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def trim_silence(
    wav: np.ndarray,
    sr: int,
    threshold_db: float = -45.0,
    pad_ms: float = 20.0,
) -> np.ndarray:
    """Trim leading and trailing silence below threshold_db while keeping small padding."""
    if wav.size == 0:
        return wav
    thresh = float(10.0 ** (threshold_db / 20.0))
    active = np.flatnonzero(np.abs(wav) > thresh)
    if active.size == 0:
        return np.array([], dtype=np.float32)
    pad = int(round(sr * pad_ms / 1000.0))
    start = max(0, int(active[0]) - pad)
    end = min(wav.size, int(active[-1]) + 1 + pad)
    return np.ascontiguousarray(wav[start:end], dtype=np.float32)


def is_clip_valid(
    wav: np.ndarray,
    sr: int,
    orig_dur_s: float,
    cfg: TTSConfig,
) -> bool:
    """Reject empty, silent, or wildly mis-timed TTS clips (babble/truncation guard)."""
    if wav.size == 0:
        return False
    dur = wav.size / float(sr)
    if dur < 0.15:
        return False
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return False
    if orig_dur_s >= 0.8:
        ratio = dur / orig_dur_s
        if ratio < cfg.dur_ratio_min or ratio > cfg.dur_ratio_max:
            return False
    return True


def make_clip_key(
    tts_text: str,
    voice_id: str,
    ref_hash: str | None,
    cfg: TTSConfig,
) -> str:
    return sha256_json(
        {
            "text": tts_text,
            "voice": voice_id,
            "ref_hash": ref_hash,
            "temperature": cfg.temperature,
            "top_k": cfg.top_k,
            "top_p": cfg.top_p,
            "repetition_penalty": cfg.repetition_penalty,
            "apply_watermark": cfg.apply_watermark,
        }
    )


class Synthesizer:
    """Reusable VieNeu-TTS v3 Turbo wrapper loaded once per batch."""

    def __init__(self, cfg: TTSConfig, device: str = "auto") -> None:
        self.cfg = cfg
        self.device = device
        self._tts: Any = None
        self._enrolled_refs: dict[str, str] = {}

    def _ensure_loaded(self) -> Any:
        if self._tts is None:
            from vieneu import Vieneu

            if self.device == "cpu":
                self._tts = Vieneu(backend="onnx")
            else:
                self._tts = Vieneu()
        return self._tts

    @property
    def sample_rate(self) -> int:
        tts = self._ensure_loaded()
        return int(getattr(tts, "sample_rate", 48000))

    def list_preset_voices(self) -> list[tuple[str, str]]:
        tts = self._ensure_loaded()
        return list(tts.list_preset_voices())

    def resolve_voice(self, ref_audio: Path | None = None) -> tuple[str, str | None]:
        """Resolve either an enrolled cloned voice or a built-in preset voice."""
        tts = self._ensure_loaded()
        if ref_audio is not None:
            resolved = ref_audio.resolve()
            if not resolved.exists():
                raise FileNotFoundError(f"Reference audio not found: {resolved}")
            ref_hash = sha256_file(resolved)
            if ref_hash not in self._enrolled_refs:
                clone_name = f"clone_{ref_hash[:10]}"
                tts.add_voice(clone_name, str(resolved))
                self._enrolled_refs[ref_hash] = clone_name
            return self._enrolled_refs[ref_hash], ref_hash

        return self.cfg.voice, None

    def _infer_texts(self, texts: list[str], voice_id: str) -> list[np.ndarray]:
        tts = self._ensure_loaded()
        if not texts:
            return []
        raw_wavs = tts.infer_batch(
            texts,
            voice=voice_id,
            temperature=self.cfg.temperature,
            top_k=self.cfg.top_k,
            top_p=self.cfg.top_p,
            repetition_penalty=self.cfg.repetition_penalty,
            apply_watermark=self.cfg.apply_watermark,
            batch_size=self.cfg.batch_size,
        )
        return [to_mono_float32(w) for w in raw_wavs]

    def synthesize_cues(
        self,
        cues: list[Cue],
        tts_texts: list[str],
        vpaths: VideoPaths,
        ref_audio: Path | None = None,
        force: bool = False,
    ) -> list[ClipResult]:
        """Synthesize all cues with per-cue disk cache and abnormal-duration retries."""
        if len(cues) != len(tts_texts):
            raise ValueError("cues and tts_texts must have the same length")

        voice_id, ref_hash = self.resolve_voice(ref_audio)
        sr = self.sample_rate
        vpaths.clips_dir.mkdir(parents=True, exist_ok=True)

        results: list[ClipResult | None] = [None] * len(cues)
        pending_indices: list[int] = []
        pending_keys: list[str] = []

        for i, (cue, text) in enumerate(zip(cues, tts_texts, strict=True)):
            key = make_clip_key(text, voice_id, ref_hash, self.cfg)
            cpath = vpaths.clip_path(cue.index, key)
            if not force and cpath.exists():
                audio, file_sr = sf.read(str(cpath), dtype="float32")
                mono = to_mono_float32(audio)
                if file_sr == sr and mono.size > 0:
                    results[i] = ClipResult(
                        index=cue.index,
                        audio=mono,
                        sample_rate=sr,
                        clip_path=cpath,
                        cached=True,
                        retries=0,
                    )
                    continue
            pending_indices.append(i)
            pending_keys.append(key)

        if pending_indices:
            batch_texts = [tts_texts[i] for i in pending_indices]
            wavs = self._infer_texts(batch_texts, voice_id)
            for idx, key, raw_wav in zip(pending_indices, pending_keys, wavs, strict=True):
                cue = cues[idx]
                orig_dur = max(0.1, cue.end - cue.start)
                cleaned = trim_silence(raw_wav, sr, threshold_db=self.cfg.trim_silence_db)
                retries = 0
                best_wav = cleaned

                while (
                    not is_clip_valid(best_wav, sr, orig_dur, self.cfg)
                    and retries < self.cfg.max_retries
                ):
                    retries += 1
                    retry_raw = self._infer_texts([tts_texts[idx]], voice_id)[0]
                    candidate = trim_silence(retry_raw, sr, threshold_db=self.cfg.trim_silence_db)
                    if candidate.size > 0:
                        best_wav = candidate

                cpath = vpaths.clip_path(cue.index, key)
                sf.write(str(cpath), best_wav, sr, subtype="PCM_16")
                results[idx] = ClipResult(
                    index=cue.index,
                    audio=best_wav,
                    sample_rate=sr,
                    clip_path=cpath,
                    cached=False,
                    retries=retries,
                )

        return [r for r in results if r is not None]

    def close(self) -> None:
        if self._tts is not None and hasattr(self._tts, "close"):
            self._tts.close()
        self._tts = None
