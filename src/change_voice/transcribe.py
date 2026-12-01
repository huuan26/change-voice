"""Word-level Vietnamese ASR using faster-whisper with automatic CUDA/CPU selection."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from change_voice.config import ASRConfig


def _load_audio_16k_mono(audio_path: Path) -> np.ndarray:
    """Read WAV as mono float32 at 16 kHz to bypass PyAV version incompatibilities."""
    audio, sr = sf.read(str(audio_path), dtype="float32")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 16000 and arr.size > 0:
        import soxr

        arr = soxr.resample(arr, sr, 16000).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


@dataclass(frozen=True)
class Word:
    w: str
    start: float
    end: float
    p: float = 1.0


def _detect_asr_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


class Transcriber:
    """Reusable faster-whisper wrapper loaded once per batch."""

    def __init__(self, cfg: ASRConfig, device: str = "auto") -> None:
        self.cfg = cfg
        self.device = _detect_asr_device(device)
        self.model_name = cfg.model if self.device == "cuda" else cfg.cpu_model
        self.compute_type = cfg.compute_type if self.device == "cuda" else cfg.cpu_compute_type
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe(self, audio_path: Path) -> list[Word]:
        model = self._ensure_loaded()
        kwargs: dict[str, Any] = {
            "language": self.cfg.language,
            "beam_size": self.cfg.beam_size,
            "vad_filter": self.cfg.vad_filter,
            "word_timestamps": True,
            "condition_on_previous_text": self.cfg.condition_on_previous_text,
        }
        if self.cfg.initial_prompt:
            kwargs["initial_prompt"] = self.cfg.initial_prompt

        audio_16k = _load_audio_16k_mono(audio_path)
        segments, _info = model.transcribe(audio_16k, **kwargs)
        words: list[Word] = []
        for seg in segments:
            seg_words = getattr(seg, "words", None) or []
            if seg_words:
                for item in seg_words:
                    token = str(item.word).strip()
                    if not token:
                        continue
                    start = max(0.0, float(item.start))
                    end = max(start, float(item.end))
                    prob = float(getattr(item, "probability", 1.0))
                    words.append(Word(w=token, start=start, end=end, p=prob))
            else:
                text = str(seg.text).strip()
                if text:
                    words.append(
                        Word(
                            w=text,
                            start=max(0.0, float(seg.start)),
                            end=max(float(seg.start), float(seg.end)),
                            p=1.0,
                        )
                    )
        return words


def save_words(words: list[Word], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(w) for w in words]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_words(path: Path) -> list[Word]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        Word(
            w=str(item["w"]),
            start=float(item["start"]),
            end=float(item["end"]),
            p=float(item.get("p", 1.0)),
        )
        for item in data
    ]
