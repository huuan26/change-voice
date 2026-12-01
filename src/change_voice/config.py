"""Typed configuration loader with YAML defaults and CLI overrides."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ASRConfig:
    model: str = "large-v3"
    cpu_model: str = "large-v3-turbo"
    compute_type: str = "float16"
    cpu_compute_type: str = "int8"
    language: str = "vi"
    beam_size: int = 5
    vad_filter: bool = True
    condition_on_previous_text: bool = False
    initial_prompt: str = (
        "xác suất, biến cố, tiên đề, tập con, tập mẹ, hợp rời, không âm, tính đơn điệu"
    )
    asr_on_vocals: bool = True


@dataclass
class SegmentConfig:
    min_seg_s: float = 4.0
    max_seg_s: float = 15.0
    pause_split_s: float = 0.35


@dataclass
class NormalizeConfig:
    dict_path: str = "config/normalize_vi_math.yaml"


@dataclass
class TTSConfig:
    voice: str = "Hải Đăng"
    ref_audio: str | None = None
    temperature: float = 0.7
    top_k: int = 25
    top_p: float = 0.95
    repetition_penalty: float = 1.2
    apply_watermark: bool = False
    batch_size: int = 16
    max_retries: int = 2
    dur_ratio_min: float = 0.5
    dur_ratio_max: float = 2.0
    trim_silence_db: float = -45.0


@dataclass
class TimingConfig:
    max_stretch: float = 1.15
    min_gap_s: float = 0.12
    warn_shift_s: float = 0.5
    warn_ratio: float = 1.10


@dataclass
class MixConfig:
    sample_rate: int = 48000
    target_lufs: float = -16.0
    true_peak_db: float = -1.0
    bg_gain_db: float = -6.0
    duck_db: float = -6.0
    fade_ms: float = 80.0


@dataclass
class VideoConfig:
    freeze_max_s: float = 2.0
    crf: int = 18
    audio_bitrate: str = "192k"
    preset: str = "medium"


@dataclass
class SeparateConfig:
    model: str = "htdemucs"


@dataclass
class PipelineConfig:
    asr: ASRConfig = field(default_factory=ASRConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    mix: MixConfig = field(default_factory=MixConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    separate: SeparateConfig = field(default_factory=SeparateConfig)
    device: str = "auto"
    keep_bg: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_section(target: Any, overrides: dict[str, Any] | None) -> None:
    if not overrides:
        return
    for key, value in overrides.items():
        if not hasattr(target, key):
            raise ValueError(f"Unknown config key '{key}' in section {type(target).__name__}")
        setattr(target, key, value)


def default_config_path() -> Path:
    """Locate config/default.yaml relative to the repository root if available."""
    pkg_dir = Path(__file__).resolve().parent
    candidate = pkg_dir.parent.parent / "config" / "default.yaml"
    return candidate


def resolve_project_path(raw_path: str, base_dir: Path | None = None) -> Path:
    """Resolve a relative config path against base_dir or repository root."""
    path = Path(raw_path)
    if path.is_absolute():
        return path
    if base_dir is not None and (base_dir / path).exists():
        return (base_dir / path).resolve()
    repo_root = Path(__file__).resolve().parent.parent.parent
    if (repo_root / path).exists():
        return (repo_root / path).resolve()
    return path.resolve()


def load_config(config_path: Path | None = None) -> PipelineConfig:
    """Load PipelineConfig from YAML, falling back to dataclass defaults."""
    cfg = PipelineConfig()
    path = config_path if config_path is not None else default_config_path()
    if path is None or not path.exists():
        return cfg

    raw_text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must be a YAML mapping: {path}")

    section_map: dict[str, Any] = {
        "asr": cfg.asr,
        "segment": cfg.segment,
        "normalize": cfg.normalize,
        "tts": cfg.tts,
        "timing": cfg.timing,
        "mix": cfg.mix,
        "video": cfg.video,
        "separate": cfg.separate,
    }
    for key, value in data.items():
        if key in section_map:
            _merge_section(section_map[key], value)
        elif hasattr(cfg, key):
            setattr(cfg, key, value)
        else:
            raise ValueError(f"Unknown top-level config key: '{key}'")
    return cfg
