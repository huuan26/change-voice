"""Unit tests for sentence segmentation and SRT serialization."""

from __future__ import annotations

from pathlib import Path

from change_voice.config import SegmentConfig
from change_voice.segment import Cue, format_srt, parse_srt, read_srt, segment_words, write_srt
from change_voice.transcribe import Word


def _make_words(sentences: list[tuple[str, float, float]]) -> list[Word]:
    """Build synthetic word timestamps from (text, start, end) sentence specs."""
    words: list[Word] = []
    for text, s, e in sentences:
        tokens = text.split()
        step = (e - s) / max(1, len(tokens))
        for i, tok in enumerate(tokens):
            words.append(Word(w=tok, start=s + i * step, end=s + (i + 1) * step))
    return words


def test_segment_splits_on_sentences_and_bounds() -> None:
    words = _make_words(
        [
            ("Tính đơn điệu của xác suất.", 0.0, 2.0),
            ("Nghe có vẻ hiển nhiên, nhưng làm sao chứng minh?", 2.2, 5.8),
            ("Bắt đầu với hai biến cố, A và B.", 6.4, 9.0),
            ("Trong đó, A là tập con nằm hoàn toàn bên trong B.", 9.2, 12.8),
            ("Bí quyết là cắt B thành hai phần độc lập.", 13.5, 17.8),
        ]
    )
    cfg = SegmentConfig(min_seg_s=4.0, max_seg_s=15.0, pause_split_s=0.35)
    cues = segment_words(words, cfg)

    assert len(cues) == 3
    for cue in cues:
        dur = cue.end - cue.start
        assert 4.0 <= dur <= 15.0
    assert "tiên đề" not in cues[0].text
    assert cues[0].text.endswith("chứng minh?")
    assert cues[1].text.endswith("bên trong B.")


def test_segment_forces_split_over_max_seg_s() -> None:
    long_tokens = [f"từ{i}" + ("," if i == 15 else "") for i in range(36)]
    words = [Word(w=tok, start=i * 0.5, end=(i + 1) * 0.5) for i, tok in enumerate(long_tokens)]
    cfg = SegmentConfig(min_seg_s=4.0, max_seg_s=12.0, pause_split_s=0.35)
    cues = segment_words(words, cfg)

    assert len(cues) >= 2
    assert all((c.end - c.start) <= 12.5 for c in cues)


def test_srt_roundtrip(tmp_path: Path) -> None:
    cues = [
        Cue(index=1, start=0.125, end=5.5, text="Tính đơn điệu của xác suất."),
        Cue(index=2, start=6.0, end=12.345, text="A là tập con của B."),
    ]
    srt_path = tmp_path / "sample.srt"
    write_srt(cues, srt_path)
    parsed = read_srt(srt_path)

    assert len(parsed) == 2
    assert parsed[0].text == cues[0].text
    assert abs(parsed[0].start - 0.125) < 1e-3
    assert abs(parsed[1].end - 12.345) < 1e-3
    assert "-->" in format_srt(cues)


def test_parse_srt_strips_html_tags() -> None:
    raw = "1\n00:00:01,000 --> 00:00:04,500\n<i>Xin chào</i> {\\an8}thế giới\n"
    cues = parse_srt(raw)
    assert len(cues) == 1
    assert cues[0].text == "Xin chào thế giới"
