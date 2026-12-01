"""Sentence-level segmentation from word timestamps and SRT read/write helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from change_voice.config import SegmentConfig
from change_voice.transcribe import Word

_SENTENCE_END = re.compile(r"[.?!:][\"'\)\]]*$")
_CLAUSE_END = re.compile(r"[,;][\"'\)\]]*$")
_SRT_TIME = re.compile(r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})")
_SRT_TAG = re.compile(r"<[^>]+>|\{[^}]+\}")


@dataclass
class Cue:
    index: int
    start: float
    end: float
    text: str


def _join_words(words: list[Word]) -> str:
    text = " ".join(w.w.strip() for w in words if w.w.strip())
    text = re.sub(r"\s+([,.;:?!\)\]\}])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _best_split_index(buf: list[Word], min_seg_s: float) -> int:
    """Pick the best split position inside buf when buf exceeds max_seg_s."""
    start_t = buf[0].start
    best_idx = -1
    best_score = -1.0

    for i in range(len(buf) - 1):
        dur = buf[i].end - start_t
        if dur < min_seg_s * 0.6:
            continue
        gap = max(0.0, buf[i + 1].start - buf[i].end)
        punct_bonus = 0.0
        if _SENTENCE_END.search(buf[i].w):
            punct_bonus = 10.0
        elif _CLAUSE_END.search(buf[i].w):
            punct_bonus = 3.0
        score = punct_bonus + gap * 4.0
        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx >= 0:
        return best_idx
    return max(0, len(buf) // 2 - 1)


def segment_words(words: list[Word], cfg: SegmentConfig) -> list[Cue]:
    """Group word timestamps into natural sentence cues bounded by [min_seg_s, max_seg_s]."""
    if not words:
        return []

    groups: list[list[Word]] = []
    buf: list[Word] = []

    for i, word in enumerate(words):
        buf.append(word)
        dur = buf[-1].end - buf[0].start
        next_gap = (words[i + 1].start - word.end) if i + 1 < len(words) else 0.0

        if dur > cfg.max_seg_s and len(buf) > 1:
            split_at = _best_split_index(buf, cfg.min_seg_s)
            groups.append(buf[: split_at + 1])
            buf = buf[split_at + 1 :]
            continue

        is_sentence_end = bool(_SENTENCE_END.search(word.w))
        is_pause = next_gap >= cfg.pause_split_s
        if dur >= cfg.min_seg_s and (is_sentence_end or is_pause):
            groups.append(buf)
            buf = []

    if buf:
        groups.append(buf)

    # Merge a short trailing cue into the previous cue when combined duration stays within limit.
    if len(groups) >= 2:
        last_dur = groups[-1][-1].end - groups[-1][0].start
        merged_dur = groups[-1][-1].end - groups[-2][0].start
        if last_dur < cfg.min_seg_s and merged_dur <= cfg.max_seg_s:
            groups[-2].extend(groups[-1])
            groups.pop()

    cues: list[Cue] = []
    for idx, grp in enumerate(groups, start=1):
        text = _join_words(grp)
        if not text:
            continue
        start = round(grp[0].start, 3)
        end = round(max(grp[-1].end, start + 0.1), 3)
        cues.append(Cue(index=idx, start=start, end=end, text=text))

    for idx, cue in enumerate(cues, start=1):
        cue.index = idx
    return cues


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _parse_srt_time(match: re.Match[str]) -> float:
    h, m, s, frac = match.groups()
    ms = int((frac + "000")[:3])
    return int(h) * 3600 + int(m) * 60 + int(s) + ms / 1000.0


def format_srt(cues: list[Cue]) -> str:
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        blocks.append(
            f"{idx}\n{format_srt_time(cue.start)} --> {format_srt_time(cue.end)}\n{cue.text}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def write_srt(cues: list[Cue], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_srt(cues), encoding="utf-8")


def parse_srt(text: str) -> list[Cue]:
    """Parse an SRT string into sorted Cue objects."""
    clean = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    cues: list[Cue] = []
    for block in re.split(r"\n\s*\n", clean.strip()):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        time_idx = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if time_idx is None:
            continue
        left, right = lines[time_idx].split("-->", 1)
        m_start = _SRT_TIME.search(left)
        m_end = _SRT_TIME.search(right)
        if m_start is None or m_end is None:
            continue
        start = _parse_srt_time(m_start)
        end = max(_parse_srt_time(m_end), start + 0.1)
        body = " ".join(_SRT_TAG.sub("", line) for line in lines[time_idx + 1 :]).strip()
        body = re.sub(r"\s+", " ", body)
        if not body:
            continue
        cues.append(Cue(index=len(cues) + 1, start=start, end=end, text=body))

    cues.sort(key=lambda c: c.start)
    for idx, cue in enumerate(cues, start=1):
        cue.index = idx
    return cues


def read_srt(path: Path) -> list[Cue]:
    return parse_srt(path.read_text(encoding="utf-8-sig"))
