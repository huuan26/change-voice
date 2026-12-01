"""YAML-driven Vietnamese math and symbol text normalization for TTS input."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Unicode-aware boundary excluding ASCII/Vietnamese letters, digits, and underscores.
_WORD_CHAR_CLASS = r"A-Za-z0-9_\u00C0-\u024F\u1E00-\u1EFF"


@dataclass(frozen=True)
class PatternRule:
    pattern: re.Pattern[str]
    repl: str


@dataclass
class TextNormalizer:
    """Applies regex patterns, whole-word replacements, and standalone letter rules."""

    patterns: list[PatternRule] = field(default_factory=list)
    words: list[PatternRule] = field(default_factory=list)
    letters: list[PatternRule] = field(default_factory=list)

    def normalize(self, text: str) -> str:
        out = text.strip()
        if not out:
            return ""
        for rule in self.patterns:
            out = rule.pattern.sub(rule.repl, out)
        for rule in self.words:
            out = rule.pattern.sub(rule.repl, out)
        for rule in self.letters:
            out = rule.pattern.sub(rule.repl, out)
        out = re.sub(r"\s+([,.;:?!])", r"\1", out)
        out = re.sub(r"\s+", " ", out).strip()
        return out


def _compile_boundary_rule(token: str, repl: str) -> PatternRule:
    escaped = re.escape(token)
    expr = rf"(?<![{_WORD_CHAR_CLASS}]){escaped}(?![{_WORD_CHAR_CLASS}])"
    return PatternRule(pattern=re.compile(expr), repl=repl)


def load_normalizer(dict_path: Path | None) -> TextNormalizer:
    """Load normalization rules from YAML; returns a pass-through normalizer if missing."""
    if dict_path is None or not dict_path.exists():
        return TextNormalizer()

    raw = yaml.safe_load(dict_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Normalization dictionary must be a YAML mapping: {dict_path}")

    patterns: list[PatternRule] = []
    for item in raw.get("patterns") or []:
        patterns.append(PatternRule(pattern=re.compile(str(item["match"])), repl=str(item["repl"])))

    words: list[PatternRule] = []
    for token, repl in (raw.get("words") or {}).items():
        words.append(_compile_boundary_rule(str(token), str(repl)))

    letters: list[PatternRule] = []
    for letter, repl in (raw.get("letters") or {}).items():
        letters.append(_compile_boundary_rule(str(letter), str(repl)))

    return TextNormalizer(patterns=patterns, words=words, letters=letters)
