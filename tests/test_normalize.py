"""Unit tests for YAML math text normalization."""

from __future__ import annotations

from pathlib import Path

import yaml

from change_voice.normalize import load_normalizer

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_normalize_cases() -> None:
    normalizer = load_normalizer(REPO_ROOT / "config" / "normalize_vi_math.yaml")
    cases_path = REPO_ROOT / "tests" / "data" / "normalize_cases.yaml"
    cases = yaml.safe_load(cases_path.read_text(encoding="utf-8"))["cases"]

    for case in cases:
        got = normalizer.normalize(case["input"])
        assert got == case["expected"], f"Input: {case['input']} -> got {got!r}"


def test_missing_dict_is_passthrough(tmp_path: Path) -> None:
    normalizer = load_normalizer(tmp_path / "does_not_exist.yaml")
    assert normalizer.normalize("A và B") == "A và B"
