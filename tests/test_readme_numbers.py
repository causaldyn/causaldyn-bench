"""The README's number-bearing blocks are the ones ``scripts/readme_record.py`` writes from the
committed result files: a number typed into a block fails here. A result file or the script
changed, run ``uv run python scripts/readme_record.py``."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "readme_record.py"
_SPEC = importlib.util.spec_from_file_location("readme_record", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
readme_record = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(readme_record)

README = readme_record.README.read_text(encoding="utf-8")


def test_the_readme_holds_every_block_once() -> None:
    names = [m["name"] for m in readme_record.BLOCK.finditer(README)]
    assert sorted(names) == sorted(readme_record.RENDERERS)


def test_every_block_is_the_one_the_script_writes() -> None:
    assert readme_record.differing(README) == []


@pytest.mark.parametrize("name", ["track-l", "track-l-failure"])
def test_a_changed_digit_in_a_block_is_caught(name: str) -> None:
    # A check that passed on any text would pass above too.
    body = readme_record.blocks(README)[name]
    digit = re.search(r"\d", body)
    assert digit is not None
    wrong = str((int(digit[0]) + 1) % 10)
    planted = README.replace(body, body[: digit.start()] + wrong + body[digit.end() :], 1)
    assert readme_record.differing(planted) == [name]
