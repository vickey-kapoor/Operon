"""KAN-622: the phone page and the terminal take the marks off an answer as the Run room does."""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from operon.core.answer_text import shown_answer

ROOM = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom"
EXAMPLES = json.loads((Path(__file__).parent / "answer_text_examples.json").read_text(encoding="utf-8"))
CHANGED = EXAMPLES["changed"]
KEPT = EXAMPLES["kept"]
UNITS = EXAMPLES["units"]

# Marks often, so that they pair; then everything the two languages could read differently.
ALPHABET = ["*", "*", "*", "_", "_", "`", "`", "#", " ", " ", "a", "B", "o", "f", "of", "Of", "7", ".", ",", "!", "?",
            "/", "\\", "%", '"', "'", "\u201c", "\u201d", "\u2019", "\u2026", "(", ")", "[", "]", "{", "}", "-", "\u2014",
            "\n", "\n", "\r", "\t", "\u00a0", "\ufeff", "\u200b", "\u2028", "\u3000", "\x1c", "\x85", "\u4ef7", "\u3002",
            "\u00e9", "\u0301", "\u00b2", "\U0001f600", "\U00020000", "\U0001d400", "```", "## ", "**"]

DRIVER = r"""
const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8");
const code = src.slice(src.indexOf("  function shownAnswer("), src.indexOf("  // ---- the API key"));
const shownAnswer = new Function(code + "return shownAnswer;")();
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map(shownAnswer)));
"""


@pytest.mark.parametrize(("raw", "shown"), CHANGED, ids=[ascii(raw) for raw, _ in CHANGED])
def test_paired_marks_are_not_shown(raw: str, shown: str) -> None:
    assert shown_answer(raw) == shown


@pytest.mark.parametrize("raw", KEPT, ids=[ascii(raw) for raw in KEPT])
def test_marks_that_are_part_of_the_words_stay(raw: str) -> None:
    assert shown_answer(raw) == raw


def test_nothing_and_a_masked_value() -> None:
    assert shown_answer(None) == shown_answer("") == ""
    assert shown_answer("**[secret]** and `[secret]`") == "[secret] and [secret]"


def test_a_long_answer_of_marks_takes_linear_time() -> None:
    used = {}
    for unit in UNITS:
        text = unit * (100_000 // len(unit) + 1)
        before = time.process_time()
        shown_answer(text)
        used[unit] = time.process_time() - before
    assert all(seconds < 2.0 for seconds in used.values()), used


def test_python_and_the_page_show_the_same_text(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    rng = random.Random(622)
    texts = ["".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 40))) for _ in range(5000)]
    driver = tmp_path / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run(
        [node, str(driver), str(ROOM / "runroom.js")], input=json.dumps(texts), capture_output=True, text=True,
        encoding="utf-8", check=False,
    )
    assert done.returncode == 0, done.stderr
    page = json.loads(done.stdout)
    assert sum(shown != text for text, shown in zip(texts, page)) > 100  # the texts do pair marks
    different = [(ascii(t), ascii(shown_answer(t)), ascii(p)) for t, p in zip(texts, page) if shown_answer(t) != p]
    assert not different, different[:5]
