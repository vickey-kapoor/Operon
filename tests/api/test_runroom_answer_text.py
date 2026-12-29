"""KAN-609: the Run room shows an answer as plain text, without the model's markdown marks.

Runs the page's own functions in Node with a fake DOM: no browser, no server.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOM = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom"

# (what the model wrote, what the page shows)
CHANGED = [
    ('The title of the page at example.com is **"Example Domain"**.',
     'The title of the page at example.com is "Example Domain".'),
    ("**Price**: 5", "Price: 5"),
    ("*Dune*", "Dune"),
    ("***both***", "both"),
    ("__two words__", "two words"),
    ("_two words_", "two words"),
    ("**`code`**", "code"),
    ("**bold with *italic* inside**", "bold with italic inside"),
    ("**_word one_**", "word one"),
    ("## Heading", "Heading"),
    ("## Heading\r\n**a**\r\n", "Heading\r\na\r\n"),
    ("* **Name:** x", "* Name: x"),
    ("**[secret]**", "[secret]"),
    ("**__init__.py**", "__init__.py"),
    ("\u4ef7\u683c\u662f**100\u5143**\u3002", "\u4ef7\u683c\u662f100\u5143\u3002"),
    ("`**kwargs`", "**kwargs"),
    ("**https://example.com/a_b**", "https://example.com/a_b"),
    ("(**a**) and \u2014**b**\u2014", "(a) and \u2014b\u2014"),
    ("**one**\n```\n# comment\n**x**\n```\n**two**", "one\n```\n# comment\n**x**\n```\ntwo"),
]
KEPT = [
    "2 * 3 * 4", "2*3*4", "*.txt", "*.txt and *.md", "*.txt or b*", "**/*.py", "snake_case_name", "__init__.py",
    "__init__ and __main__", "a single * star", "5* hotel and 4* hotel", '"*" and "*"', "(*) and (*)",
    "*args and **kwargs", "****1234", "https://x.com/*foo*", "https://en.wikipedia.org/wiki/_foo_bar_",
    "https://x.com/a*b*c", "-*- coding -*-", "abc-**def**", "hunter**2pass**", "**abc**def", "#1", "C# is fine",
    "# of items: 5", "```\n# comment\n**x**\n```", "````\n```\n**x**", "* item\n* other", "", "   \n\n", "<b>x</b>",
    "**a\nb**", "** **", "**...**",
]
UNITS = ["*a ", "`", "**", "_a ", "[*", "a** ", "` ``", "(**x", "#"]
LONG = "word " * 23 + "**end**"  # over 120 characters as written, 119 and fewer as shown
MARKED = "**Total**: <b>5</b>"
PLAIN = "Total: <b>5</b>"

DRIVER = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
function between(a, b) {
  const i = src.indexOf(a), j = src.indexOf(b, i + a.length);
  if (i < 0 || j < 0) throw new Error("missing " + a);
  return src.slice(i, j);
}
const code = between("  function setText(", "  // ---- the API key")
  + between("  function plainLabel(", "  var DOING")
  + between("  function stepData(", "  function renderHeader(")
  + between("  function renderPlan(", "  function rowSig(")
  + between("  function labelParts(", "  // The last site a step")
  + between("  function describeReplayStep(", "\n  function ")
  + between("  // ---- finished run", "  // ---- live view ----");

function el(tag, cls, text) {
  let own = text === undefined ? "" : String(text);
  const attrs = {};
  return {
    tag, className: cls || "", children: [], hidden: false, disabled: false,
    appendChild(c) { this.children.push(c); return c; },
    setAttribute(k, v) { attrs[k] = String(v); }, getAttribute(k) { return k in attrs ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; }, addEventListener() {}, focus() {}, contains: () => false,
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    get textContent() { return own + this.children.map((c) => c.textContent).join(""); },
    set textContent(v) { own = String(v); this.children = []; },
  };
}
const ids = {};
const $ = (id) => ids[id] || (ids[id] = el("div"));
const ctx = { $, el, document: { activeElement: null }, JSON, Object, String, Math, Array, RegExp,
  toolCard: () => el("div"), pickStep() {}, CHANNEL_NAMES: {}, RESULT_SHORT: 160, lastRun: null,
  stepLog: { rows: {}, order: [], plan: el("div") }, replay: {} };
vm.createContext(ctx);
vm.runInContext(code, ctx);

const find = (node, cls) => (node.className === cls ? [node] : []).concat(...node.children.map((c) => find(c, cls)));
const texts = (node, cls) => find(node, cls).map((n) => n.textContent);
const out = { shown: input.texts.map((t) => ctx.shownAnswer(t)) };

out.cpu = input.units.map((unit) => {
  const text = unit.repeat(Math.ceil(100000 / unit.length));
  const before = process.cpuUsage();
  ctx.shownAnswer(text);
  const used = process.cpuUsage(before);
  return (used.user + used.system) / 1e6;
});

ctx.renderPlan({ steps: [{ text: "Look", status: "done" }], answer: input.marked }, true);
out.plan = texts(ctx.stepLog.plan, "plan-answer");

const row = ctx.buildRow("1", { step: 1, label: "Gave the answer", answer: input.marked });
out.row = texts(row.node, "step-answer");
out.details = texts(row.node, "detail-answer");

ctx.stepLog.rows = { 1: { data: { step: 1, label: "Gave the answer", answer: input.marked } } };
ctx.replay.key = "1";
ctx.describeReplayStep(["1"]);
out.replay = $("replay-answer").textContent;

const run = (answer) => ({ run_id: "r1", state: "finished", done: true, step_count: 1, environment: "desktop",
  state_note: { title: "T", text: "Done." }, recent_steps: [{ step: 1, label: "Gave the answer", answer }] });
const end = (answer) => {
  ctx.stepLog = null;
  ctx.renderEnded(run(answer));
  return [ctx.endedHeadline(run(answer), run(answer).recent_steps),
    $("ended-answer").hidden ? "" : $("ended-answer").textContent, $("ended-line").textContent];
};
out.headline = end(input.marked);
out.long_headline = end(input.long);
out.below = end("**one**\ntwo");
out.cut = end("**a** " + "b".repeat(3993) + "\u2026");

const words = (why, said) => {
  const box = el("div");
  ctx.unfinishedWords(box, "couldnt_finish", { why, final_answer: said });
  return { said: texts(box, "final-answer"), error: texts(box, "raw-error-text"), all: box.textContent };
};
out.words = words("boom", input.marked);
out.same = words("Failed: **x** broke", "**x** broke");
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def out(tmp_path_factory: pytest.TempPathFactory) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    driver = tmp_path_factory.mktemp("answer") / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    given = {"texts": [raw for raw, _ in CHANGED] + KEPT, "units": UNITS, "marked": MARKED, "long": LONG}
    done = subprocess.run(
        [node, str(driver), str(ROOM / "runroom.js")], input=json.dumps(given), capture_output=True, text=True,
        encoding="utf-8", check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize("index", range(len(CHANGED)), ids=[ascii(raw) for raw, _ in CHANGED])
def test_paired_marks_are_not_shown(out: dict, index: int) -> None:
    assert out["shown"][index] == CHANGED[index][1]


@pytest.mark.parametrize("index", range(len(KEPT)), ids=[ascii(raw) for raw in KEPT])
def test_marks_that_are_part_of_the_words_stay(out: dict, index: int) -> None:
    assert out["shown"][len(CHANGED) + index] == KEPT[index]


def test_a_long_answer_of_marks_takes_linear_time(out: dict) -> None:
    # CPU time for 100,000 characters. The worst shape took 0.13 s on a cloud Linux box; the bar is 15 times that.
    assert all(used < 2.0 for used in out["cpu"]), dict(zip(UNITS, out["cpu"]))


def test_every_place_that_shows_an_answer_shows_it_without_marks(out: dict) -> None:
    assert out["plan"] == ["Answer: " + PLAIN]
    assert out["row"] == ["Final answer: " + PLAIN]
    assert out["details"] == ["Final answer: " + PLAIN]
    assert out["replay"] == "Final answer: " + PLAIN  # markup stays text
    assert out["headline"] == [PLAIN, "", "Done."]
    assert out["below"][:2] == ["Operon's answer is below", "one\ntwo"]
    assert out["words"]["said"] == [PLAIN]


def test_the_headline_is_chosen_by_the_length_that_is_shown(out: dict) -> None:
    assert len(LONG) > 120
    assert out["long_headline"] == ["word " * 23 + "end", "", "Done."]


def test_a_cut_answer_with_marks_still_says_it_is_only_the_start(out: dict) -> None:
    _, below, line = out["cut"]
    assert below.startswith("a bbb") and "only the start of the answer" in line


def test_the_error_stays_word_for_word_and_is_compared_with_the_raw_words(out: dict) -> None:
    assert out["same"]["said"] == []  # the error already holds the last words
    assert out["same"]["error"] == ["Failed: **x** broke"]
