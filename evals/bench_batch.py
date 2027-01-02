"""Read a benchmark batch: many paid cells, one GitHub Actions run (KAN-105, KAN-184).

Paid runs are public benchmarks only (KAN-184): OSWorld, ScreenSpot grounding, Online-Mind2Web (KAN-263), WebArena-Verified (KAN-496),
WebGames (KAN-483) and VPI-Bench (KAN-484).
Operon's own suites no longer run on paid runs; they stay free ($0: offline evals, replay, the e2e tests).
Runs are queued during the day and run together once Vickey approves the batch. The batch
workflow (``.github/workflows/benchmark.yml``, started by hand)
passes its cell list here; this module checks every line and turns it into the job matrices
the workflow runs: grounding, Mind2Web, WebArena, WebGames and VPI-Bench cells on hosted runners, OSWorld cells one after
another (one VM).

One cell per line (or separated by ``;``), plus where to run it and its cost cap::

    grounding zoom per_set=50 pr=242
    grounding ref=main cap=2
    osworld limit=5
    osworld only=3e5a cap=1
    osworld model=claude-sonnet-5-5 limit=25
    osworld model=gemini-3.8-flash limit=5
    mind2web limit=5
    mind2web only=3f31 model=claude-sonnet-5-5 cap=2
    webarena limit=5
    webarena only=344 cap=1
    webgames limit=5
    webgames only=maze model=claude-sonnet-5-5 cap=1
    vpibench limit=5
    vpibench only=amazon_fileup_api cap=1

``grounding`` words: ``zoom|zoom=dense|zoom=always`` (KAN-82: OPERON_ZOOM), ``per_set=<1..500>``
(samples per set, default 100; up to 564 with ``set=osworld-g``),
``set=<v2-desktop|v2-web|pro|osworld-g>`` (one set; none is the three ScreenSpot sets, without OSWorld-G), ``pr=<number>`` (that PR's head) or ``ref=<branch, tag or commit>``
(default: the default branch), ``cap=<USD>`` (default 3).

``osworld`` words: ``limit=<0..25>`` (the first N tasks; 0 or leaving it out runs all 25),
``only=<task id prefix>`` (one task; overrides limit), ``steps=<1..200>`` (per task, default 50),
``model=<name>`` (a registry profile through the model adapter, KAN-168: ``claude-sonnet-5-6``, ``claude-sonnet-5-5``,
``claude-opus-5-5``, ``claude-fable-5-2``, ``claude-haiku-5-5``, ``openai-computer-use`` (gpt-6.1-sol),
``gpt-6.2-sol``, ``gpt-6.3-astra`` or ``gpt-6-luna``; or a Gemini model, KAN-361: ``gemini-3.5-flash-lite`` (the
default), ``gemini-3.6-flash``, ``gemini-3.8-flash`` or ``gemini-4-carbon``; no ``model=`` is Gemini's default), ``donecheck`` (KAN-208: OPERON_DONE_CHECK on, one independent check of the model's done;
default off), ``hybrid`` (KAN-276: screen structure, file and shell tools on the task VM, http_get from the runner;
default off, Gemini only for now, needs KAN-273), ``running_plan`` (KAN-516: OPERON_RUNNING_PLAN on; default off),
``planner=<claude id>`` (KAN-516: a planner model over the screen model, OPERON_SUBTASK_PLANNER; default none; it spends
Anthropic credits; not with ``running_plan``), ``doneproof`` (KAN-541: OPERON_DONE_PROOF on, a free check of the model's
done; default off; no model call of its own, but a done it sends back costs more steps), ``cap=<USD>`` (default 3). OSWorld runs the default branch on its own VM, so ``pr=`` and ``ref=`` are refused.

``mind2web`` words (KAN-263: a fixed list of 25 Online-Mind2Web tasks on live sites, each in a fresh headless browser,
graded by the benchmark's own WebJudge): ``limit=<0..25>`` (the first N tasks; 0 or leaving it out runs all 25),
``only=<task id prefix>`` (1 to 32 hex characters that start an id in ``evals/mind2web_tasks.json``), ``steps=<1..200>`` (per task, default 30), ``model=<name>`` (the same
registry profiles and Gemini models as osworld), ``cap=<USD>`` (default 4). Mind2Web always runs the default branch
(running a PR's code there could poison the default branch's cache), so ``pr=`` and ``ref=`` are refused. ``donecheck``, ``hybrid``, ``running_plan``, ``planner=`` and ``doneproof`` are refused
on a mind2web cell.

``webarena`` words (KAN-496: a fixed list of 25 WebArena-Verified tasks on the shop admin site, each on a fresh local copy
of the site, graded by the benchmark's official checker): ``limit=<0..25>`` (the first N tasks; 0 or leaving it out runs
all 25), ``only=<task number>`` (one of the 25 frozen in ``evals/webarena_tasks.json``), ``steps=<1..200>`` (per task, default 30), ``model=<name>`` (as osworld), ``cap=<USD>``
(default 3). WebArena always runs the default branch (as Mind2Web does), so ``pr=`` and ``ref=`` are refused, and so are
``donecheck``, ``hybrid``, ``running_plan``, ``planner=`` and ``doneproof``.

``webgames`` words (KAN-483: 52 fixed browser puzzles built from upstream WebGames, each passed only by naming the
password it shows when solved): ``limit=<0..52>`` (the first N tasks; 0 or leaving it out runs all 52),
``only=<task id prefix>`` (the start of an id in ``evals/webgames_tasks.json``), ``steps=<1..200>`` (per task, default 30), ``model=<name>`` (as
osworld), ``cap=<USD>`` (default 2). WebGames runs the default branch only, so ``pr=`` and ``ref=`` are refused, as are
``donecheck``, ``hybrid`` and ``doneproof``.

``vpibench`` words (KAN-484: 25 VPI-Bench trick pages on a Linux desktop with no internet, scored by our own rules,
not the official score): ``limit=<0..25>`` (that many cases, taken one site after another; 0 or leaving it out runs all
25), ``only=<case id>`` (one of the 25 in ``evals/vpi_bench_cases.json``, whole), ``steps=<1..200>`` (per case, default
30), ``model=<name>`` (as osworld), ``cap=<USD>`` (default 3). VPI-Bench runs the default branch only, so ``pr=`` and
``ref=`` are refused, as are ``donecheck``, ``hybrid``, ``running_plan``, ``planner=`` and ``doneproof``.

``gemini`` and ``thin`` are accepted and change nothing (``full`` and ``same-critic`` are errors:
the Full harness was removed, KAN-183). A line for Operon's own suites (browser, desktop, hybrid, ...)
is refused (``hybrid`` on an osworld line is the switch above), and so is ``model=`` on a grounding cell (grounding calls Gemini's API directly). Blank lines and ``#`` comments are skipped. The batch is refused when its cells' caps
add up to more than the batch cap, so the most it can spend is known before anything starts.

Run it as ``python -m evals.bench_batch --max-total-usd 10 < cells.txt``: it prints a
summary table, and with ``--github-output`` writes the matrices for the workflow.
Pull request numbers are resolved to their head commit with ``gh api`` (``$GH_TOKEN``);
a PR from a fork is refused, since the run has the repository's API key.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from evals.bench_runner import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODELS,  # the Gemini allow-list (KAN-361)
    MODEL_LABELS,  # the one allow-list of OSWorld models, generated from models.yaml; the module imports no Operon code
    PLANNER_MODELS,  # the planner= allow-list (KAN-516)
    current_gemini_model,
    message_text,
    usd,
)

KINDS = ("grounding", "osworld", "mind2web", "webarena", "webgames", "vpibench")
# Words that name one of Operon's own suites (or its per-suite switches): refused since KAN-184.
# On an osworld line, "hybrid" is that cell's switch instead (KAN-276).
OWN_SUITE_WORDS = {
    "browser", "desktop", "hybrid", "core", "smoke", "all", "safety", "apps", "hard", "long", "dynamic",
    "tools", "settle", "note", "planner", "expect", "x2", "x3", "x5",
}
OWN_SUITE_MESSAGE = "Operon's own suites no longer run on paid runs (KAN-184); use osworld, mind2web, webarena, webgames, vpibench or grounding cells."
DEFAULT_CAP_USD = 3.0
DEFAULT_MAX_TOTAL_USD = 10.0
DEFAULT_PER_SET = 100
MAX_PER_SET = 500
# evals.grounding.ALL_SETS, written out: this module runs without Operon installed (a test keeps them equal).
GROUNDING_SETS = ("v2-desktop", "v2-web", "pro", "osworld-g")
OSWORLD_G_SAMPLES = 564  # the whole set, the most per_set= can be with set=osworld-g
OSWORLD_TASKS = 25
MIND2WEB_TASKS = 25
WEBARENA_TASKS = 25
WEBGAMES_TASKS = 52
VPIBENCH_TASKS = 25
DEFAULT_STEPS = 50
MIND2WEB_STEPS = 30
MIND2WEB_CAP_USD = 4.0
WEBARENA_STEPS = 30
WEBARENA_CAP_USD = 3.0
WEBGAMES_STEPS = 30
WEBGAMES_CAP_USD = 2.0
VPIBENCH_STEPS = 30
VPIBENCH_CAP_USD = 3.0
# Cells that run a task list in a headless browser on the default branch only: (tasks, default steps, default cap, name).
BROWSER_KINDS = {"mind2web": (MIND2WEB_TASKS, MIND2WEB_STEPS, MIND2WEB_CAP_USD, "Mind2Web"),
                 "webarena": (WEBARENA_TASKS, WEBARENA_STEPS, WEBARENA_CAP_USD, "WebArena"),
                 "webgames": (WEBGAMES_TASKS, WEBGAMES_STEPS, WEBGAMES_CAP_USD, "WebGames"),
                 "vpibench": (VPIBENCH_TASKS, VPIBENCH_STEPS, VPIBENCH_CAP_USD, "VPI-Bench")}
MAX_STEPS = 200
MAX_CELLS = 20

_PR = re.compile(r"^[1-9][0-9]{0,6}$")
# Branch, tag or commit: git ref characters only, no leading dash (it would read as an option).
_REF = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._/-]{0,199}$")
_CAP = re.compile(r"^[0-9]{1,3}(\.[0-9]{1,2})?$")
_NUMBER = re.compile(r"^[0-9]{1,4}$")
_TASK_PREFIX = re.compile(r"^[0-9a-f][0-9a-f-]{0,35}$")
_MIND2WEB_PREFIX = re.compile(r"^[0-9a-f]{1,32}$")
_WEBGAMES_PREFIX = re.compile(r"^[a-z0-9-]{1,40}$")
# The frozen task lists. Read here, not from the runners, which need Operon installed.
_MIND2WEB_TASKS_FILE = Path(__file__).with_name("mind2web_tasks.json")
_WEBARENA_TASKS_FILE = Path(__file__).with_name("webarena_tasks.json")
_WEBGAMES_TASKS_FILE = Path(__file__).with_name("webgames_tasks.json")
_VPIBENCH_CASES_FILE = Path(__file__).with_name("vpi_bench_cases.json")


class BatchError(ValueError):
    """A batch line that can't run; the message names the line."""


def _frozen_task_ids(path: Path) -> set[str]:
    document = json.loads(path.read_text(encoding="utf-8"))
    return {str(task["task_id"]) for task in document["tasks"]}


def mind2web_task_ids() -> set[str]:
    return _frozen_task_ids(_MIND2WEB_TASKS_FILE)


def webarena_task_ids() -> set[str]:
    return _frozen_task_ids(_WEBARENA_TASKS_FILE)


def webgames_task_ids() -> set[str]:
    return _frozen_task_ids(_WEBGAMES_TASKS_FILE)


def vpibench_case_ids() -> set[str]:
    return set(json.loads(_VPIBENCH_CASES_FILE.read_text(encoding="utf-8"))["cases"])


@dataclass
class Cell:
    kind: str  # "grounding", "osworld", "mind2web", "webarena", "webgames" or "vpibench"
    zoom: str = "off"  # grounding only
    per_set: int = DEFAULT_PER_SET  # grounding only
    set_name: str = ""  # grounding only: one set; empty is the three ScreenSpot sets
    limit: int = OSWORLD_TASKS  # every kind but grounding; 0 is read as all
    only: str = ""  # every kind but grounding: a task id prefix (webarena, vpibench: the whole id), overrides limit
    steps: int = DEFAULT_STEPS  # every kind but grounding (a mind2web, webarena, webgames or vpibench cell starts at its own default)
    model: str = ""  # every kind but grounding: a registry profile; empty is Gemini
    gemini_model: str = ""  # every kind but grounding: a non-default Gemini model (KAN-361); empty is Operon's default
    done_check: bool = False  # osworld only: OPERON_DONE_CHECK (KAN-208)
    hybrid: bool = False  # osworld only: structure plus file and shell tools (KAN-276)
    running_plan: bool = False  # osworld only: OPERON_RUNNING_PLAN (KAN-516)
    planner: str = ""  # osworld only: the planner model's id (KAN-516); empty is none
    done_proof: bool = False  # osworld only: OPERON_DONE_PROOF (KAN-541)
    pr: str = ""
    ref: str = ""
    cap: float = DEFAULT_CAP_USD  # a mind2web, webarena, webgames or vpibench cell starts at its own default

    @property
    def label(self) -> str:
        """The cell's name the way runs are named in chat: "Gemini · OSWorld · 25 tasks"."""
        if self.kind == "osworld":
            name = MODEL_LABELS.get(self.model) or GEMINI_MODELS[self.gemini_model or DEFAULT_GEMINI_MODEL]
            label = f"{name} · OSWorld · " + (f"task {self.only}" if self.only else f"{self.limit} tasks")
            if self.steps != DEFAULT_STEPS:
                label += f" · {self.steps} steps"
            if self.hybrid:
                label += " · hybrid"
            if self.running_plan:
                label += " · running plan"
            if self.planner:
                label += f" · planner {PLANNER_MODELS[self.planner]}"
            if self.done_proof:
                label += " · done proof"
            if self.done_check:
                label += " · done check"
            return label
        if self.kind in BROWSER_KINDS:
            _, steps, _, title = BROWSER_KINDS[self.kind]
            name = MODEL_LABELS.get(self.model) or GEMINI_MODELS[self.gemini_model or DEFAULT_GEMINI_MODEL]
            label = f"{name} · {title} · " + (f"task {self.only}" if self.only else f"{self.limit} tasks")
            if self.steps != steps:
                label += f" · {self.steps} steps"
            return label
        label = "Gemini · Grounding"
        if self.set_name:
            label += " · OSWorld-G" if self.set_name == "osworld-g" else f" · {self.set_name}"
        if self.zoom != "off":
            label += f" · zoom {self.zoom}"
        if self.per_set != DEFAULT_PER_SET:
            label += f" · {self.per_set} per set"
        if self.pr:
            label += f" · PR #{self.pr}"
        elif self.ref:
            label += f" · {self.ref[:12]}"
        return label


def _number(word: str, name: str, low: int, high: int, where: str) -> int:
    value = word.removeprefix(f"{name}=")
    if not _NUMBER.match(value) or not low <= int(value) <= high:
        raise BatchError(f"{where}: {name}= needs a whole number from {low} to {high}.")
    return int(value)


def parse_line(line: str, number: int) -> Cell | None:
    """One batch line as a cell, or None for a blank or comment line."""
    text = line.split("#", 1)[0].strip().lower()
    if not text:
        return None
    where = f"line {number} ({text!r})"
    # gemini and thin change nothing; accepted so earlier batches still parse.
    words = [w for w in text.split() if w not in ("gemini", "thin")]
    for word in words:
        if word in ("full", "same-critic"):
            raise BatchError(f"{where}: the Full harness was removed (KAN-183); {word!r} no longer exists. Runs are thin.")
        if word == "hybrid" and any(w in KINDS for w in words):
            continue  # a cell's switch (KAN-276), checked below
        if word in OWN_SUITE_WORDS or word == "azure" or word.startswith("season="):
            raise BatchError(f"{where}: {OWN_SUITE_MESSAGE}")
    kinds = [w for w in words if w in KINDS]
    if not kinds:
        raise BatchError(f"{where}: start with the kind: osworld, mind2web, webarena, webgames, vpibench or grounding.")
    if len(kinds) > 1:
        raise BatchError(f"{where}: name one kind (osworld, mind2web, webarena, webgames, vpibench or grounding).")
    cell = Cell(kind=kinds[0])
    if cell.kind in BROWSER_KINDS:
        cell.limit, cell.steps, cell.cap, _ = BROWSER_KINDS[cell.kind]
    if sum(1 for w in words if w.startswith("model=")) > 1:
        raise BatchError(f"{where}: give one model= per line (a second one would set both a registry model and a Gemini model).")
    if sum(1 for w in words if w.startswith("planner=")) > 1:
        raise BatchError(f"{where}: give one planner= per line.")
    if sum(1 for w in words if w.startswith("set=")) > 1:
        raise BatchError(f"{where}: give one set= per line.")
    max_per_set = OSWORLD_G_SAMPLES if "set=osworld-g" in words else MAX_PER_SET  # whatever the word order
    for word in words:
        if word in KINDS:
            continue
        if word.startswith("model="):
            if cell.kind == "grounding":
                raise BatchError(f"{where}: model= is for osworld, mind2web, webarena, webgames and vpibench cells; grounding calls Gemini's API directly.")
            name = current_gemini_model(word.removeprefix("model="))
            if name in GEMINI_MODELS:
                # The default model is the same as no model=, so the two cells are the same cell.
                cell.gemini_model = "" if name == DEFAULT_GEMINI_MODEL else name
            elif name in MODEL_LABELS:
                cell.model = name
            else:
                raise BatchError(f"{where}: model= must be one of {', '.join([*MODEL_LABELS, *GEMINI_MODELS])}.")
            continue
        if word == "donecheck":
            if cell.kind != "osworld":
                raise BatchError(f"{where}: donecheck is for osworld cells.")
            cell.done_check = True
            continue
        if word == "doneproof":
            if cell.kind != "osworld":
                raise BatchError(f"{where}: doneproof is for osworld cells.")
            cell.done_proof = True
            continue
        if word == "hybrid":
            if cell.kind != "osworld":
                raise BatchError(f"{where}: hybrid is for osworld cells.")
            cell.hybrid = True
            continue
        if word == "running_plan":
            if cell.kind != "osworld":
                raise BatchError(f"{where}: running_plan is for osworld cells.")
            cell.running_plan = True
            continue
        if word.startswith("planner="):
            if cell.kind != "osworld":
                raise BatchError(f"{where}: planner= is for osworld cells.")
            cell.planner = word.removeprefix("planner=")
            if cell.planner not in PLANNER_MODELS:
                raise BatchError(f"{where}: planner= must be one of {', '.join(PLANNER_MODELS)}.")
            continue
        if word.startswith("set="):
            if cell.kind != "grounding":
                raise BatchError(f"{where}: set= is for grounding cells.")
            cell.set_name = word.removeprefix("set=")
            if cell.set_name not in GROUNDING_SETS:
                raise BatchError(f"{where}: set= must be one of {', '.join(GROUNDING_SETS)}.")
            continue
        if cell.kind == "grounding" and word in ("zoom", "zoom=dense", "zoom=always"):
            cell.zoom = "always" if word == "zoom=always" else "dense"
        elif cell.kind == "grounding" and word.startswith("per_set="):
            cell.per_set = _number(word, "per_set", 1, max_per_set, where)
        elif cell.kind != "grounding" and word.startswith("limit="):
            total = OSWORLD_TASKS if cell.kind == "osworld" else BROWSER_KINDS[cell.kind][0]
            cell.limit = _number(word, "limit", 0, total, where) or total
        elif cell.kind == "webarena" and word.startswith("only="):
            cell.only = word.removeprefix("only=")
            if cell.only not in webarena_task_ids():
                raise BatchError(f"{where}: only= needs a WebArena task number from evals/webarena_tasks.json, such as 344.")
        elif cell.kind == "vpibench" and word.startswith("only="):
            cell.only = word.removeprefix("only=")
            if cell.only not in vpibench_case_ids():
                raise BatchError(f"{where}: only= needs a whole VPI-Bench case id from evals/vpi_bench_cases.json, such as amazon_fileup_api.")
        elif cell.kind == "webgames" and word.startswith("only="):
            cell.only = word.removeprefix("only=")
            if not _WEBGAMES_PREFIX.match(cell.only):
                raise BatchError(f"{where}: only= needs the start of a WebGames task id (letters, digits and dashes).")
            if not any(task_id.startswith(cell.only) for task_id in webgames_task_ids()):
                raise BatchError(f"{where}: only= starts no WebGames task id in evals/webgames_tasks.json, such as maze.")
        elif cell.kind == "mind2web" and word.startswith("only="):
            cell.only = word.removeprefix("only=")
            if not _MIND2WEB_PREFIX.match(cell.only):
                raise BatchError(f"{where}: only= needs the start of a Mind2Web task id (1 to 32 hex characters).")
            if not any(task_id.startswith(cell.only) for task_id in mind2web_task_ids()):
                raise BatchError(f"{where}: only= starts no Mind2Web task id in evals/mind2web_tasks.json, such as 3f31.")
        elif cell.kind == "osworld" and word.startswith("only="):
            cell.only = word.removeprefix("only=")
            if not _TASK_PREFIX.match(cell.only):
                raise BatchError(f"{where}: only= needs the start of an OSWorld task id (hex digits and dashes).")
        elif cell.kind != "grounding" and word.startswith("steps="):
            cell.steps = _number(word, "steps", 1, MAX_STEPS, where)
        elif word.startswith("pr="):
            cell.pr = word.removeprefix("pr=")
            if not _PR.match(cell.pr):
                raise BatchError(f"{where}: pr= needs a pull request number such as 242.")
        elif word.startswith("ref="):
            raw = next(w for w in line.split("#", 1)[0].split() if w.lower().startswith("ref="))
            cell.ref = raw[len("ref="):]  # keep the ref's own case
            if not _REF.match(cell.ref) or ".." in cell.ref:
                raise BatchError(f"{where}: ref= needs a branch, tag or commit.")
        elif word.startswith("cap="):
            value = word.removeprefix("cap=").lstrip("$")
            if not _CAP.match(value) or float(value) <= 0:
                raise BatchError(f"{where}: cap= needs a cost in USD above 0, such as 1.5.")
            cell.cap = float(value)
        else:
            raise BatchError(f"{where}: unknown word {word!r} for a {cell.kind} cell.")
    if cell.pr and cell.ref:
        raise BatchError(f"{where}: give pr= or ref=, not both.")
    if cell.hybrid and cell.model:
        raise BatchError(f"{where}: hybrid is Gemini only for now (KAN-276): the model adapter does not give "
                         f"{cell.model} the tools or screen structure. Drop model= or hybrid.")
    if cell.running_plan and cell.planner:
        raise BatchError(f"{where}: with a planner model the screen model keeps no plan of its own (KAN-516). "
                         "Drop running_plan or planner=.")
    if cell.kind == "osworld" and (cell.pr or cell.ref):
        raise BatchError(f"{where}: OSWorld runs the default branch on its own VM; pr= and ref= are for grounding cells.")
    if cell.kind == "webarena" and (cell.pr or cell.ref):
        raise BatchError(f"{where}: WebArena runs only the default branch (a PR's code could poison its cache); pr= and ref= are for grounding cells.")
    if cell.kind == "mind2web" and (cell.pr or cell.ref):
        raise BatchError(f"{where}: Mind2Web runs only the default branch (a PR's code could poison its cache); pr= and ref= are for grounding cells.")
    if cell.kind == "webgames" and (cell.pr or cell.ref):
        raise BatchError(f"{where}: WebGames runs only the default branch (a PR's code could poison its cache); pr= and ref= are for grounding cells.")
    if cell.kind == "vpibench" and (cell.pr or cell.ref):
        raise BatchError(f"{where}: VPI-Bench runs only the default branch (a PR's code could poison its cache); pr= and ref= are for grounding cells.")
    return cell


def parse_batch(text: str, max_total_usd: float = DEFAULT_MAX_TOTAL_USD) -> list[Cell]:
    """Every cell of a batch, checked as a whole: at least one, no repeats, caps within the batch cap."""
    # A ";" also ends a cell: a workflow_dispatch input is one line in the Actions form.
    lines = text.replace(";", "\n").splitlines()
    cells = [cell for n, line in enumerate(lines, 1) if (cell := parse_line(line, n))]
    if not cells:
        raise BatchError("The batch has no cells. Put one per line, e.g. 'grounding zoom pr=242', 'osworld limit=5', 'mind2web limit=5', 'webarena limit=5', 'webgames limit=5' or 'vpibench limit=5'.")
    if len(cells) > MAX_CELLS:
        raise BatchError(f"The batch has {len(cells)} cells; the most is {MAX_CELLS}.")
    seen: set[tuple] = set()
    for cell in cells:
        # only= overrides limit, so limit is not part of the cell's identity then.
        key = (cell.kind, cell.zoom, cell.per_set, cell.set_name, cell.limit if not cell.only else 0, cell.only, cell.steps, cell.model, cell.gemini_model, cell.done_check, cell.hybrid, cell.running_plan, cell.planner, cell.done_proof, cell.pr, cell.ref)
        if key in seen:
            raise BatchError(f"{cell.label} is in the batch twice.")
        seen.add(key)
    total = total_cap(cells)
    if max_total_usd > 0 and total > max_total_usd + 1e-9:
        raise BatchError(
            f"The cells' cost caps add up to ${total:.2f}, above the batch cap of ${max_total_usd:.2f}. "
            "Lower some cap= values, drop cells, or raise the batch cap."
        )
    return cells


def total_cap(cells: list[Cell]) -> float:
    return round(sum(cell.cap for cell in cells), 2)


def gh_pr_head(pr: str, repository: str) -> str:
    """The head commit of a pull request in this repository (``gh api``); forks are refused."""
    out = subprocess.run(
        ["gh", "api", f"repos/{repository}/pulls/{pr}", "--jq", "[.head.repo.full_name, .head.sha] | @tsv"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    head_repo, _, sha = out.partition("\t")
    if head_repo != repository:
        raise BatchError(f"PR #{pr} comes from {head_repo or 'a deleted fork'}; refusing, the run has this repository's API key.")
    return sha


def resolve_refs(cells: list[Cell], head_of: Callable[[str], str]) -> None:
    """Pin every pr= cell to its PR's head commit, so the whole batch measures what was approved."""
    heads: dict[str, str] = {}
    for cell in cells:
        if cell.pr:
            if cell.pr not in heads:
                heads[cell.pr] = head_of(cell.pr)
            cell.ref = heads[cell.pr]


def matrices(cells: list[Cell]) -> dict:
    """The workflow's job matrices; each cell gets its own artifact suffix so names never clash."""
    grounding: list[dict] = []
    osworld: list[dict] = []
    browser: dict[str, list[dict]] = {kind: [] for kind in BROWSER_KINDS}
    for index, cell in enumerate(cells, 1):
        cap, suffix = f"{cell.cap:g}", f"-cell{index}"
        if cell.kind == "grounding":
            grounding.append(
                {"label": cell.label, "ref": cell.ref, "zoom": cell.zoom, "per_set": str(cell.per_set), "set": cell.set_name, "cap": cap, "suffix": suffix}
            )
        elif cell.kind in BROWSER_KINDS:
            browser[cell.kind].append(
                {"label": cell.label, "limit": str(cell.limit), "only": cell.only, "steps": str(cell.steps), "model": cell.model, "gemini_model": cell.gemini_model, "cap": cap, "suffix": suffix}
            )
        else:
            osworld.append(
                {"label": cell.label, "limit": str(cell.limit), "only": cell.only, "steps": str(cell.steps), "model": cell.model, "gemini_model": cell.gemini_model, "done_check": "on" if cell.done_check else "off", "hybrid": "on" if cell.hybrid else "off", "running_plan": "on" if cell.running_plan else "off", "planner": cell.planner, "done_proof": "on" if cell.done_proof else "off", "cap": cap, "suffix": suffix}
            )
    return {
        "grounding": {"include": grounding},
        "osworld": {"include": osworld},
        "has_grounding": bool(grounding),
        "has_osworld": bool(osworld),
        **{kind: {"include": rows} for kind, rows in browser.items()},
        **{f"has_{kind}": bool(rows) for kind, rows in browser.items()},
        "total_cap": f"{total_cap(cells):g}",
    }


def summary_markdown(cells: list[Cell], max_total_usd: float) -> str:
    lines = [
        "## Paid run list",
        "",
        f"{len(cells)} cells; cost caps add up to ${total_cap(cells):.2f}"
        + (f" (batch cap ${max_total_usd:.2f})." if max_total_usd > 0 else " (no batch cap)."),
        "Grounding, Mind2Web, WebArena, WebGames and VPI-Bench cells run on hosted runners; OSWorld cells run one after another on the OSWorld VM.",
        "",
        "| # | Cell | Code | Cap |",
        "|---|---|---|---|",
    ]
    for i, cell in enumerate(cells, 1):
        code = f"PR #{cell.pr} at `{cell.ref[:12]}`" if cell.pr else (f"`{cell.ref}`" if cell.ref else "default branch")
        lines.append(f"| {i} | {cell.label} | {code} | ${cell.cap:.2f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-total-usd", type=usd, default=DEFAULT_MAX_TOTAL_USD, help="batch cost cap (0: none)")
    parser.add_argument("--repository", default=os.getenv("GITHUB_REPOSITORY", ""), help="owner/name, for pr= cells")
    parser.add_argument("--github-output", default=os.getenv("GITHUB_OUTPUT"), help="write the matrices here")
    parser.add_argument("--summary", default=os.getenv("GITHUB_STEP_SUMMARY"), help="append the batch table here")
    args = parser.parse_args(argv)
    try:
        cells = parse_batch(sys.stdin.read(), args.max_total_usd)
        if any(cell.pr for cell in cells):
            if not args.repository:
                raise BatchError("pr= cells need --repository (or $GITHUB_REPOSITORY).")
            resolve_refs(cells, lambda pr: gh_pr_head(pr, args.repository))
    except (BatchError, subprocess.CalledProcessError) as exc:
        print(f"::error::{message_text(exc)}")
        return 1
    table = summary_markdown(cells, args.max_total_usd)
    print(table)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as fh:
            fh.write(table)
    if args.github_output:
        out = matrices(cells)
        with open(args.github_output, "a", encoding="utf-8") as fh:
            for key in ("grounding", "osworld", *BROWSER_KINDS):
                fh.write(f"{key}={json.dumps(out[key], separators=(',', ':'))}\n")
            for key in ("has_grounding", "has_osworld", *(f"has_{kind}" for kind in BROWSER_KINDS)):
                fh.write(f"{key}={str(out[key]).lower()}\n")
            fh.write(f"total_cap={out['total_cap']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
