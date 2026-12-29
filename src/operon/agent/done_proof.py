"""Free check of a "done": admitted gaps, actions the log does not show (KAN-331) and cited steps (KAN-333).

No model call. The command line reads saved run folders. With ``OPERON_DONE_PROOF`` on, the loop
(``AgentLoop._check_done_proof``, KAN-332) calls :func:`check_proof` on the live run's log, and the
model is asked (:func:`proof_instruction`, KAN-333) to name the step that shows each part of the task.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple

from operon.agent.structure import ACT_ON_CONTROLS, READ_CONTROLS
from operon.agent.subtask_planner import REPORTED_REASON
from operon.agent.tools import HTTP_GET, LIST_DIR, READ_FILE, RUN_SHELL, WRITE_FILE
from operon.core.key_names import chord_names
from operon.core.secret_text import REDACTED, WITHHELD, mask_then_cut
from operon.core.settings import get_settings
from operon.models.execution import POINT_CLICKED, UPLOAD_CLICKED
from operon.models.policy import ActionType
from operon.models.verification import VerificationStatus

# Same literal as ``GAVE_UP_PREFIX`` in the model adapter. A gave-up stop is not a done.
GAVE_UP_PREFIX = "Model gave up: "
_DONE_WRAPPER = "Model says done (not checked; graders decide): "
_DETAIL_LIMIT = 200
_MAX_WORDS_BETWEEN = 6
_SUBJECT_WINDOW = 8
_NEGATION_WINDOW = 3

# Longest phrases are tried first at each spot so "re-check" is not also "check",
# and "did not" is not a second, shorter negation.
_NEGATIONS = (
    "could not",
    "unable to",
    "have not",
    "were not",
    "did not",
    "was not",
    "i'm not",
    "am not",
    "do not",
    "has not",
    "couldn't",
    "haven't",
    "weren't",
    "didn't",
    "wasn't",
    "cannot",
    "hasn't",
    "don't",
    "can't",
    "never",
    "without",
)
_GAP_VERBS = (
    "re-checking",
    "re-checked",
    "rechecking",
    "rechecked",
    "re-check",
    "getting to",
    "confirming",
    "completing",
    "recheck",
    "verifying",
    "reviewing",
    "finishing",
    "confirmed",
    "completed",
    "checking",
    "verified",
    "reviewed",
    "finished",
    "updating",
    "updated",
    "opening",
    "looking",
    "reading",
    "checked",
    "confirm",
    "complete",
    "verify",
    "review",
    "finish",
    "opened",
    "looked",
    "saving",
    "seeing",
    "update",
    "check",
    "saved",
    "get to",
    "open",
    "look",
    "save",
    "read",
    "seen",
    "see",
)
# Words between a negation and a gap verb that mean the clause is not an admission.
_GAP_BLOCKERS = frozenset({"need", "meant", "intend", "supposed"})
# ``but`` and ``and`` start a new clause. ``I did not change it but saved`` did save.
_COORDINATORS = frozenset({"but", "and"})
_LEFT_UNCHECKED = re.compile(r"\bleft\s+unchecked\b", re.IGNORECASE)
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_DOUBLE_QUOTED = re.compile(r'"([^"]*)"')
# An apostrophe between two letters (don't) stays inside the quote. The closer is a
# quote that is not followed by a letter.
_SINGLE_QUOTED = re.compile(r"(?<![A-Za-z])'((?:[A-Za-z]'[A-Za-z]|[^'])*)'(?![A-Za-z])")
_CLAUSE_BREAKS = frozenset(".!?;\n,")

_CLICK_FAMILY = frozenset(
    {"click", "double_click", "triple_click", "right_click", "press_key", "hotkey", "select"}
)
# A structure ``act_on_controls`` line for one control that did run (KAN-270).
_STRUCTURE_OK = re.compile(r"(?m)^(\S+)\s+(click|type|select):\s+ok\b", re.IGNORECASE)
# KAN-344: executors now record batch outcomes as typed fields on ExecutedAction (inner_failed_indexes,
# inner_stopped_indexes, typed_prefix_chars, stopped_before_typing). The three patterns below only read
# run files written before those fields existed; wording is built in executor/batch_detail.py.
# OSWorld stops between type chunks: only the first N characters were sent.
_TYPED_PREFIX = re.compile(r"after typing at least (\d+) of \d+ characters", re.IGNORECASE)
# A dialog stopped a nested batch at this child. Later siblings in that batch did not run.
_INNER_BATCH_STOP = re.compile(r"inner batch stopped at (\d+)", re.IGNORECASE)
# A nested batch failed at this child. That child did not finish; earlier siblings did.
_INNER_BATCH_FAIL = re.compile(r"inner batch failed at (\d+)", re.IGNORECASE)
# Past-tense claim verb, then the logged-action family that satisfies it.
_CLAIM_VERBS: tuple[tuple[str, str], ...] = (
    ("double-clicked", "click"),
    ("double clicked", "click"),
    ("navigated", "navigate"),
    ("launched", "launch"),
    ("selected", "click"),
    ("scrolled", "scroll"),
    ("pressed", "click"),
    ("clicked", "click"),
    ("dragged", "drag"),
    ("entered", "type"),
    ("opened", "open"),
    ("pasted", "type"),
    ("typed", "type"),
    ("wrote", "type"),
    ("saved", "save"),
)
_CLAIM_BY_PHRASE = dict(_CLAIM_VERBS)


@dataclass(frozen=True)
class LoggedAction:
    action_type: str
    text: str | None = None
    key: str | None = None
    tool: str | None = None
    # A desktop type pastes through the clipboard and leaves that text there. One that broke off may
    # have too: it is logged as "clipboard_lost", which proves no claim (KAN-428).
    replaces_clipboard: bool = False


@dataclass(frozen=True)
class DoneFinding:
    kind: Literal["admitted_gap", "unlogged_action", "no_step_cited", "step_not_in_run", "step_failed"]
    detail: str


@dataclass(frozen=True)
class DoneProof:
    run_id: str
    step_index: int | None
    message: str
    findings: tuple[DoneFinding, ...]

    @property
    def proven(self) -> bool:
        return not self.findings


def check_done(message: str, actions: Sequence[LoggedAction]) -> tuple[DoneFinding, ...]:
    """No model call. Empty when the done admits no gap and every claimed action is in the log."""
    actions = _with_pastes(actions)
    findings: list[DoneFinding] = []
    for clause in _clauses(message):
        if _admits_gap(clause):
            findings.append(DoneFinding("admitted_gap", _detail(clause)))
    # Claims stay in the sentence, so "I clicked, typed, and saved" keeps its subject.
    # Gap clauses still split on commas.
    for sentence in _sentences(message):
        findings.extend(_unlogged_claims(sentence, actions))
    return tuple(findings)


def unquoted(findings: Sequence[DoneFinding]) -> tuple[DoneFinding, ...]:
    """The findings with no words from the message: each keeps its kind (and the claim verb).

    For a message that holds a stored secret (KAN-433): the check straightens quotes and cuts at them, so a
    piece of the secret in a detail would no longer match the masker.
    """
    return tuple(
        DoneFinding(f.kind, "words left out, the message holds a [secret]")
        if f.kind == "admitted_gap"
        else DoneFinding(f.kind, f.detail.partition(' "')[0])
        if f.kind == "unlogged_action"
        else f  # the step findings are fixed phrases
        for f in findings
    )


def unproven_note(findings: Sequence[DoneFinding]) -> str:
    """One note for the model. Empty string when there are no findings."""
    if not findings:
        return ""
    parts = [
        f"admitted a gap ({finding.detail})"
        if finding.kind == "admitted_gap"
        else f"claimed an action the log does not show ({finding.detail})"
        if finding.kind == "unlogged_action"
        else finding.detail
        for finding in findings
    ]
    return "Unproven done: " + "; ".join(parts)


# KAN-333: with OPERON_DONE_PROOF on, the model is asked to say which step shows each part.
_PROOF_INSTRUCTION = (
    "When you finish, list each part of the task with the step number that shows it, for example "
    '"opened the page (step 2); typed the name (step 4); saved the file (step 6)". '
    "Cite only steps that worked, and say plainly about any part you could not do."
)
# Every backend counts its own turns: a Gemini prompt shows step_count only on some turns (the tool-response
# turns do not re-send it, Codex on #496), so a number derived from it could point at the wrong step. Each
# note also lists the steps that can be cited, so a miscount corrects itself.
_NUMBERING = " Steps are numbered from 1: count each turn you take, in order."
# KAN-364: where the done call has a ``proof_steps`` field, the steps are data, not prose.
_FIELD_INSTRUCTION = " Also list those step numbers in the proof_steps field of the call that finishes the task."
MAX_PROOF_STEPS = 50
# A step list: "step 3", "steps 2, 4 and 6", "steps 9-11". Two rules keep prose out of it (KAN-332):
# - Commas: after the plural "steps" a comma always separates ("steps 101,102,103", "steps 5,100"). After
#   the singular "step" a strict thousands number is one number ("step 1,000" is 1000, never 1 and 0).
# - Words: a later number joins the list (by ",", "&", "and", "-", "to", "through") only when it is not
#   followed by a noun-like word, so "In step 3, 5 files were saved" is [3] and "step 2 and 3 buttons" is [2].
#   A short list of verbs and joiners may follow ("steps 4 and 5 worked").
_AFTER_OK = (
    r"and|or|steps?|to|through|worked|succeeded|passed|ran|show|shows|showed|confirm|confirms|confirmed|"
    r"were|was|are|is|did|done|completed|complete|finished"
)
_JOIN = r"(?:,|&|\band\b|-|\u2013|\bto\b|\bthrough\b)"
_LATER = rf"\s*{_JOIN}\s*#?\d+(?!\d)(?!\s*(?!(?:{_AFTER_OK})\b)[A-Za-z])"
_STEP_NUMBERS = re.compile(
    rf"\b(?P<kw>steps?)\s*:?\s*#?\s*(?P<first>\d+(?:,\d{{3}}(?!\d))*)(?P<rest>(?:{_LATER})*)",
    re.IGNORECASE,
)
_LIST_ITEM = re.compile(r"(\d+)|(-|\u2013|\bto\b|\bthrough\b)", re.IGNORECASE)
_MAX_RANGE = 50
_MAX_DIGITS = 6


def proof_instruction() -> str:
    """The extra line for the model's instructions: empty (nothing changes) unless ``OPERON_DONE_PROOF`` is on.

    The same text for every backend: the model counts its own turns from 1 (see ``_NUMBERING``).
    """
    if not get_settings().done_proof:
        return ""
    return proof_text()


def proof_text(*, steps_field: bool = False) -> str:
    """The proof instruction itself, whatever the flag says (``task_suffix`` decides whether to add it)."""
    return "\n\n" + _PROOF_INSTRUCTION + _NUMBERING + (_FIELD_INSTRUCTION if steps_field else "")


def clean_proof_steps(value: object) -> list[int] | None:
    """A model's ``proof_steps`` made safe: ints only (no bools, no numeric strings), above 0, no repeats, at most 50.

    None when the model gave no list; an empty list when nothing in it was usable (the check then falls back to the prose).
    """
    if not isinstance(value, list | tuple):
        return None
    clean: list[int] = []
    for item in value:
        if isinstance(item, int) and not isinstance(item, bool) and item > 0 and item not in clean:
            clean.append(item)
        if len(clean) >= MAX_PROOF_STEPS:
            break
    return clean


def steps_cited(message: str, proof_steps: Sequence[int] | None = None) -> tuple[list[int], Literal["field", "prose"]]:
    """The cited steps and where they came from: the typed field when it holds any, else the prose parser (KAN-364)."""
    if proof_steps:
        return list(proof_steps), "field"
    return cited_steps(message), "prose"


def cited_steps(message: str) -> list[int]:
    """Step numbers named in a done message ("step 3", "steps 2, 4 and 6", "steps 2-4", "steps 1 through 3").

    In order, no repeats. Step 0 is never a step, a number over six digits is ignored (never raises),
    "step 1,000" is one number but "steps 101,102,103" is a list, and a range written backwards ("4-2") is read forwards. A range longer than
    50 steps keeps only its two ends, so one phrase cannot vouch for a long run of steps.
    """
    found: list[int] = []

    def add(number: int) -> None:
        if number > 0 and number not in found:
            found.append(number)

    for match in _STEP_NUMBERS.finditer(message):
        pending: int | None = None  # a number not yet added: a range word may follow it
        joined = False
        first = match.group("first")
        if match.group("kw").lower() == "steps" or not re.fullmatch(r"\d{1,3}(?:,\d{3})+", first):
            first = first.replace(",", " , ")  # a comma list: each group is a step
        else:
            first = first.replace(",", "")  # "step 1,000" is one number
        for token in _LIST_ITEM.finditer(first + match.group("rest")):
            if token.group(2):
                joined = pending is not None
                continue
            digits = token.group(1)
            number = int(digits) if len(digits) <= _MAX_DIGITS else None
            if joined and pending is not None and number is not None:
                low, high = sorted((pending, number))
                if high - low <= _MAX_RANGE:
                    for between in range(low, high + 1):
                        add(between)
                else:
                    add(pending)
                    add(number)
                pending = None
            else:
                if pending is not None:
                    add(pending)
                pending = number
            joined = False
        if pending is not None:
            add(pending)
    return found


def steps_hint(steps: dict[int, bool], current_step: int) -> str:
    """Names this done's step number and the steps that can be cited, so a miscount can be put right."""
    good = sorted(number for number, ok in steps.items() if ok and number < current_step)
    listed = ", ".join(str(n) for n in good) if good else "none yet"
    return f"This done is step {current_step}. Steps that worked and can be cited: {listed}."


def check_steps(
    message: str, steps: dict[int, bool], current_step: int, proof_steps: Sequence[int] | None = None
) -> tuple[DoneFinding, ...]:
    """Each cited step must be an earlier step of this run that succeeded; at least one must be cited.

    ``steps`` maps a logged step number to whether it can be cited (it ran, succeeded and showed
    something: see :func:`read_rows`). The done's own step
    (``current_step``) is not evidence of anything. ``proof_steps`` (the done call's typed field) is read first;
    the prose parser :func:`cited_steps` is only the fallback (KAN-364).
    """
    cited, _ = steps_cited(message, proof_steps)
    if not cited:
        return (
            DoneFinding(
                "no_step_cited",
                "the done message does not say which step shows each part of the task; list each part with its step number",
            ),
        )
    findings: list[DoneFinding] = []
    for number in cited:
        if number >= current_step or number not in steps:
            findings.append(DoneFinding("step_not_in_run", f"step {number} is not an earlier step of this run"))
        elif not steps[number]:
            findings.append(DoneFinding("step_failed", f"step {number} did not succeed, so it does not show anything"))
    return tuple(findings)


def check_proof(
    message: str,
    actions: Sequence[LoggedAction],
    steps: dict[int, bool],
    current_step: int,
    proof_steps: Sequence[int] | None = None,
) -> tuple[DoneFinding, ...]:
    """:func:`check_done` plus :func:`check_steps`; empty when the done is proven."""
    return (*check_done(message, actions), *check_steps(message, steps, current_step, proof_steps))


# KAN-365: whether a step of this kind can be proof, decided once per action type and per tool.
# A new ActionType or tool name has no entry until someone decides (a test fails), so a new look or
# read-only call is never counted as proof by default. A read of a file or a page stays citable: a
# read can prove a check was made. A batch is judged by the children that ran, not by this entry.
CAN_BE_PROOF_BY_ACTION: dict[ActionType, bool] = {
    ActionType.BATCH: True,
    ActionType.CLICK: True,
    ActionType.DOUBLE_CLICK: True,
    ActionType.TRIPLE_CLICK: True,
    ActionType.RIGHT_CLICK: True,
    ActionType.TYPE: True,
    ActionType.SELECT: True,
    ActionType.PRESS_KEY: True,
    ActionType.NAVIGATE: True,
    ActionType.WAIT: False,
    ActionType.WAIT_FOR_USER: False,
    ActionType.STOP: False,
    ActionType.LAUNCH_APP: True,
    ActionType.HOTKEY: True,
    ActionType.DRAG: True,
    ActionType.SCROLL: True,
    ActionType.HOVER: False,
    ActionType.READ_CLIPBOARD: True,
    ActionType.WRITE_CLIPBOARD: True,
    ActionType.SCREENSHOT_REGION: False,
    ActionType.UPLOAD_FILE: True,
    ActionType.UPLOAD_FILE_NATIVE: True,
    ActionType.READ_TEXT: True,
    ActionType.TOOL: True,
}
CAN_BE_PROOF_BY_TOOL: dict[str, bool] = {
    READ_FILE: True,
    LIST_DIR: True,
    WRITE_FILE: True,
    RUN_SHELL: True,
    HTTP_GET: True,
    READ_CONTROLS: False,
    ACT_ON_CONTROLS: True,
}


def _held_for_user(executed: Any) -> bool:
    """The hand-over row: the held action did not run, so it is no proof."""
    flag = _read(executed, "handed_over")
    if isinstance(flag, bool):
        return flag
    # Fallback for run files from before the typed flag (KAN-365).
    detail = _read(executed, "detail")
    return isinstance(detail, str) and detail.startswith("Paused for user:")


def _leaf_shows(action: Any) -> bool:
    """Whether one action (a batch: any child) can be proof. Nested batches count in full."""
    if not isinstance(action, dict):
        return False
    action_type = action.get("action_type")
    if action_type == "batch":
        children = action.get("actions")
        return isinstance(children, list) and any(_leaf_shows(child) for child in children)
    if action_type == "tool":
        return CAN_BE_PROOF_BY_TOOL.get(str(action.get("tool")), True)
    try:
        return CAN_BE_PROOF_BY_ACTION.get(ActionType(str(action_type)), True)
    except ValueError:
        # A type from a newer or older run file than this code knows.
        return True


def _level_shows(batch: Any, indexes: list[int], *, stopped: bool) -> bool:
    """Whether the children of a nested batch that ran include one that can be proof.

    ``indexes`` are the ``inner batch stopped/failed at N`` marks, inside out (the last one indexes
    this batch). A stop keeps the child it names; a failure drops it, except for its deeper marks.
    """
    children = batch.get("actions") if isinstance(batch, dict) else None
    if not isinstance(children, list):
        return False
    if not indexes or isinstance(indexes[-1], bool) or indexes[-1] < 0:
        return any(_leaf_shows(child) for child in children)
    index = indexes[-1]
    deeper = indexes[:-1]
    for position, child in enumerate(children[: index + 1]):
        if position < index:
            if _leaf_shows(child):
                return True
        elif isinstance(child, dict) and child.get("action_type") == "batch" and deeper:
            if _level_shows(child, deeper, stopped=stopped):
                return True
        elif stopped and _leaf_shows(child):
            return True
    return False


def _batch_shows(executed: dict[str, Any], action: dict[str, Any]) -> bool:
    """A batch can be proof only if a child that actually ran can be (not only waits and looks)."""
    children = _ran_children(executed, action) or []
    stopping = _indexed_child(executed, action)
    nested_stop = isinstance(stopping, dict) and stopping.get("action_type") == "batch"
    # A nested batch the outer one stopped on is judged below, by how far it got.
    if any(_leaf_shows(child) for child in children if not (nested_stop and child is stopping)):
        return True
    if isinstance(stopping, dict) and stopping.get("action_type") == "batch":
        if executed.get("success") is True:
            return _level_shows(stopping, _stop_indexes(executed), stopped=True)
        marks = _fail_indexes(executed)
        return bool(marks) and _level_shows(stopping, marks, stopped=False)
    return False


def _shows_something(row: dict[str, Any]) -> bool:
    """False for a step that cannot be proof even though its row says the action succeeded.

    A stop (a done the check or the model check sent back, or a give-up), a wait or hand-over, a
    look (hover, screenshot_region), a read-only structure call (``read_controls``), a fresh-look
    skip, a batch none of whose children that ran can be proof, and any step whose verification
    was not a success (a done the independent check rejected) show nothing.
    """
    verification = row.get("verification_result")
    if isinstance(verification, dict) and verification.get("status") != "success":
        return False
    executed = row.get("executed_action")
    if not isinstance(executed, dict) or executed.get("failure_category") == "stale_target_before_action":
        return False
    action = executed.get("action")
    if not isinstance(action, dict) or _stop_outcome(row)[0] or _held_for_user(executed):
        return False
    if action.get("action_type") == "batch":
        return _batch_shows(executed, action)
    return _leaf_shows(action)


# KAN-257: rows of run.jsonl that are not steps (a start or an end row).
_NON_STEP_ROWS = frozenset({"run_start", "run_end"})


def read_rows(rows: Sequence[Any]) -> tuple[list[LoggedAction], dict[int, bool]]:
    """The actions the step rows show, and which steps may be cited as proof (they ran and succeeded).

    A step that shows nothing never counts as proof, though its row may say success: see
    :func:`_shows_something` (a stop, a wait, a read-only structure call, a fresh-look skip, a step whose
    verification was not a success).
    """
    actions: list[LoggedAction] = []
    steps: dict[int, bool] = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("record_type") in _NON_STEP_ROWS:
            continue
        actions.extend(_actions_in_row(row))
        index = row.get("step_index")
        executed = row.get("executed_action")
        if isinstance(index, int) and isinstance(executed, dict):
            steps[index] = executed.get("success") is True and _shows_something(row)
    return actions, steps


def load_rows(run_log: Path) -> list[Any]:
    """The rows of a ``run.jsonl`` file. Empty when no file yet; a bad line is skipped."""
    try:
        text = Path(run_log).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    rows: list[Any] = []
    # not splitlines(): it also breaks a row at characters such as U+2028, which JSON keeps as they are
    for line in text.split("\n"):
        try:
            rows.append(json.loads(line)) if line.strip() else None
        except json.JSONDecodeError:
            continue
    return rows


def merge_rows(memory: Sequence[Any], persisted: Sequence[Any]) -> list[Any]:
    """Rows of a run from memory plus the file, one per step index, oldest step first.

    A resumed run's memory holds only the steps after the restart; the file holds all. For a step
    in both, the in-memory row wins (the file's writer may lag).
    """
    by_index: dict[int, Any] = {}
    for row in (*persisted, *memory):
        if isinstance(row, dict) and isinstance(row.get("step_index"), int) and row.get("record_type") not in _NON_STEP_ROWS:
            by_index[row["step_index"]] = row
    return [by_index[index] for index in sorted(by_index)]


def read_log(run_log: Path) -> tuple[list[LoggedAction], dict[int, bool]]:
    """:func:`read_rows` over a ``run.jsonl`` file. Empty when no file yet."""
    return read_rows(load_rows(run_log))


def read_run(run_dir: Path) -> DoneProof | None:
    """None when the folder has no done (gave up, max steps, or no stop). Raises FileNotFoundError if run.jsonl is missing."""
    root = Path(run_dir)
    text = (root / "run.jsonl").read_text(encoding="utf-8")
    actions: list[LoggedAction] = []
    done_message: str | None = None
    done_step: int | None = None
    # not splitlines(), as in load_rows
    for line in text.split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            continue
        if _terminal_failure(row):
            # A max-step or crash row is the run's end. An earlier done does not stand.
            done_message = None
            done_step = None
            continue
        if row.get("record_type") in _NON_STEP_ROWS:
            continue
        actions.extend(_actions_in_row(row))
        if _subtask_report(row):
            continue
        kind, message = _stop_outcome(row)
        if kind == "gave_up":
            # A later give-up is the run's end. An earlier done does not stand.
            done_message = None
            done_step = None
            continue
        if kind != "done" or sent_back(row.get("verification_result")):
            continue
        done_message = message
        step_index = row.get("step_index")
        done_step = step_index if isinstance(step_index, int) else None
    if done_message is None:
        return None
    return DoneProof(
        run_id=root.name,
        step_index=done_step,
        message=done_message,
        findings=check_done(done_message, actions),
    )


def iter_runs(path: Path) -> list[Path]:
    """The run folder, or each child that has run.jsonl."""
    root = Path(path)
    if (root / "run.jsonl").is_file():
        return [root]
    if not root.is_dir():
        return []
    children = [
        child
        for child in root.iterdir()
        if child.is_dir() and (child / "run.jsonl").is_file()
    ]
    children.sort(key=lambda child: child.name)
    return children


def main(argv: Sequence[str] | None = None) -> int:
    """Print one line per finding and a summary. Exit 2 when no run folder was found."""
    parser = argparse.ArgumentParser(
        prog="operon.agent.done_proof",
        description="Report unproven done messages in saved run folders.",
    )
    parser.add_argument("paths", nargs="+", type=Path)
    parsed = parser.parse_args(list(argv) if argv is not None else None)
    dones = 0
    flagged = 0
    ok = 0
    no_done = 0
    found = 0
    for raw in parsed.paths:
        run_dir = Path(str(raw))
        runs = iter_runs(run_dir)
        if not runs:
            print(f"ERROR {run_dir}: run.jsonl not found")
            continue
        for run in runs:
            found += 1
            try:
                proof = read_run(run)
            except FileNotFoundError as exc:
                print(f"ERROR {run}: {exc}")
                continue
            except json.JSONDecodeError as exc:
                print(f"ERROR {run}: {exc}")
                continue
            if proof is None:
                print(f"NO-DONE {run.name}")
                no_done += 1
                continue
            dones += 1
            step = proof.step_index if proof.step_index is not None else "?"
            if proof.findings:
                flagged += 1
                for finding in proof.findings:
                    print(f"FLAG {proof.run_id} step {step}: {finding.kind}: {finding.detail}")
            else:
                ok += 1
                print(f"OK {proof.run_id} step {step}")
    print(f"dones={dones} flagged={flagged} ok={ok} no_done={no_done}")
    return 0 if found else 2


def _normalize(message: str) -> str:
    return (
        message.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )


def _sentences(message: str) -> list[str]:
    """Split on sentence punctuation only, so a comma list stays one claim."""
    return _split(message, frozenset(".!?;\n"))


def _clauses(message: str) -> list[str]:
    """Split on sentence punctuation and commas.

    A comma is a clause break so each admitted gap in one sentence is its own finding.
    The Nov 25 done joins two gaps with ", and"; that "and" is the join, not part of
    the next clause. Commas inside double quotes stay.
    """
    return _split(message, _CLAUSE_BREAKS)


def _opens_single_quote(text: str, index: int) -> bool:
    """A quotation mark, not an apostrophe in ``didn't`` or ``model's``."""
    if text[index] != "'":
        return False
    if index > 0 and text[index - 1].isalpha():
        return False
    return index + 1 < len(text) and text[index + 1] != "'"


def _split(message: str, breaks: frozenset[str]) -> list[str]:
    text = _normalize(message)
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    in_single = False
    index = 0
    limit = len(text)
    while index < limit:
        char = text[index]
        if char == '"' and not in_single:
            in_quotes = not in_quotes
            buf.append(char)
            index += 1
            continue
        if char == "'" and not in_quotes:
            if in_single:
                # don't: the apostrophe is between letters, so the quote is still open.
                prev_letter = index > 0 and text[index - 1].isalpha()
                next_letter = index + 1 < limit and text[index + 1].isalpha()
                if not (prev_letter and next_letter):
                    in_single = False
                buf.append(char)
                index += 1
                continue
            if _opens_single_quote(text, index):
                in_single = True
                buf.append(char)
                index += 1
                continue
        if not in_quotes and not in_single and char in breaks:
            # example.com and report.txt keep their dots. A sentence still ends at ". ".
            if char == "." and index + 1 < limit and not text[index + 1].isspace():
                buf.append(char)
                index += 1
                continue
            parts.append("".join(buf))
            buf = []
            index += 1
            if char == ",":
                join = re.match(r"\s*and\b", text[index:], re.IGNORECASE)
                if join is not None:
                    index += join.end()
            continue
        buf.append(char)
        index += 1
    parts.append("".join(buf))
    return [part.strip() for part in parts if part.strip()]


def _detail(clause: str) -> str:
    return mask_then_cut(" ".join(clause.split()), _DETAIL_LIMIT)


def _word_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def _scan(text: str, phrases: Sequence[str]) -> list[tuple[int, int, str]]:
    """Non-overlapping phrase matches, longest phrase first, on word boundaries."""
    ordered = sorted(phrases, key=len, reverse=True)
    found: list[tuple[int, int, str]] = []
    index = 0
    limit = len(text)
    while index < limit:
        if index > 0 and _word_char(text[index - 1]):
            index += 1
            continue
        matched: tuple[int, int, str] | None = None
        for phrase in ordered:
            end = index + len(phrase)
            if end > limit or text[index:end].lower() != phrase:
                continue
            if end < limit and _word_char(text[end]):
                continue
            matched = (index, end, phrase)
            break
        if matched is None:
            index += 1
            continue
        found.append(matched)
        index = matched[1]
    return found


def _words_between(text: str, start: int, end: int) -> list[str]:
    return _WORD.findall(text[start:end])


def _without_quotes(text: str) -> str:
    """The clause with quoted spans blanked, so typed words are not an admission."""
    spans = _quoted_spans(text)
    if not spans:
        return text
    chars = list(text)
    for start, end in spans:
        for index in range(start, min(end, len(chars))):
            chars[index] = " "
    return "".join(chars)


def _admits_gap(clause: str) -> bool:
    visible = _without_quotes(clause)
    unchecked = _LEFT_UNCHECKED.search(visible)
    if unchecked is not None and not _phrase_is_negated(visible[: unchecked.start()]):
        return True
    negations = _scan(visible, _NEGATIONS)
    verbs = _scan(visible, _GAP_VERBS)
    for _neg_start, neg_end, _neg in negations:
        for verb_start, _verb_end, _verb in verbs:
            if verb_start < neg_end:
                continue
            between = _words_between(visible, neg_end, verb_start)
            if len(between) > _MAX_WORDS_BETWEEN:
                continue
            if any(word.lower() in _GAP_BLOCKERS for word in between):
                continue
            if any(word.lower() in _COORDINATORS for word in between):
                continue
            # "I have not only opened it but also reviewed it" affirms both verbs.
            if (
                between
                and between[0].lower() == "only"
                and "but also" in visible[neg_end:].lower()
            ):
                continue
            # "could not see any errors" says none were there, not that a check was skipped.
            if _observes_no_problems(visible, _verb, _verb_end):
                continue
            return True
    return False


_SEEING_VERBS = frozenset({"see", "seeing", "seen", "saw"})
_PROBLEM_WORDS = frozenset({"error", "errors", "issue", "issues", "problem", "problems"})


def _observes_no_problems(visible: str, verb: str, verb_end: int) -> bool:
    """A look that found no errors, issues, or problems is not an admission of skipped work."""
    if verb not in _SEEING_VERBS:
        return False
    window = [word.lower() for word in _WORD.findall(visible[verb_end:])[:5]]
    if not window or window[0] not in {"any", "no"}:
        return False
    return any(word in _PROBLEM_WORDS for word in window[1:4])


def _is_first_person(word: str) -> bool:
    """``I``, ``we``, and the contractions ``I've`` and ``We've``."""
    lowered = word.lower().replace("\u2019", "'")
    return lowered in {"i", "we"} or lowered.startswith(("i'", "we'"))


def _is_negation_word(word: str) -> bool:
    lowered = word.lower()
    return lowered in {"not", "never", "without"} or "n't" in lowered


def _phrase_is_negated(before: str) -> bool:
    """True when ``nothing``, ``no``, or another negation sits just before a phrase."""
    tail = [word.lower() for word in _WORD.findall(before)[-6:]]
    return any(word in {"nothing", "no", "not", "never", "without"} or "n't" in word for word in tail)


def _terminal_failure(row: dict[str, Any]) -> bool:
    """A ``run_end`` or pre-step row that ended the run as a failure, not a success."""
    kind = row.get("record_type")
    if kind == "pre_step_failure":
        return True
    # A run_end a step wrote as its own ending (``in_step``) follows that step's row, and the done in
    # it stands. Rows without the field are older files: they keep the old meaning (ended outside a step).
    return kind == "run_end" and row.get("in_step") is not True and row.get("status") in {"failed", "cancelled"}


def _subtask_report(row: dict[str, Any]) -> bool:
    """A stop that only reported a subtask to the planner model (KAN-396): the run went on."""
    verification = row.get("verification_result")
    reason = verification.get("reason") if isinstance(verification, dict) else None
    return isinstance(reason, str) and reason.startswith(REPORTED_REASON)


def sent_back(verification: Any) -> bool:
    """True when a stop's verification sent the done back (KAN-442), so the run went on. Takes the saved row's
    dict or the loaded result. Ask only about a stop: a failed click is UNCERTAIN too, and so is a subtask report."""
    get = verification.get if isinstance(verification, Mapping) else lambda name: getattr(verification, name, None)
    # Both: a saved SUCCESS can carry stop_condition_met False.
    return get("status") == VerificationStatus.UNCERTAIN and get("stop_condition_met") is False


def _affirms_not_only(clause: str, verb_start: int) -> bool:
    """``not only opened ... but also saved`` affirms both verbs."""
    before = [word.lower() for word in _WORD.findall(_without_quotes(clause)[:verb_start])]
    if len(before) < 2:
        return False
    after = _without_quotes(clause)[verb_start:].lower()
    if before[-2:] == ["not", "only"] and "but also" in after:
        return True
    return before[-2:] == ["but", "also"] and any(
        before[index : index + 2] == ["not", "only"] for index in range(len(before) - 1)
    )


def _after_coordinator(words: list[str]) -> list[str]:
    """Words after the last ``but`` or ``and``. A negation does not cross that word."""
    last = -1
    for index, word in enumerate(words):
        if word.lower() in _COORDINATORS:
            last = index
    if last < 0:
        return words
    return words[last + 1 :]


def _is_first_person_claim(clause: str, verb_start: int) -> bool:
    # Quoted words are not the subject's negation: ``I typed "not" and clicked``.
    words = _WORD.findall(_without_quotes(clause)[:verb_start])
    affirmative = _affirms_not_only(clause, verb_start)
    # "but also saved" sits further from "I" than the usual window.
    # A coordinator keeps the subject from before it: ``I did not click but saved``.
    scoped = _after_coordinator(words)
    window = words if affirmative or scoped is not words else words[-_SUBJECT_WINDOW:]
    if not any(_is_first_person(word) for word in window):
        return False
    if affirmative:
        return True
    return not any(_is_negation_word(word) for word in scoped[-_NEGATION_WINDOW:])


# A quote after "into the" and before "field" or "box" names the control, not the typed text.
_PLACE_PREPS = frozenset({"into", "in", "on", "to"})
_PLACE_WORDS = frozenset({"field", "box", "button", "menu", "dialog", "window", "bar", "column", "cell"})


def _type_quotes(region: str) -> list[str]:
    """Quotes that name what was typed. A later quoted control label is not one of them."""
    found: list[str] = []
    for start, end in sorted(_quoted_spans(region)):
        quote = region[start + 1 : end - 1]
        if not quote.strip():
            continue
        before = [word.lower() for word in _WORD.findall(region[:start])]
        after = [word.lower() for word in _WORD.findall(region[end:])]
        if any(word in _PLACE_PREPS for word in before[-4:]) and after and after[0] in _PLACE_WORDS:
            continue
        found.append(quote)
    return found


def _type_quote_missing(quotes: Sequence[str], actions: Sequence[LoggedAction]) -> str | None:
    texts = [
        _normalize(action.text).lower()
        for action in actions
        if action.action_type == "type" and action.text is not None
    ]
    for quote in quotes:
        needle = _normalize(quote).lower()
        if not any(needle in text for text in texts):
            return quote
    return None


def _quoted_spans(text: str) -> list[tuple[int, int]]:
    """Spans of quoted text, including the quote marks. Verbs inside them are not claims."""
    spans = [(match.start(), match.end()) for match in _DOUBLE_QUOTED.finditer(text)]
    spans.extend((match.start(), match.end()) for match in _SINGLE_QUOTED.finditer(text))
    return spans


def _in_quote(spans: Sequence[tuple[int, int]], start: int, end: int) -> bool:
    return any(start < quote_end and end > quote_start for quote_start, quote_end in spans)


def _claim_verbs(clause: str) -> list[tuple[int, int, str]]:
    """Claim verbs outside quotes. ``I typed "clicked"`` is one type claim, not a click."""
    spans = _quoted_spans(clause)
    return [match for match in _scan(clause, tuple(_CLAIM_BY_PHRASE)) if not _in_quote(spans, match[0], match[1])]


def _claim_region(clause: str, verb_end: int, verbs: Sequence[tuple[int, int, str]]) -> str:
    """Text after this claim verb and before the next one outside quotes.

    A quote that belongs to a later verb (``clicked "Save"`` after ``typed "hello"``)
    is not part of the typing claim. A verb inside the quote stays in the region so
    the typed text is still checked.
    """
    later = [verb for verb in verbs if verb[0] >= verb_end]
    end = later[0][0] if later else len(clause)
    return clause[verb_end:end]


def _family_satisfied(family: str, region: str, actions: Sequence[LoggedAction]) -> bool:
    if family == "open":
        return any(
            action.action_type in _CLICK_FAMILY or action.action_type in {"navigate", "launch_app"}
            for action in actions
        )
    if family == "click":
        return any(action.action_type in _CLICK_FAMILY for action in actions)
    if family == "type":
        if not any(action.action_type == "type" for action in actions):
            return False
        return _type_quote_missing(_type_quotes(region), actions) is None
    if family == "save":
        return any(
            action.action_type == "write_file"
            or (
                action.action_type in {"hotkey", "press_key"}
                and action.key is not None
                and _is_save_shortcut(action.key)
            )
            for action in actions
        )
    if family == "launch":
        return any(action.action_type == "launch_app" for action in actions)
    if family == "scroll":
        return any(action.action_type == "scroll" for action in actions)
    if family == "drag":
        return any(action.action_type == "drag" for action in actions)
    if family == "navigate":
        return any(action.action_type == "navigate" for action in actions)
    return False


def _claim_detail(verb: str, family: str, region: str, actions: Sequence[LoggedAction]) -> str:
    if family == "type":
        missing = _type_quote_missing(_type_quotes(region), actions)
        if missing is not None:
            return f'claimed {verb} "{missing}"'
    return f"claimed {verb}"


def _unlogged_claims(clause: str, actions: Sequence[LoggedAction]) -> list[DoneFinding]:
    findings: list[DoneFinding] = []
    verbs = _claim_verbs(clause)
    for verb_start, verb_end, verb in verbs:
        if not _is_first_person_claim(clause, verb_start):
            continue
        family = _CLAIM_BY_PHRASE[verb]
        region = _claim_region(clause, verb_end, verbs)
        if _family_satisfied(family, region, actions):
            continue
        findings.append(
            DoneFinding("unlogged_action", _claim_detail(verb, family, region, actions))
        )
    return findings


def _chord_has(action: LoggedAction, letter: str) -> bool:
    """True for Ctrl/Command plus ``letter``, including extra modifiers. A bare letter is not."""
    if action.action_type not in {"hotkey", "press_key"} or not action.key:
        return False
    names = chord_names(action.key)
    return letter in names and ("ctrl" in names or "win" in names)


def _is_paste_shortcut(action: LoggedAction) -> bool:
    """Ctrl/Command+V. A bare v is not a paste."""
    return _chord_has(action, "v")


def _is_copy_or_cut(action: LoggedAction) -> bool:
    """Ctrl/Command+C or +X. The selection replaces the clipboard, and the new text is not in the log."""
    return _chord_has(action, "c") or _chord_has(action, "x")


def _with_pastes(actions: Sequence[LoggedAction]) -> list[LoggedAction]:
    """A paste shortcut types whatever this run last copied, once that copy succeeded.

    A later type may have pasted through the clipboard and left its own text there.
    Ctrl+C and Ctrl+X replace it with a selection the log does not record.
    The copied text is then no longer known, so the paste is not evidence of it.
    """
    clipboard: str | None = None
    pasted: list[LoggedAction] = []
    for action in actions:
        if action.replaces_clipboard or _is_copy_or_cut(action):
            clipboard = None
        if action.action_type == "write_clipboard" and action.text is not None:
            clipboard = action.text
        elif clipboard is not None and _is_paste_shortcut(action):
            pasted.append(LoggedAction("type", text=clipboard))
    if not pasted:
        return list(actions)
    return [*actions, *pasted]


def _is_save_shortcut(key: str) -> bool:
    """Ctrl/Command+S, including extra modifiers. Escape, Backspace, Shift+Tab and a bare s are not."""
    names = chord_names(key)
    return "s" in names and ("ctrl" in names or "win" in names)


def _stop_outcome(row: dict[str, Any]) -> tuple[str, str]:
    """``("done", message)``, ``("gave_up", "")``, or ``("", "")`` when the row is not a stop."""
    policy = row.get("policy_decision")
    if not isinstance(policy, dict):
        return "", ""
    action = policy.get("action")
    if not isinstance(action, dict) or action.get("action_type") != "stop":
        return "", ""
    rationale = policy.get("rationale")
    closing = rationale if isinstance(rationale, str) else ""
    if closing.startswith(GAVE_UP_PREFIX):
        return "gave_up", ""
    # The model adapter stores the thought in the rationale and the done answer in
    # action.text. Same join as AgentLoop._check_done_claim.
    action_text = action.get("text")
    text = action_text if isinstance(action_text, str) else ""
    if text and text not in closing:
        closing = f"{closing} {text}".strip()
    plan_answer = row.get("plan_answer")  # KAN-388: the stripped plan's ANSWER line, as in the live check
    if isinstance(plan_answer, str) and plan_answer and plan_answer not in closing:
        closing = f"{closing} {plan_answer}".strip()
    message = closing.strip()
    if message.startswith(_DONE_WRAPPER):
        message = message[len(_DONE_WRAPPER) :].strip()
    return "done", message


def _collect_action(action: Any, found: list[LoggedAction]) -> None:
    if not isinstance(action, dict):
        return
    children = action.get("actions")
    if isinstance(children, list):
        for child in children:
            _collect_action(child, found)
    action_type = action.get("action_type")
    if not isinstance(action_type, str) or action_type in {"", "stop", "batch"}:
        return
    text = action.get("text")
    key = action.get("key")
    tool = action.get("tool")
    found.append(
        LoggedAction(
            action_type=action_type,
            text=text if isinstance(text, str) else None,
            key=key if isinstance(key, str) else None,
            tool=tool if isinstance(tool, str) else None,
            replaces_clipboard=action_type == "type",
        )
    )


def _ran_children(executed: dict[str, Any], action: dict[str, Any]) -> list[Any] | None:
    """Direct batch children that ran, or None when ``action`` is not a batch.

    ``batch_failed_index`` is the child a batch stopped on. A failed or missing ``success``
    means that child did not run; a success means it did (a dialog opened). Same cutoff as
    ``count_channels``.
    """
    if action.get("action_type") != "batch":
        return None
    children = action.get("actions")
    if not isinstance(children, list):
        return []
    index = executed.get("batch_failed_index")
    if isinstance(index, int) and not isinstance(index, bool):
        success = executed.get("success") is True
        stop = index + (1 if success else 0)
        return list(children[:stop])
    return list(children)


def _refused_before_running(executed: dict[str, Any]) -> bool:
    """A standalone action the executor recorded but did not perform.

    A fresh-look skip says nothing was clicked. A secret the vault refuses fails the type
    before any key is sent (lowercase ``type failed:``, also a type whose focus click failed
    and, on the desktop, one whose screen look before the click failed). ``Type failed:``,
    which the desktop and the browser write once the focus click ran, is not one of these:
    ``_type_broke_off`` keeps its focus click and none of its text.
    Desktop's ``Launch failed:`` and Linux's ``launch failed:`` mean no app was started.
    The visual servo refuses a blank click target before the pointer moves.
    ``OSWorld VM unreachable:`` is a connect error or a 4xx: the first command never ran.
    ``Run environment unreachable:`` means, since KAN-429, that the request never ran on the guest.
    ``unreachable after typing`` and ``gave no good answer`` may already have sent input and still count.
    ``is blocked for safety`` is alt+F4 refused before any key goes down.
    ``outside all monitor bounds`` is a click the desktop refused before the pointer moved.
    A held key that is not a modifier is refused before the pointer moves.
    ``is not supported on an OSWorld machine`` is refused before any command is sent.
    """
    if executed.get("success") is True:
        return False
    if executed.get("failure_category") == "stale_target_before_action":
        return True
    detail = executed.get("detail")
    text = detail if isinstance(detail, str) else ""
    lowered = text.lower()
    if "outside all monitor bounds" in lowered:
        return True
    if "nothing was" in lowered or lowered.startswith((
        "visual servo:",
        "navigate blocked:",
        "navigate requires url",
        "launch_app:",
        "launch_app requires",
        "osworld vm unreachable:",
        "run environment unreachable:",
    )) or "only supports launch_app" in lowered or "is blocked for safety" in lowered or (
        "only shift, ctrl, alt or the windows/command key can be held" in lowered
    ) or "is not supported on an osworld machine" in lowered:
        return True
    return text.startswith(("type failed:", "type skipped:", "type requires text", "Launch failed:", "launch failed:"))


def _planned_controls(action: dict[str, Any]) -> list[dict[str, Any]]:
    args = action.get("tool_args")
    if not isinstance(args, dict):
        return []
    items = args.get("actions")
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]


def _structure_from(action: dict[str, Any], outputs: Sequence[Any]) -> list[LoggedAction]:
    """Controls this ``act_on_controls`` call acted on, keeping a type's value."""
    if action.get("action_type") != "tool" or action.get("tool") != "act_on_controls":
        return []
    planned = _planned_controls(action)
    cursor = 0
    found: list[LoggedAction] = []
    for output in outputs:
        if not isinstance(output, dict) or output.get("tool") != "act_on_controls":
            continue
        text = output.get("output")
        if not isinstance(text, str):
            continue
        for match in _STRUCTURE_OK.finditer(text):
            cid, op = match.group(1), match.group(2).lower()
            value: str | None = None
            while cursor < len(planned):
                item = planned[cursor]
                cursor += 1
                item_id = str(item.get("id", "")).strip()
                item_op = str(item.get("op", "")).strip().lower()
                if item_id == cid and item_op == op:
                    raw = item.get("value")
                    value = raw if isinstance(raw, str) else None
                    break
            if op == "type":
                found.append(LoggedAction("type", text=value))
            elif op == "select":
                found.append(LoggedAction("select", text=value))
            else:
                found.append(LoggedAction("click"))
    return found


def _write_actions(action: dict[str, Any], outputs: Sequence[Any]) -> list[LoggedAction]:
    """A successful ``write_file`` is a write, and its ``content`` is the text."""
    if action.get("action_type") != "tool" or action.get("tool") != "write_file":
        return []
    if not any(isinstance(output, dict) and output.get("tool") == "write_file" and output.get("ok") is True for output in outputs):
        return []
    args = action.get("tool_args")
    content = args.get("content") if isinstance(args, dict) else None
    return [
        LoggedAction("type", text=content if isinstance(content, str) else None),
        LoggedAction("write_file"),
    ]


def _tool_leaves(children: Sequence[Any]) -> list[dict[str, Any]]:
    """Tool calls in run order, including those nested in a batch. Outputs are stored that way."""
    found: list[dict[str, Any]] = []
    for child in children:
        if not isinstance(child, dict):
            continue
        if child.get("action_type") == "batch":
            nested = child.get("actions")
            if isinstance(nested, list):
                found.extend(_tool_leaves(nested))
            continue
        if child.get("action_type") == "tool":
            found.append(child)
    return found


def _attach_structure(children: Sequence[Any], outputs: Sequence[Any], found: list[LoggedAction]) -> None:
    """Pair each tool call that ran with the tool output it produced."""
    index = 0
    for child in _tool_leaves(children):
        while index < len(outputs):
            output = outputs[index]
            index += 1
            if isinstance(output, dict) and output.get("tool") == child.get("tool"):
                found.extend(_structure_from(child, [output]))
                found.extend(_write_actions(child, [output]))
                break


def _failed_tool_child(executed: dict[str, Any], action: dict[str, Any]) -> dict[str, Any] | None:
    """The tool call a failed batch stopped on. Its earlier controls may still have run."""
    if executed.get("success") is True or action.get("action_type") != "batch":
        return None
    index = executed.get("batch_failed_index")
    children = action.get("actions")
    if not isinstance(index, int) or isinstance(index, bool) or not isinstance(children, list):
        return None
    if not 0 <= index < len(children):
        return None
    child = children[index]
    if isinstance(child, dict) and child.get("action_type") == "tool":
        return child
    return None


def _stopped_before_typing(executed: dict[str, Any]) -> bool:
    """A focus click raised a dialog, so the type returned success without sending text."""
    # KAN-344: the typed field first. The text is the fallback for run files written before it existed.
    if executed.get("stopped_before_typing") is True:
        return True
    detail = executed.get("detail")
    return isinstance(detail, str) and "stopped before typing" in detail.lower()


def _type_broke_off(executed: dict[str, Any]) -> bool:
    """A desktop or browser type that failed after its focus click and before all its text was in.

    Since KAN-416 a failure after the text says ``type ran``, so ``Type failed:`` never confirms
    the text (KAN-428). Lowercase ``type failed:`` is a type refused or whose focus click failed
    (or, on the desktop, whose screen look before the click failed).
    """
    detail = executed.get("detail")
    return executed.get("success") is not True and isinstance(detail, str) and detail.startswith("Type failed:")


def _collect_broken_type(action: dict[str, Any], found: list[LoggedAction]) -> None:
    """Keep the focus click and none of the text. The text may already be on the clipboard.

    Also used for any other type with none of its text confirmed (KAN-438): an empty type action
    would let an unquoted "I typed the text" pass.
    """
    _focus_click(action, found)
    found.append(LoggedAction("clipboard_lost", replaces_clipboard=True))


def _typed_prefix_count(executed: dict[str, Any]) -> int | None:
    value = executed.get("typed_prefix_chars")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def sent_chars(executed: Any) -> int:
    """How many characters a type confirmed it sent, 0 when none or unknown.

    Takes an ``ExecutedAction`` or its ``run.jsonl`` dict. An old row has the count only in its detail.
    """
    value = _read(executed, "typed_prefix_chars")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    match = _TYPED_PREFIX.search(str(_read(executed, "detail") or ""))
    return int(match.group(1)) if match else 0


def typed_part_uncounted(executed: Any) -> bool:
    """Whether the detail says part of a type's text went in but gives no count (OSWorld, a secret in the text).

    Takes an ``ExecutedAction`` or its ``run.jsonl`` dict.
    """
    return "after typing part of the text" in str(_read(executed, "detail") or "").lower()


def _countable(text: str) -> str:
    """The part of a type's text that a count of sent characters applies to.

    The count is of the raw text. A saved copy lines up with it only up to the first mask (KAN-433).
    """
    folded = text.replace("\r\n", "\n")
    for marker in (REDACTED, WITHHELD):
        folded = folded.partition(marker)[0]
    return folded


def _confirmed_type_text(action: dict[str, Any], executed: dict[str, Any]) -> str | None:
    """The prefix OSWorld confirms it sent, when a type stopped between chunks.

    ``""`` means no text can be shown (``_nothing_confirmed`` says whether any was sent). None
    means the run file says nothing about a prefix.

    The count is of the text OSWorld types, which folds ``\\r\\n`` to ``\\n`` before it
    chunks. Slicing the original text stops short of what that count covers.
    """
    if action.get("action_type") != "type":
        return None
    text = action.get("text")
    if not isinstance(text, str):
        return None
    count = _typed_prefix_count(executed)
    if count is not None:
        # A secret is recorded as 0, even if part of it was sent: no part of that text is confirmed.
        return _countable(text)[:count]
    # Fallback for run files from before the typed field: read the count out of the text.
    detail = executed.get("detail")
    if not isinstance(detail, str):
        return None
    # A secret has no character count: the phrase says only that part was sent.
    # The requested text, including anything after the secret, is not confirmed.
    if typed_part_uncounted(executed):
        return ""
    match = _TYPED_PREFIX.search(detail)
    if match is None:
        # KAN-432: an old first-command refusal saved no count; none of the text was typed.
        body = _failure_of(detail, "type") or detail
        return "" if body.startswith("VM refused type: ") else None
    return _countable(text)[: int(match.group(1))]


def _nothing_confirmed(action: dict[str, Any], executed: dict[str, Any]) -> bool:
    """A type with none of its text confirmed, so the log shows no typing (KAN-438).

    A count above 0 is typing even when no text is left to show: a saved copy masked from its
    first character has none (KAN-433).
    """
    return _confirmed_type_text(action, executed) == "" and sent_chars(executed) == 0


def _keep_typed_prefix(action: dict[str, Any], executed: dict[str, Any], found: list[LoggedAction]) -> None:
    prefix = _confirmed_type_text(action, executed)
    if prefix is None:
        return
    full = action.get("text")
    for index in range(len(found) - 1, -1, -1):
        logged = found[index]
        if logged.action_type == "type" and logged.text == full:
            found[index] = LoggedAction(
                "type", text=prefix, key=logged.key, tool=logged.tool, replaces_clipboard=logged.replaces_clipboard
            )
            return


def _clicking_leaves(action: dict[str, Any]) -> list[dict[str, Any]]:
    """Types and uploads in a child, including ones nested in a batch that ran."""
    if action.get("action_type") == "batch":
        nested = action.get("actions")
        found: list[dict[str, Any]] = []
        if isinstance(nested, list):
            for child in nested:
                if isinstance(child, dict):
                    found.extend(_clicking_leaves(child))
        return found
    if action.get("action_type") == "type" or action.get("action_type") in _UPLOADS:
        return [action]
    return []


_UPLOADS = frozenset({"upload_file", "upload_file_native"})


_CLICKED_WORDS = {**dict.fromkeys(_UPLOADS, UPLOAD_CLICKED), "press_key": POINT_CLICKED}


def _broke_off_after_click(action_type: object, executed: dict[str, Any]) -> bool:
    """An upload or key press that failed after its click: only the click ran (KAN-458)."""
    words = _CLICKED_WORDS.get(str(action_type))
    detail = executed.get("detail")
    return words is not None and executed.get("success") is not True and isinstance(detail, str) and words in detail


def _focus_click(action: dict[str, Any], found: list[LoggedAction]) -> None:
    """A coordinate type clicks its field first, and an upload clicks its control. That click is part of it."""
    if action.get("action_type") != "type" and action.get("action_type") not in _UPLOADS:
        return
    if action.get("x") is None or action.get("y") is None:
        return
    found.append(LoggedAction("click"))


def _enter_after_type(action: dict[str, Any], found: list[LoggedAction]) -> None:
    """Enter is sent after a type that finished. A stop between chunks never reaches it."""
    if action.get("action_type") != "type" or action.get("press_enter") is not True:
        return
    found.append(LoggedAction("press_key", key="enter"))


def _indexed_child(executed: dict[str, Any], action: dict[str, Any]) -> dict[str, Any] | None:
    """The batch child ``batch_failed_index`` points at."""
    index = executed.get("batch_failed_index")
    children = action.get("actions")
    if not isinstance(index, int) or isinstance(index, bool) or not isinstance(children, list):
        return None
    if not 0 <= index < len(children):
        return None
    child = children[index]
    return child if isinstance(child, dict) else None


def _inner_batch_fail(executed: dict[str, Any], child: dict[str, Any]) -> int | None:
    """Where a nested batch failed. That child did not finish."""
    if executed.get("success") is True or child.get("action_type") != "batch":
        return None
    marks = _fail_indexes(executed)
    return marks[-1] if marks else None


def _inner_batch_stop(executed: dict[str, Any], child: dict[str, Any]) -> int | None:
    """Where a dialog stopped a nested batch, if this child is that batch."""
    if executed.get("success") is not True or child.get("action_type") != "batch":
        return None
    marks = _stop_indexes(executed)
    return marks[-1] if marks else None


def _marked_indexes(executed: dict[str, Any], field: str, pattern: re.Pattern[str]) -> list[int]:
    """Indexes from the inside out: the typed field when the row has it (KAN-344), else the marks
    in the detail text, which is the fallback for run files written before the field existed."""
    value = executed.get(field)
    if isinstance(value, list):
        return [mark for mark in value if isinstance(mark, int) and not isinstance(mark, bool)]
    detail = executed.get("detail")
    if not isinstance(detail, str):
        return []
    return [int(match.group(1)) for match in pattern.finditer(detail)]


def _fail_indexes(executed: dict[str, Any]) -> list[int]:
    """Failure indexes from the inside out. The last one is the outer batch's child."""
    return _marked_indexes(executed, "inner_failed_indexes", _INNER_BATCH_FAIL)


def _collect_failed_level(
    batch: dict[str, Any], indexes: list[int], executed: dict[str, Any], found: list[LoggedAction]
) -> None:
    """Keep children before the failure, then apply the deeper indexes inside that child.

    The indexed child did not finish. A nested batch carries its own index further in.
    """
    children = batch.get("actions")
    if not isinstance(children, list) or not indexes:
        return
    index = indexes[-1]
    if isinstance(index, bool) or index < 0:
        return
    for item in children[:index]:
        _collect_ran_child(item, found)
    if index >= len(children):
        return
    failed = children[index]
    deeper = indexes[:-1]
    if isinstance(failed, dict) and failed.get("action_type") == "batch" and deeper:
        _collect_failed_level(failed, deeper, executed, found)
        return
    if isinstance(failed, dict):
        _collect_stopping_input(failed, executed, found)


def _stop_indexes(executed: dict[str, Any]) -> list[int]:
    """Dialog-stop indexes from the inside out. The last one is the outer batch's child."""
    return _marked_indexes(executed, "inner_stopped_indexes", _INNER_BATCH_STOP)


def _collect_stopped_level(
    batch: dict[str, Any], indexes: list[int], executed: dict[str, Any], found: list[LoggedAction]
) -> None:
    """Keep what ran at this batch, then apply the deeper stop indexes inside the last child."""
    children = batch.get("actions")
    if not isinstance(children, list) or not indexes:
        _collect_ran_child(batch, found)
        return
    ran = [item for item in children[: indexes[-1] + 1]]
    for item in ran[:-1]:
        _collect_ran_child(item, found)
    last = ran[-1] if ran else None
    deeper = indexes[:-1]
    if isinstance(last, dict) and last.get("action_type") == "batch" and deeper:
        _collect_stopped_level(last, deeper, executed, found)
        return
    if isinstance(last, dict) and last.get("action_type") == "type" and _stopped_before_typing(executed):
        _focus_click(last, found)
        return
    if last is not None:
        _collect_ran_child(last, found)


def _failure_of(detail: object, action_type: str) -> str | None:
    """The failing child's own detail inside ``Batch failed on {type}: ...``.

    ``Batch stopped before`` has no such clause: that child never started. (For a nested batch
    leaf the body still ends with ``; inner batch failed at N``; that is harmless because the
    readers of this text use ``startswith`` and ``in``.)
    """
    if not isinstance(detail, str):
        return None
    marker = f"batch failed on {action_type}:"
    at = detail.lower().rfind(marker)
    if at < 0:
        return None
    return detail[at + len(marker) :].strip()


def _collect_stopping_input(child: dict[str, Any], executed: dict[str, Any], found: list[LoggedAction]) -> None:
    """Keep input a failed batch child may already have sent.

    The same pre-input refusals as a standalone action still drop it. A type that names how
    many characters were sent keeps only that prefix, and not Enter, which comes last. With
    none confirmed it keeps the focus click and no type (KAN-438).
    A failed ``write_clipboard`` did not copy, so it does not become known clipboard text.
    """
    action_type = child.get("action_type")
    if not isinstance(action_type, str) or action_type in {"", "batch"}:
        return
    detail = executed.get("detail")
    if action_type == "type":
        if _nothing_confirmed(child, executed):
            _collect_broken_type(child, found)
            return
        prefix = _confirmed_type_text(child, executed)
        if prefix is not None:
            found.append(LoggedAction("type", text=prefix, replaces_clipboard=True))
            _focus_click(child, found)
            return
    body = _failure_of(detail, action_type)
    if body is None:
        return
    recorded = {"success": False, "detail": body, "failure_category": executed.get("failure_category")}
    # Before the refusal check: the error after the phrase may hold a refusal's words.
    if _broke_off_after_click(action_type, recorded):
        found.append(LoggedAction("click"))
        return
    if _stopped_before_typing(recorded):
        _focus_click(child, found)
        return
    if action_type == "type" and _type_broke_off(recorded):
        _collect_broken_type(child, found)
        return
    if _refused_before_running(recorded) or action_type == "write_clipboard":
        return
    _collect_action(child, found)
    if action_type == "type":
        _focus_click(child, found)


def _collect_ran_child(child: Any, found: list[LoggedAction]) -> None:
    _collect_action(child, found)
    if isinstance(child, dict):
        for leaf in _clicking_leaves(child):
            _focus_click(leaf, found)
            _enter_after_type(leaf, found)


def _batch_type_asked(executed: dict[str, Any]) -> bool:
    """A browser batch whose type focus click opened a dialog before any text was sent.

    Enter opening a confirm dialog uses the same batch line, without ``Stopped before typing``.
    That type and its Enter did run.
    """
    if executed.get("success") is not True:
        return False
    if executed.get("stopped_before_typing") is True:
        return True
    # Fallback for run files from before the typed field (KAN-344).
    detail = executed.get("detail")
    if not isinstance(detail, str):
        return False
    lowered = detail.lower()
    return "stopped after type" in lowered and "stopped before typing" in lowered


def _collect_executed(executed: Any, found: list[LoggedAction]) -> None:
    if not isinstance(executed, dict):
        return
    # A fresh look can skip a whole batch before any child runs, with no failed index.
    if executed.get("failure_category") == "stale_target_before_action" or _held_for_user(executed):
        return
    action = executed.get("action")
    outputs = executed.get("tool_outputs")
    output_list = outputs if isinstance(outputs, list) else []
    if not isinstance(action, dict):
        return
    children = _ran_children(executed, action)
    if children is None:
        # The click of an upload or key press comes first: its error may hold a refusal's words.
        if _broke_off_after_click(action.get("action_type"), executed):
            found.append(LoggedAction("click"))
        elif _stopped_before_typing(executed):
            _focus_click(action, found)
        elif action.get("action_type") == "type" and _type_broke_off(executed):
            _collect_broken_type(action, found)
        elif _refused_before_running(executed):
            pass
        elif _nothing_confirmed(action, executed):
            _collect_broken_type(action, found)
        else:
            # A failed copy did not put this text on the clipboard.
            if action.get("action_type") != "write_clipboard" or executed.get("success") is True:
                _collect_action(action, found)
            _keep_typed_prefix(action, executed, found)
            if executed.get("success") is True:
                _focus_click(action, found)
                # Enter is the last step of a finished type. A between-chunk stop is not a success.
                _enter_after_type(action, found)
            elif action.get("action_type") == "type":
                # The focus click is sent before the text, so a type whose Enter failed still clicked.
                # Enter may not have been reached, so a failure does not count it.
                _focus_click(action, found)
        # A later control can be refused after an earlier one ran. The ok lines still count.
        found.extend(_structure_from(action, output_list))
        found.extend(_write_actions(action, output_list))
        return
    stopping = _indexed_child(executed, action)
    asked = _batch_type_asked(executed) and stopping is not None and stopping.get("action_type") == "type"
    for child in children:
        if asked and isinstance(child, dict) and child is stopping:
            _focus_click(child, found)
            continue
        if isinstance(child, dict) and child is stopping and _inner_batch_stop(executed, child) is not None:
            _collect_stopped_level(child, _stop_indexes(executed), executed, found)
            continue
        _collect_ran_child(child, found)
    # A failed batch drops the stopping child. It may already have sent input; a stop before it
    # started has no "Batch failed on" clause, so nothing is added back.
    if (
        executed.get("success") is not True
        and isinstance(stopping, dict)
        and stopping.get("action_type") != "batch"
    ):
        _collect_stopping_input(stopping, executed, found)
    attach = list(children)
    failed_tool = _failed_tool_child(executed, action)
    if failed_tool is not None:
        attach.append(failed_tool)
    elif (
        executed.get("success") is not True
        and isinstance(stopping, dict)
        and stopping.get("action_type") == "batch"
    ):
        # The inner batch failed part way. Each deeper index names the child that did not finish.
        if _inner_batch_fail(executed, stopping) is not None:
            _collect_failed_level(stopping, _fail_indexes(executed), executed, found)
        attach.append(stopping)
    _attach_structure(attach, output_list, found)


class RanLeaves(NamedTuple):
    """How far one executed action got: the single (non-batch) actions in it."""

    ran: list[Any]  # the ones that ran, in order, nested batches flattened
    unrun: int  # how many did not
    untyped: bool  # the last one that ran is a type a dialog stopped before any text was sent
    unfinished: Any | None = None  # the one a failed batch stopped on: it may have sent input

    @property
    def cut_short(self) -> bool:
        """Stopped before it finished: some of it never ran, or its text was never sent."""
        return self.unrun > 0 or self.untyped


def _read(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def _kind(action: Any) -> Any:
    value = _read(action, "action_type")
    return getattr(value, "value", value)


def _all_leaves(action: Any) -> list[Any]:
    if _kind(action) != "batch":
        return [action]
    children = _read(action, "actions")
    return [leaf for child in children for leaf in _all_leaves(child)] if isinstance(children, list) else []


def _ran_at_level(batch: Any, index: Any, deeper: list[int], stopped: bool) -> list[Any]:
    """The leaves of ``batch`` that ran, when it stopped (a dialog) or failed on child ``index``."""
    children = _read(batch, "actions")
    if not isinstance(children, list) or not isinstance(index, int) or not 0 <= index < len(children):
        return _all_leaves(batch)
    ran = [leaf for child in children[:index] for leaf in _all_leaves(child)]
    last = children[index]
    if _kind(last) == "batch" and deeper:
        ran += _ran_at_level(last, deeper[-1], deeper[:-1], stopped)
    elif stopped:
        ran += _all_leaves(last)
    return ran


def _failed_leaf(batch: Any, index: Any, deeper: list[int]) -> Any:
    """The single action a failed ``batch`` stopped on, or None when the indexes do not reach one."""
    children = _read(batch, "actions")
    if not isinstance(children, list) or not isinstance(index, int) or not 0 <= index < len(children):
        return None
    child = children[index]
    if _kind(child) != "batch":
        return child
    return _failed_leaf(child, deeper[-1], deeper[:-1]) if deeper else None


def ran_leaves(executed: Any) -> RanLeaves:
    """What one executed action really did, not what was asked for (KAN-447).

    Takes an ``ExecutedAction``, an object shaped like one, or its ``run.jsonl`` dict, and returns
    the original action objects. A single action counts as ran whether or not it succeeded.
    """
    action = _read(executed, "action")
    if action is None:
        return RanLeaves([], 0, False)
    every = _all_leaves(action)
    if _read(executed, "failure_category") == "stale_target_before_action":
        return RanLeaves([], len(every), False)  # the fresh look skipped it all
    success = _read(executed, "success") is True
    names = ("detail", "inner_failed_indexes", "inner_stopped_indexes", "stopped_before_typing")
    fields = {name: _read(executed, name) for name in names}
    ran = every
    unfinished = None
    if _kind(action) == "batch":
        deeper = _stop_indexes(fields) if success else _fail_indexes(fields)
        index = _read(executed, "batch_failed_index")
        ran = _ran_at_level(action, index, deeper, success)
        unfinished = None if success else _failed_leaf(action, index, deeper)
    untyped = success and bool(ran) and _kind(ran[-1]) == "type" and _stopped_before_typing(fields)
    return RanLeaves(ran, len(every) - len(ran), untyped, unfinished)


def step_outcome(executed: Any) -> dict[str, Any]:
    """How far one step got, with no free text, for the live step event and the replay command (KAN-454).

    Takes what :func:`ran_leaves` takes. A step handed to a person ran nothing and has no ``action_ok``.
    """
    leaves = ran_leaves(executed)
    held = _held_for_user(executed)
    ran = 0 if held else len(leaves.ran)
    return {
        "action_ok": None if held else _read(executed, "success") is True,
        "actions_ran": ran,
        "actions_total": len(leaves.ran) + leaves.unrun,
        "stopped_before_typing": not held and leaves.untyped,
        "failed_on": None if held or leaves.unfinished is None else _kind(leaves.unfinished),
    }


def _actions_in_row(row: dict[str, Any]) -> list[LoggedAction]:
    """Earlier attempts ran first, oldest first. The saved action is the last one."""
    found: list[LoggedAction] = []
    attempts = row.get("earlier_attempts")
    if isinstance(attempts, list):
        for attempt in attempts:
            _collect_executed(attempt, found)
    _collect_executed(row.get("executed_action"), found)
    return found


if __name__ == "__main__":
    sys.exit(main())
