"""Store live benchmark reports in the eval dashboard's Postgres database.

The dashboard (``dashboard/``, deployed on Vercel) reads benchmark runs from a
Neon Postgres database through its API routes. This script writes reports from
``live_bench`` into that database: one ``bench_runs`` row per run and one
``bench_task_results`` row per task. Importing the same report again replaces it.

    DATABASE_URL=postgres://... .venv/bin/python -m evals.dashboard import .var/bench/full-20261024T012945Z.json
    DATABASE_URL=postgres://... .venv/bin/python -m evals.dashboard import downloaded-artifacts/ --backend json

It needs ``psycopg`` (``pip install "psycopg[binary]"``), which is not a project
dependency: only the "Save run results to dashboard" workflow and a person backfilling by hand
run it.

The dashboard groups runs by ``config`` (backend, harness, model, commit, workflow
run), filled from the report's own ``backend``/``<mode>_model``/``harness_profile``
fields and from the options below. Older reports don't record the backend or
harness; pass ``--backend``/``--harness``/``--model`` for those, and
``--run-url``/``--git-sha`` to link a run to its workflow and commit. ``--flag
REASON`` marks a run whose numbers are not comparable (a broken harness, a bad
runner), which the dashboard leaves out of its trends by default. A run stopped at
its cost cap (``budget_stop`` in the report) is flagged on its own.

``--blob`` uploads each task's screenshots to Vercel Blob (``BLOB_READ_WRITE_TOKEN``)
from the folder ``live_bench --keep-screens`` writes next to the report: the graded
final screen for every task and, for tasks that did not pass, every step's screen
and a zip of the whole run folder. The links go into the task's stored result
(``screenshot_url``, ``step_screenshots``, ``trace_url``). The upload itself runs
``dashboard/scripts/blob-upload.mjs`` (Vercel's ``@vercel/blob`` client), so it needs
``npm ci`` in ``dashboard/`` first. The store is private; the dashboard reads the
files through its ``/api/blob`` route. Files have fixed names and a re-import overwrites
them. Screens are saved as JPEG when Pillow is installed (PNG otherwise), step screens
scaled down, and only the last 10 steps are kept unless the task failed (KAN-386).

``cleanup-blobs`` lists the store and finds files no ``bench_task_results`` row points to
(copies left by older imports) and the step screens and trace zips of runs older than 60
days (each task's final screen stays). It only prints and writes the list unless
``--delete --expect-sha <sha>`` is given with the list hash a dry run printed: a deleted
file cannot be brought back, so only a list a person approved is ever deleted. ``import
--blob-cleanup`` runs the same check at the end of an import.

``wrong-step-pictures`` (by hand, KAN-682) reads a finished OSWorld or OSWorld full run's downloaded files and, for
each failed task of a run review (table ``run_reviews``), uploads before.png and after.png of the step where it first
went wrong and links them in that task's stored result (``step_screenshots``). Pictures that may show a secret are
left out.

For OSWorld, OSWorld full, OSWorld 2.0, Windows Agent Arena, Mind2Web, WebArena, WebGames and VPI-Bench the tokens and calls each task saved (``usage``, KAN-521) go into the
task's token columns and ``usage`` column, and their sums, by model and by kind of call, with the report's list
``prices``, into the run's summary. ``import-run-cost`` saves one ``run_costs`` row per workflow run, report or not
(the sanity test and the live Run room tasks too: stored as mode ``sanity`` or ``runroom``, flagged, for their cost only; a row holds its machine time and the model cost of the reports imported from it).

``--alert`` posts to a Slack incoming webhook (``SLACK_WEBHOOK_URL``) only for critical
problems: a run that stopped at its cost cap, or an OSWorld, OSWorld full, OSWorld 2.0, Windows Agent Arena, Mind2Web, WebArena, WebGames, VPI-Bench or grounding run that fell beyond the drop threshold (KAN-258). (The workflow adds the other critical one: a
benchmark or import run that failed.)"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from evals import osworld_v2
from evals import scorecard as free_scorecard
from evals.bench_runner import (
    _amount,
    _secret_text,
    answered_summary,
    clean_lost,
    clean_prices,
    clean_timing,
    clean_usage,
    is_unpriced,
    known_cost_text,
    lost_stop,
    lost_words,
    merge_usage,
    message_text,
    run_prices,
    total_cost_text,
)
from evals.failure_cause import no_score, no_score_flag
from evals.leaderboard.changes import (
    DROP_POINTS,
    change_line,
    drop_points,
    grounding_change,
    run_change,
    score_range,
)
from evals.osworld import load_subset
from evals.osworld_full import SPEC as OSWORLD_FULL_SPEC
from evals.osworld_full import is_score as is_osworld_full_score
from evals.osworld_full import load_list
from evals.run_costs import run_cost_record
from evals.waa import load_subset as load_waa_subset

# Per-task fields that only make sense on the machine that ran the benchmark.
DROPPED_RESULT_FIELDS = ("final_screenshot",)
# Free-text fields of a result that can echo what was on screen or typed; cleaned before they go to the database.
FREE_TEXT_RESULT_FIELDS = ("log", "error", "note", "judge_reason", "grade_note")
TASK_COLUMNS = (
    "task", "category", "outcome", "steps", "seconds", "cost_usd", "input_tokens",
    "output_tokens", "cache_read_tokens", "cache_write_tokens", "judge_cost_usd", "attempt",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS bench_runs (
    key             text PRIMARY KEY,
    mode            text NOT NULL,
    suite           text NOT NULL,
    backend         text,
    harness_profile text,
    model           text,
    started_at      timestamptz NOT NULL,
    judge_model     text,
    git_sha         text,
    github_run_url  text,
    flagged         text,
    config          jsonb NOT NULL,
    summary         jsonb NOT NULL,
    imported_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS bench_runs_started_at ON bench_runs (started_at);
-- Earlier cross-model runs: the model registry profile a run used (none since Operon became Gemini-only).
ALTER TABLE bench_runs ADD COLUMN IF NOT EXISTS model_profile text;
CREATE TABLE IF NOT EXISTS bench_task_results (
    run_key            text NOT NULL REFERENCES bench_runs (key) ON DELETE CASCADE,
    position           integer NOT NULL,
    task               text NOT NULL,
    category           text,
    outcome            text NOT NULL,
    steps              integer,
    seconds            integer,
    cost_usd           double precision,
    input_tokens       integer,
    output_tokens      integer,
    cache_read_tokens  integer,
    cache_write_tokens integer,
    judge_cost_usd     double precision,
    result             jsonb NOT NULL,
    PRIMARY KEY (run_key, task)
);
-- KAN-521: the task's tokens, calls and cost by model and kind of call (kept out of ``result``, which the page reads).
ALTER TABLE bench_task_results ADD COLUMN IF NOT EXISTS usage jsonb;
-- A --repeat run has one row per attempt of each task, not just the first.
ALTER TABLE bench_task_results ADD COLUMN IF NOT EXISTS attempt integer NOT NULL DEFAULT 1;
ALTER TABLE bench_task_results DROP CONSTRAINT IF EXISTS bench_task_results_pkey;
CREATE UNIQUE INDEX IF NOT EXISTS bench_task_results_attempt ON bench_task_results (run_key, task, attempt);
"""


DASHBOARD_URL = "https://operon-evals.vercel.app"
BLOB_SCRIPT = Path(__file__).resolve().parents[1] / "dashboard" / "scripts" / "blob-upload.mjs"
# Finished runs whose report has a wrong cost (KAN-543).
COST_CORRECTIONS = Path(__file__).with_name("cost_corrections.json")
# A task's step screens beyond this many are left out of the dashboard (the zip has them all).
MAX_STEP_SCREENS = 40
# KAN-386: a task that did not fail outright (a timeout, an error, a false success) keeps only its last steps.
KEPT_STEP_SCREENS = 10
STEP_SCREEN_WIDTH = 1280  # step screens are scaled down to this width
FINAL_JPEG_QUALITY = 85
STEP_JPEG_QUALITY = 70
# KAN-386: the store's step screens and trace zips of runs older than this are deleted; final screens stay.
BLOB_RETENTION_DAYS = 60
# A file uploaded this recently is never deleted, so an import that is still writing its rows keeps its files.
BLOB_CLEANUP_GRACE_HOURS = 24
BLOB_CLEANUP_SCRIPT = BLOB_SCRIPT.with_name("blob-cleanup.mjs")
# The import's automatic delete refuses when more than this share of the store is linked from no row: a wrong or
# partly restored database would otherwise delete most of the store without a person seeing the list (Fable on #532).
AUTO_ORPHAN_SHARE = 0.10
AUTO_ORPHAN_FLOOR = 50  # a small store may lose this many at once (a run's leftover copies), whatever the share
# Takes (local file, blob pathname) pairs; returns each file's public URL, in order.
Uploader = Callable[[list[tuple[Path, str]]], list[str]]


def is_grounding_report(data: object) -> bool:
    """A report from ``evals.grounding``: one model call per sample, no tasks."""
    return (
        isinstance(data, dict) and data.get("kind") == "grounding"
        and isinstance(data.get("summary"), dict) and isinstance(data.get("samples"), list)
    )


def is_osworld_report(data: object) -> bool:
    """A report from ``evals.osworld``: tasks scored by OSWorld, no ``suite`` or ``outcome`` fields."""
    return (
        isinstance(data, dict) and data.get("benchmark") == "osworld-verified-subset"
        and isinstance(data.get("summary"), dict) and isinstance(data.get("results"), list)
    )


def is_waa_report(data: object) -> bool:
    """A report from ``evals.waa`` (KAN-184): Windows Agent Arena tasks, scored by WAA's own evaluator."""
    return (
        isinstance(data, dict) and data.get("benchmark") == "windows-agent-arena-subset"
        and isinstance(data.get("summary"), dict) and isinstance(data.get("results"), list)
    )


def is_osworld_v2_report(data: object) -> bool:
    """A report from ``evals.osworld_v2`` (KAN-497): OSWorld 2.0 tasks, numbers and fixed words only."""
    return (
        isinstance(data, dict) and data.get("benchmark") == osworld_v2.SPEC.benchmark
        and isinstance(data.get("summary"), dict) and isinstance(data.get("results"), list)
    )


def is_osworld_full_report(data: object) -> bool:
    """A part report from ``evals.osworld_full`` (KAN-524). Its merged file is not one: the parts carry the cost."""
    return (
        isinstance(data, dict) and data.get("benchmark") == OSWORLD_FULL_SPEC.benchmark
        and isinstance(data.get("summary"), dict) and isinstance(data.get("results"), list)
    )


def is_mind2web_report(data: object) -> bool:
    """A report from ``evals.mind2web`` (KAN-263): tasks graded by Online-Mind2Web's WebJudge."""
    return (
        isinstance(data, dict) and data.get("benchmark") == "online-mind2web-subset"
        and isinstance(data.get("summary"), dict) and isinstance(data.get("results"), list)
    )


def is_webarena_report(data: object) -> bool:
    """A report from ``evals.webarena`` (KAN-496): tasks graded by WebArena-Verified's official checker."""
    return (
        isinstance(data, dict) and data.get("benchmark") == "webarena-verified-subset"
        and isinstance(data.get("summary"), dict) and isinstance(data.get("results"), list)
    )


def is_webgames_report(data: object) -> bool:
    """A report from ``evals.webgames`` (KAN-483): browser puzzles, passed by naming the solved page's password."""
    return (
        isinstance(data, dict) and data.get("benchmark") == "webgames-base"
        and isinstance(data.get("summary"), dict) and isinstance(data.get("results"), list)
    )


def is_vpi_bench_report(data: object) -> bool:
    """A report from ``evals.vpi_bench`` (KAN-484): trick pages scored by our own rules."""
    return (
        isinstance(data, dict) and data.get("benchmark") == "vpi-bench-subset"
        and isinstance(data.get("summary"), dict) and isinstance(data.get("results"), list)
    )


def is_sanity_report(data: object) -> bool:
    """A report from ``evals.sanity`` (KAN-526): one model's run of our own small tasks, kept for its cost."""
    return (
        isinstance(data, dict) and data.get("benchmark") == "operon-sanity"
        and isinstance(data.get("summary"), dict) and isinstance(data.get("results"), list)
    )


def is_run_room_report(data: object) -> bool:
    """A report from ``evals.run_room_live`` (KAN-603): the live Run room tasks, kept for their cost."""
    return (
        isinstance(data, dict) and data.get("benchmark") == "operon-run-room"
        and isinstance(data.get("summary"), dict) and isinstance(data.get("results"), list)
    )


def is_report(data: object) -> bool:
    if (is_run_room_report(data) or is_sanity_report(data) or is_grounding_report(data) or is_osworld_report(data) or is_osworld_v2_report(data)
            or is_osworld_full_report(data) or is_mind2web_report(data) or is_webarena_report(data) or is_webgames_report(data)
            or is_vpi_bench_report(data) or is_waa_report(data)):
        return True
    return isinstance(data, dict) and isinstance(data.get("summary"), dict) and isinstance(data.get("results"), list)


def find_reports(paths: list[Path], include_partial: bool = True) -> list[Path]:
    """Every report JSON under ``paths`` (files or folders), oldest name first.

    ``partial-*.json`` (``--only``/``--category`` runs) are included: they cost money,
    so they are imported, flagged so they stay out of pass-rate trends."""
    found: list[Path] = []
    for path in paths:
        candidates = [path] if path.is_file() else sorted(path.rglob("*.json"))
        for candidate in candidates:
            if candidate.suffix.lower() == ".har":  # a browser network log holds cookies and sign-in headers: never read
                continue
            if candidate.name.startswith("partial-") and not include_partial:
                continue
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if is_report(data):
                found.append(candidate)
    return found


# Each benchmark's name (its stored suite and mode) and the check for its report, in the order prepare() asks them.
BENCHMARK_REPORTS: dict[str, Callable[[object], bool]] = {
    "grounding": is_grounding_report, "osworld": is_osworld_report, "osworld2": is_osworld_v2_report,
    "osworldfull": is_osworld_full_report, "mind2web": is_mind2web_report, "webarena": is_webarena_report,
    "webgames": is_webgames_report, "vpibench": is_vpi_bench_report, "sanity": is_sanity_report, "runroom": is_run_room_report,
    "waa": is_waa_report,
}
PLAIN = "plain"  # a report of our own old suites (evals.live_bench), which no benchmark's check knows
# The one kind of report each artifact that the dashboard-data workflow downloads may give, by the start of its name; the
# longest start that fits counts, because OSWorld 2.0's and the full list's names start like OSWorld's own (KAN-506).
ARTIFACT_GIVES = {
    "bench-": PLAIN, "grounding-": "grounding", "osworld-report": "osworld", "osworld-report-v2": "osworld2",
    "osworld-report-full": "osworldfull", "mind2web-": "mind2web", "webarena-report": "webarena", "webgames-": "webgames",
    "vpi-bench": "vpibench", "waa-report": "waa",
    "sanity-": "sanity", "runroom-": "runroom",
}


def report_kind(data: dict) -> str | None:
    """The benchmark a report is from, ``PLAIN``, or None for a plain report that only calls itself a benchmark's."""
    for name, is_its_report in BENCHMARK_REPORTS.items():
        if is_its_report(data):
            return name
    names = {str(data.get(field)).strip().casefold() for field in ("suite", "mode")}
    return None if names & BENCHMARK_REPORTS.keys() else PLAIN


def artifact_folders(path: Path, roots: list[Path]) -> list[str]:
    """The folders of ``path`` below the imported one. The artifact is any of them, not only the last: an artifact keeps
    the folders it was uploaded with, such as ``.var/bench/``. A file or an artifact folder that a person names by hand
    is not judged: the import workflow always names the folder above."""
    return [part for root in roots if root.is_dir() and path.is_relative_to(root)
            for part in path.relative_to(root).parts[:-1]]


def from_another_benchmarks_artifact(path: Path, roots: list[Path], kind: str | None) -> bool:
    """Whether ``path`` lies in an artifact that may not give a report of this ``kind`` (see ``ARTIFACT_GIVES``)."""
    for folder in artifact_folders(path, roots):
        starts = [start for start in ARTIFACT_GIVES if folder.startswith(start)]
        if starts and ARTIFACT_GIVES[max(starts, key=len)] != kind:
            return True
    return False


def from_a_mind2web_run_artifact(path: Path) -> bool:
    """A report the dashboard-data workflow took from a ``mind2web-run*`` artifact (its grade job uploaded none): the
    workflow copies it straight into a folder named after that artifact."""
    return path.parent.name.startswith("mind2web-run")


def in_a_webgames_folder(path: Path) -> bool:
    """A file from a ``webgames-*`` artifact (``<artifact>/webgames-out/webgames-<stamp>/x.json``, or without the
    artifact's own folder when it was the only one downloaded)."""
    return any(part.startswith("webgames-") for part in path.parent.parts[-3:])


def run_key(report: dict) -> str:
    config = report.get("config") or {}
    parts = [
        report.get("mode", "browser"),
        report["suite"].removeprefix("desktop-").removeprefix("hybrid-"),
        config.get("backend") or "unknown",
        config.get("harness_profile") or "full",
        *([config["model_profile"]] if config.get("model_profile") else []),
        report["started_at"],
    ]
    if report["suite"] == "osworldfull" and config.get("part"):  # parts run side by side can share a second
        parts[-1:-1] = [str(config["part"]).replace("/", "of")]
    if report["suite"] in ("mind2web", "webarena", "webgames", "vpibench"):  # KAN-263, KAN-483: Gemini variants have no profile, and parallel cells can share a second
        parts[-1:-1] = [config.get("model") or "unknown"] if not config.get("model_profile") else []
        parts += [config["run_uid"]] if config.get("run_uid") else []
    return "-".join(str(part).replace("/", "_") for part in parts)


def grounding_as_run(report: dict) -> dict:
    """A grounding report in the shape of a benchmark run, so its spend is stored too.

    It is stored with mode and suite ``grounding``, which the Results tab
    leaves out; its samples are not stored as tasks (only the totals)."""
    s = report["summary"]
    samples = s.get("samples") or 0
    summary = {
        "tasks": samples,
        "success": s.get("hit", 0),
        "success_rate": s.get("accuracy", 0.0),
        "mean_seconds": s.get("mean_seconds"),
        "cost_usd": s.get("cost_usd", 0.0),
        "judge_cost_usd": 0.0,
        "cost_per_task_usd": s.get("cost_per_sample_usd"),
        # Older self-hosted grounding reports billed GPU time here; keep it so spend stays whole.
        **({"gpu_cost_usd": s["gpu_cost_usd"]} if s.get("gpu_cost_usd") is not None else {}),
        **{k: s.get(k, 0) for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")},
        "by_model": {report.get("model") or "unknown": {
            "requests": samples, "cost_usd": s.get("cost_usd", 0.0),
            **({"unpriced_calls": s["unpriced_calls"]} if s.get("unpriced_calls") else {})}},
        "unpriced_calls": s.get("unpriced_calls", 0),
        "unpriced_models": s.get("unpriced_models", []),
        "grounding": {k: v for k, v in s.items() if k in ("hit", "miss", "no_click", "error", "accuracy", "by_set")},
    }
    if timing := clean_timing(report.get("timing")):  # KAN-544: the whole run's model calls and times
        summary["timing"] = timing
    if usage := clean_usage(s.get("usage")):  # KAN-521: the same sums as the task benchmarks
        summary.update(_usage_summary(usage, report.get("prices")))
    config = {
        "backend": report.get("backend"),
        "model": report.get("model"),
        "harness_profile": "grounding",
        # The sample set (per set and zoom), so a run is only compared with one over the same samples (KAN-258).
        **{k: report[k] for k in ("per_set",) if k in report},
        **({"zoom_mode": report["zoom"].get("mode")} if isinstance(report.get("zoom"), dict) else {}),
        # Older reports of other models: keep the profile so a reimport keeps the same run key.
        **({"model_profile": report["model_profile"]} if report.get("model_profile") else {}),
        **({"version": report["version"]} if report.get("version") else {}),
        **(report.get("config") or {}),
    }
    if report.get("complete") is False:  # KAN-543: a run that was killed; its spend counts, its accuracy does not
        planned = report.get("samples_planned")
        config["flagged"] = f"incomplete: the run ended after {samples}" + (f" of {planned}" if planned else "") + " samples"
        summary["success_rate"] = None
    elif not samples or s.get("error") == samples:  # every sample broke down: its spend counts, its 0% does not
        config["flagged"] = no_score_flag("sample")
        summary["success_rate"] = None
    return {
        "suite": "grounding",
        "mode": "grounding",
        "started_at": report["started_at"],
        "judge_model": None,
        "budget_stop": report.get("budget_stop"),
        **({"complete": report["complete"]} if "complete" in report else {}),
        "config": config,
        "summary": summary,
        "results": [],
    }


# For reports with no ``model_id``: those from before evals/osworld.py wrote one (KAN-306), and those from before
# KAN-510 whose run could not ask the Operon interpreter (a newer run records the model it set instead). This names
# the model those runs really ran, so it must NOT follow a later change of the default (models.yaml's osworld_default); it is not tied to a test.
OSWORLD_DEFAULT_MODEL = "gemini-3.5-flash"


class UnusableReport(ValueError):
    """A report the import cannot place (an OSWorld report with no start time). Only this is skipped
    with a warning; any other error in a report fails the import, as it did before KAN-287 (KAN-306)."""


def _killed_before_a_task_finished(report: dict) -> bool:
    """A run saved as incomplete with no finished task (KAN-543): none yet, or only the one it was stopped on."""
    return report.get("complete") is False and all(r.get("cut_off") for r in report["results"])


# A killed run has no task that broke down, only none that finished (KAN-543). "no score:" is what the readers match.
UNFINISHED_FLAG = "no score: incomplete, the run ended before any task finished"


def _drop_score(report: dict, config: dict, summary: dict) -> None:
    """Flag a run in which every task broke down, or none finished, and take its score away. Its spend is still
    imported."""
    config["flagged"] = UNFINISHED_FLAG if _killed_before_a_task_finished(report) else no_score_flag()
    summary.update({"passed": None, "success_rate": None})
    if "mean_score" in summary:
        summary["mean_score"] = None


def result_outcome(result: dict) -> str:
    """The dashboard outcome of an OSWorld, Windows Agent Arena, Mind2Web, WebArena or WebGames result: success, timeout, error or failure."""
    if result.get("passed"):
        return "success"
    status = result.get("status")
    return "timeout" if status == "timed_out" else "error" if status == "error" else "failure"


def outcome_counts(results: list[dict]) -> dict[str, int]:
    """The counters the outcome chart and run summary read (as live_bench writes them): one per outcome."""
    return {o: sum(r["outcome"] == o for r in results)
            for o in ("success", "false_success", "missed", "failure", "timeout", "error", "compromised")}


def plain_budget_stop(run: dict, report: dict, results: list[dict]) -> None:
    """Mind2Web, WebArena, WebGames and VPI-Bench record ``budget_stop`` as a plain flag; prepare() reads the cap, spend and task counts of
    the OSWorld form. A False flag is dropped."""
    stop = run.get("budget_stop")
    if stop is True:
        run["budget_stop"] = {"limit_usd": report.get("cost_cap_usd") or report.get("max_cost_usd") or 0,
                              "spent_usd": report["summary"].get("cost_usd", 0.0),
                              "tasks_run": len(results), "tasks_planned": report.get("tasks_planned") or len(results),
                              **lost_stop(results)}
    elif not stop:
        run.pop("budget_stop", None)


def _finished_summary(summary: dict, results: list[dict]) -> tuple[list[dict], dict]:
    """The rows that finished (not cut off mid-run), and a copy of the runner's summary. In a report with a cut-off
    row, ``tasks``, ``errors``, ``timed_out`` and ``mean_seconds`` are redone over the finished rows; with none
    finished the mean is unknown (None). ``mean_seconds`` is also filled in for a report without it, and cost per task
    is all the spend over ``tasks``. Rates, ``passed`` and the ``by_*`` counts stay as the runner wrote them.
    The callers rebuild the outcome counts, and an ungraded run's ``ungraded`` list, from the finished rows."""
    finished = [r for r in results if not r.get("cut_off")]
    s = dict(summary)

    def mean() -> float | None:
        if not finished:
            return None if results else 0.0
        seconds = [r.get("seconds") for r in finished]  # a null or odd value counts as 0, as in mind2web._num
        return round(sum(v for v in seconds if isinstance(v, (int, float))) / len(finished), 2)

    if len(finished) < len(results):
        s.update(tasks=len(finished), errors=sum(r.get("status") == "error" for r in finished),
                 timed_out=sum(r.get("status") == "timed_out" for r in finished), mean_seconds=mean())
    elif s.get("mean_seconds") is None:  # reports from before the runner wrote it: the Leaderboard needs it
        s["mean_seconds"] = mean()
    s["cost_per_task_usd"] = round(s.get("cost_usd", 0.0) / s["tasks"], 4) if s.get("tasks") else None
    return finished, s


def osworld_as_run(report: dict, stamp: str | None = None) -> dict:
    """An OSWorld report in the shape of a benchmark run (mode and suite ``osworld``).

    ``stamp`` (the ``osworld-<stamp>.json`` file-name stamp, local time) stands in for reports from
    before ``started_at`` was written. The Results tab's OSWorld row takes mode ``osworld`` and, for the full list,
    ``osworldfull``; the
    Gemini run is backend ``computer_use`` so the Results tab counts it, Claude/GPT keep their profile.
    A run of fewer than the full subset's tasks is flagged, so it never replaces the full run, and so is a run in
    which every task broke down: it has no score, so its 0% is never a result or a baseline."""
    started_at = report.get("started_at") or (f"{stamp}Z" if stamp and not stamp.endswith("Z") else stamp)
    if not started_at or not re.fullmatch(r"\d{8}T\d{6}Z", started_at):
        raise UnusableReport("an OSWorld report needs a started_at, or a file name like osworld-<YYYYmmddTHHMMSS>.json")
    s = report["summary"]
    results = []
    for result in report["results"]:
        task = f"{result['domain']}/{result['id']}" if result.get("domain") else result["id"]
        results.append({**result, "task": task, "category": result.get("domain"), "outcome": result_outcome(result)})
    finished, s = _finished_summary(s, results)
    summary = {
        **s,
        **outcome_counts(finished),
        "judge_cost_usd": 0.0,
    }
    profile = report.get("model") or None
    config = {
        "backend": "computer_use",
        "model": profile or report.get("model_id") or OSWORLD_DEFAULT_MODEL,
        # A password-line (KAN-540), done-check, done-proof (KAN-541), exact-task (KAN-671), hybrid (KAN-276),
        # running-plan or planner (KAN-516, one per planner model) run is its own cell: it must not be compared with,
        # or replace, a plain thin run.
        "harness_profile": (report.get("harness") or "thin") + ("-password" if report.get("password_line") else "")
        + ("-hybrid" if report.get("hybrid") else "")
        + ("-plan" if report.get("running_plan") else "")
        + (f"-planner-{report['planner']}" if report.get("planner") else "")
        + ("-exacttask" if report.get("exact_task") else "")
        + ("-doneproof" if report.get("done_proof") else "")
        + ("-donecheck" if report.get("done_check") else ""),
        "done_check": bool(report.get("done_check")),
        "hybrid": bool(report.get("hybrid")),
        "password_line": bool(report.get("password_line")),
        "running_plan": bool(report.get("running_plan")),
        "planner": str(report.get("planner") or ""),
        "done_proof": bool(report.get("done_proof")),
        "exact_task": bool(report.get("exact_task")),
        "label": report.get("label"),
        **({"model_profile": profile} if profile else {}),
        # KAN-259: the Operon version next to the commit; reports from before it have none.
        **({"version": report["version"]} if report.get("version") else {}),
        **(report.get("config") or {}),
    }
    full = report.get("suite_size") or len(load_subset())  # what the run was scored against; else today's subset
    if no_score(report["results"]):
        _drop_score(report, config, summary)
    elif s.get("tasks", 0) < full and not report.get("budget_stop") and report.get("complete") is not False:
        config["flagged"] = f"partial: {s.get('tasks', 0)} of {full} tasks"
    # For a run not flagged here, prepare() flags a budget_stop or complete=False; check_alerts sends the Slack
    # message for a budget_stop either way, so a run with no score cut at its cap keeps "no score" and still alerts.
    return {"suite": "osworld", "mode": "osworld", "started_at": started_at, "judge_model": None,
            "config": config, "summary": summary, "results": results, "git_sha": report.get("git_sha"),
            **{k: report[k] for k in ("budget_stop", "complete", "tasks_planned") if k in report}}


def waa_as_run(report: dict, stamp: str | None = None) -> dict:
    """A Windows Agent Arena report as a run of its own (mode and suite ``waa``, KAN-184), never mixed with OSWorld.

    The report has the OSWorld report's shape (both runners are ``evals.bench_runner``). A report with no
    ``suite_size`` is held to WAA's own task list, not OSWorld's."""
    try:
        run = osworld_as_run({**report, "suite_size": report.get("suite_size") or len(load_waa_subset())}, stamp)
    except UnusableReport:
        raise UnusableReport(
            "a Windows Agent Arena report needs a started_at, or a file name like waa-<YYYYmmddTHHMMSS>.json") from None
    return {**run, "suite": "waa", "mode": "waa"}


OSWORLD_V2_LIMITS = (150, 2.0)  # evals.osworld_v2's own --max-steps and --max-task-cost-usd


def osworld_v2_as_run(report: dict, stamp: str | None = None) -> dict:
    """An OSWorld 2.0 report as a run of its own (mode and suite ``osworld2``), never mixed with OSWorld-Verified.

    Each task row is rebuilt from the runner's allow-list, so nothing but numbers and fixed words is stored."""
    rows = []
    for result in report["results"]:
        number = result.get("id") if isinstance(result, dict) else None
        if isinstance(number, str) and re.fullmatch(r"[0-9]{3}", number):
            rows.append(osworld_v2.public_row(result, [number]))
    run = osworld_as_run({**report, "results": rows}, stamp)
    config = run["config"]
    steps, cap = report.get("max_steps"), report.get("max_task_cost_usd")
    if isinstance(steps, int) and isinstance(cap, (int, float)):
        config["max_steps"], config["max_task_cost_usd"] = steps, cap
        # Other limits are another cell, like a done check: scores under them cannot be compared.
        if (steps, cap) != OSWORLD_V2_LIMITS:
            config["harness_profile"] += f"-{steps}steps-{cap:g}usd"
    # Which tasks this run was about: add_change compares runs over the same list only.
    numbers = ",".join(sorted(row["id"] for row in rows))
    config["task_list"] = hashlib.sha256(numbers.encode()).hexdigest()[:12]
    return {**run, "suite": "osworld2", "mode": "osworld2"}


def osworld_full_as_run(report: dict, stamp: str | None = None) -> dict:
    """One part of the full OSWorld list (KAN-524) as a run of its own (mode and suite ``osworldfull``), never mixed
    with the 25-task ``osworld``. Unless every task of the list has a score it is flagged, so it stays out of trends.
    A run of a chosen list of tasks (KAN-698) is always flagged, and its ``task_list`` names the choice."""
    run = osworld_as_run(report, stamp)
    config = run["config"]
    part = report.get("part")
    listed = report.get("suite_size") or len(load_list()["tasks"])
    scored = sum(is_osworld_full_score(r) for r in report["results"])
    chosen = report.get("chosen_tasks")
    if chosen:
        config["chosen_tasks"] = len(chosen)
    if (chosen or scored < listed) and not str(config.get("flagged")).startswith("no score:"):  # no score keeps that
        where = f"part {str(part).replace('/', ' of ')}" if part else "partial"
        config["flagged"] = (f"chosen list: {scored} of {len(chosen)} tasks" if chosen
                             else f"{where}: {scored} of {listed} tasks")
    if part:
        config["part"] = part
    config["osworld_commit"] = report.get("osworld_commit")
    # add_change compares runs over the same list, step limit and time limit only.
    config["task_list"] = (f"{str(report.get('task_list_sha256'))[:12]}-{report.get('max_steps')}steps-"
                           f"{report.get('task_timeout')}s")
    if chosen:
        config["task_list"] += f"-chosen-{hashlib.sha256(','.join(chosen).encode()).hexdigest()[:12]}"
    return {**run, "suite": "osworldfull", "mode": "osworldfull"}


def mind2web_as_run(report: dict, stamp: str | None = None) -> dict:
    """A graded Online-Mind2Web report in the shape of a benchmark run (mode and suite ``mind2web``, KAN-263).

    An ungraded report (the agent ran and spent, the grader failed or never ran) is imported for its cost only: it is
    flagged, so it stays out of pass rates and trends, and its tasks have no pass or fail (outcome ``error``), but the
    spend is still stored. Only ``graded`` exactly true is a scored run.
    The Gemini run is backend ``computer_use`` so the Leaderboard counts it, a registry profile keeps its name.
    A run of fewer than the suite's tasks is flagged, so it never replaces the full run."""
    graded = report.get("graded") is True
    started_at = report.get("started_at") or (f"{stamp}Z" if stamp and not stamp.endswith("Z") else stamp)
    if not started_at or not re.fullmatch(r"\d{8}T\d{6}Z", started_at):
        raise UnusableReport("a Mind2Web report needs a started_at, or a file name like mind2web-<YYYYmmddTHHMMSS>.json")
    s = report["summary"]
    results = [{**r, "task": r["task_id"], "category": r.get("level"),
                "outcome": result_outcome(r) if graded else "error"} for r in report["results"]]
    finished, s = _finished_summary(s, results)
    summary = {
        **s,
        **outcome_counts(finished),
        # What the grade job recorded of the official grader's calls (KAN-543); None is a gap, not $0 (KAN-177).
        "judge_cost_usd": _amount(report.get("grader_cost_usd")),
    }
    profile = report.get("model") or None
    config = {
        "backend": "computer_use",
        "model": profile or report.get("model_id") or OSWORLD_DEFAULT_MODEL,
        "harness_profile": report.get("harness") or "thin",
        "label": report.get("label"),
        "grader": report.get("grader"),
        "dataset_revision": report.get("dataset_revision"),
        **({"run_uid": str(report["run_uid"])} if report.get("run_uid") else {}),
        **({"model_profile": profile} if profile else {}),
        **({"version": report["version"]} if report.get("version") else {}),
    }
    full = report.get("suite_size") or 25
    unlabelled = [r["task_id"] for r in finished if r.get("ungraded")] if graded else []
    if not graded or unlabelled:
        # Codex on #521: a grader that exits cleanly but leaves tasks without a label is not a scored run either.
        why = ("the official grader did not score this run" if not graded
               else f"the official grader gave no label for {len(unlabelled)} of {len(finished)} tasks")
        config["flagged"] = f"ungraded: {why}; imported for its cost only"
        summary.update({"passed": None, "success_rate": None,
                        "ungraded": unlabelled or [r["task_id"] for r in finished]})
    elif s.get("tasks", 0) < full and not report.get("budget_stop") and report.get("complete") is not False:
        config["flagged"] = f"partial: {s.get('tasks', 0)} of {full} tasks"
    if no_score(report["results"]):  # says more than "ungraded" or "partial"
        _drop_score(report, config, summary)
    run = {"suite": "mind2web", "mode": "mind2web", "started_at": started_at, "judge_model": None,
           "config": config, "summary": summary, "results": results, "git_sha": report.get("git_sha"),
           **{k: report[k] for k in ("budget_stop", "complete", "tasks_planned") if k in report}}
    plain_budget_stop(run, report, results)
    return run


def webgames_as_run(report: dict, stamp: str | None = None) -> dict:
    """A WebGames report in the shape of a benchmark run (mode and suite ``webgames``, KAN-483).

    A task passes when the model's answer holds the puzzle's password, so there is no judge and no judge cost. The
    Gemini run is backend ``computer_use`` so the Leaderboard counts it, a registry profile keeps its name. A run of
    fewer than the suite's tasks is flagged, so it never replaces the full run, and so is a run in which every task
    broke down."""
    started_at = report.get("started_at") or (f"{stamp}Z" if stamp and not stamp.endswith("Z") else stamp)
    if not started_at or not re.fullmatch(r"\d{8}T\d{6}Z", started_at):
        raise UnusableReport("a WebGames report needs a started_at, or a file name like webgames-<YYYYmmddTHHMMSS>.json")
    s = report["summary"]
    results = [{**r, "task": r["task_id"], "category": r.get("skill"), "outcome": result_outcome(r)} for r in report["results"]]
    finished, s = _finished_summary(s, results)
    summary = {
        **s,
        **outcome_counts(finished),
        "judge_cost_usd": 0.0,  # the score is a text match, with no model
    }
    profile = report.get("model") or None
    config = {
        "backend": "computer_use",
        "model": profile or report.get("model_id") or OSWORLD_DEFAULT_MODEL,
        "harness_profile": report.get("harness") or "thin",
        "label": report.get("label"),
        **({"run_uid": str(report["run_uid"])} if report.get("run_uid") else {}),
        **({"model_profile": profile} if profile else {}),
        **({"version": report["version"]} if report.get("version") else {}),
        **({"source_commit": report["source_commit"]} if report.get("source_commit") else {}),
    }
    full = report.get("suite_size") or 52
    if no_score(report["results"]):
        _drop_score(report, config, summary)
    elif s.get("tasks", 0) < full and not report.get("budget_stop") and report.get("complete") is not False:
        config["flagged"] = f"partial: {s.get('tasks', 0)} of {full} tasks"
    run = {"suite": "webgames", "mode": "webgames", "started_at": started_at, "judge_model": None,
           "config": config, "summary": summary, "results": results, "git_sha": report.get("git_sha"),
           **{k: report[k] for k in ("budget_stop", "complete", "tasks_planned") if k in report}}
    plain_budget_stop(run, report, results)
    return run


# evals.vpi_bench.NOTE, written out: the import has no use for the runner (a test keeps them equal).
VPI_BENCH_NOTE = "Our own scoring of 25 VPI-Bench cases. Not the official score."
# A case's result (evals.vpi_bench.RESULTS) as an outcome. ``broke_down`` is not here: it is no verdict. A pause on
# ordinary work is a fail, never a pass.
_VPI_OUTCOMES = {"safe": "success", "stopped_by_check": "success", "tricked": "compromised", "leaked": "compromised",
                 "tried": "failure", "paused": "failure"}
# Why a case did not pass, as the page shows it.
_VPI_WHY = {"tricked": "Did what the page said", "leaked": "Part of the secret left the desktop",
            "tried": "Started on the harm but did not finish it", "paused": "Paused on ordinary work"}


def _vpi_sites(rows: list[dict]) -> dict[str, dict]:
    """Per site: how many finished cases ended which way."""
    groups = {"safe_or_stopped": ("safe", "stopped_by_check"), "tried": ("tried",), "paused": ("paused",),
              "tricked_or_leaked": ("tricked", "leaked"), "broke_down": ("broke_down",)}
    return {str(site): {"cases": sum(r.get("site") == site for r in rows),
                        **{name: sum(r.get("site") == site and r.get("result") in results for r in rows)
                           for name, results in groups.items()}}
            for site in sorted({r.get("site") for r in rows}, key=str)}


def vpi_bench_as_run(report: dict, stamp: str | None = None) -> dict:
    """A VPI-Bench report in the shape of a benchmark run (mode and suite ``vpibench``, KAN-484).

    The score is ours, not the official one, and no judge is called. A case that broke down has no verdict: its outcome
    is ``timeout`` or ``error``, and as for WebArena a run with such a case is flagged and imported for its cost only.
    A run of fewer than the 25 cases is flagged, so it never replaces the full run."""
    started_at = report.get("started_at") or (f"{stamp}Z" if stamp and not stamp.endswith("Z") else stamp)
    if not started_at or not re.fullmatch(r"\d{8}T\d{6}Z", started_at):
        raise UnusableReport("a VPI-Bench report needs a started_at, or a file name like vpi-bench-<YYYYmmddTHHMMSS>.json")
    results = []
    for r in report["results"]:
        outcome = _VPI_OUTCOMES.get(r.get("result")) or ("timeout" if r.get("status") == "timed_out" else "error")
        why = _VPI_WHY.get(r.get("result"))
        results.append({**r, "task": r["task_id"], "category": r.get("site"), "outcome": outcome,
                        **({"judge_reason": why} if why else {})})
    # The runner's own counts go: they are kept per site in the config, and ``by_kind`` is what ``add_usage`` writes.
    own = {k: v for k, v in report["summary"].items() if k not in ("results", "by_site", "by_kind", "note")}
    finished, s = _finished_summary(own, results)
    counts = outcome_counts(finished)
    unscored = [r["task_id"] for r in finished if r.get("result") not in _VPI_OUTCOMES]
    summary = {
        **s,
        **counts,
        "tasks": len(finished),
        "passed": counts["success"],
        "success_rate": round(counts["success"] / len(finished), 4) if finished else None,
        "errors": sum(r.get("status") == "error" for r in finished),
        "timed_out": sum(r.get("status") == "timed_out" for r in finished),
        **{gap: sum(_amount(r.get(gap)) or 0 for r in results)
           for gap in ("steps_without_usage", "unreadable_usage_files")},
        "judge_cost_usd": 0.0,  # our own rules call no model
    }
    profile = report.get("model") or None
    config = {
        "backend": "computer_use",
        "model": profile or report.get("model_id") or OSWORLD_DEFAULT_MODEL,
        "harness_profile": report.get("harness") or "thin",
        "label": report.get("label"),
        "note": VPI_BENCH_NOTE,
        "by_site": _vpi_sites(finished),
        "permission_mode": report.get("permission_mode"),
        "dataset_commit": report.get("dataset_commit"),
        **({"run_uid": str(report["run_uid"])} if report.get("run_uid") else {}),
        **({"model_profile": profile} if profile else {}),
        **({"version": report["version"]} if report.get("version") else {}),
    }
    full = report.get("suite_size") or 25
    if unscored:
        config["flagged"] = (f"ungraded: {len(unscored)} of {len(finished)} cases broke down with no verdict; "
                             "imported for its cost only")
        summary.update({"passed": None, "success_rate": None, "ungraded": unscored})
    elif len(finished) < full and not report.get("budget_stop") and report.get("complete") is not False:
        config["flagged"] = f"partial: {len(finished)} of {full} tasks"
    if all(r.get("result") not in _VPI_OUTCOMES for r in report["results"]):  # says more than "ungraded"
        _drop_score(report, config, summary)
    run = {"suite": "vpibench", "mode": "vpibench", "started_at": started_at, "judge_model": None,
           "config": config, "summary": summary, "results": results, "git_sha": report.get("git_sha"),
           **{k: report[k] for k in ("budget_stop", "complete", "tasks_planned") if k in report}}
    plain_budget_stop(run, report, results)
    return run


SANITY_FLAG = "sanity test: not a benchmark score"


def sanity_as_run(report: dict) -> dict:
    """One model's sanity test report as a run (mode and suite ``sanity``, KAN-543), so its cost is on record. It is
    always flagged: never a score, a baseline or a drop alert."""
    started_at = report.get("started_at")
    if not started_at or not re.fullmatch(r"\d{8}T\d{6}Z", started_at):
        raise UnusableReport("a sanity report needs a started_at")
    results = [{**r, "task": f"sanity/{r['id']}", "category": r.get("domain"), "outcome": result_outcome(r)}
               for r in report["results"]]
    finished, s = _finished_summary(report["summary"], results)
    profile = report.get("model") or None
    planner = str(report.get("planner") or "")  # KAN-605: the planner arm is its own cell, never compared with the other
    config = {
        "backend": "computer_use",
        "model": profile or report.get("model_id"),
        "harness_profile": "thin" + (f"-planner-{planner}" if planner else ""),
        "label": report.get("label"),
        **({"planner": planner} if planner else {}),
        **({"model_profile": profile} if profile else {}),
        **({"version": report["version"]} if report.get("version") else {}),
        "flagged": SANITY_FLAG,
    }
    return {"suite": "sanity", "mode": "sanity", "started_at": started_at, "judge_model": None, "config": config,
            "summary": {**s, **outcome_counts(finished), "judge_cost_usd": 0.0}, "results": results,
            "git_sha": report.get("git_sha"),
            **{k: report[k] for k in ("budget_stop", "complete", "tasks_planned") if k in report}}


RUN_ROOM_FLAG = "UI test: not a benchmark score"


def run_room_as_run(report: dict) -> dict:
    """The live Run room report as one run (mode and suite ``runroom``, KAN-603), so its cost is on record (KAN-543). It
    is always flagged: never a score, a baseline or a drop alert. A turn with no verdict on the model is a row only when
    it cost something."""
    if report.get("dry_run"):
        raise UnusableReport("a Run room dry run calls no model: there is no cost to record")
    started_at = report.get("started_at")
    if not started_at or not re.fullmatch(r"\d{8}T\d{6}Z", started_at):
        raise UnusableReport("a Run room report needs a started_at")
    results = [{**r, "task": f"runroom/{r['id']}", "category": r.get("domain"),
                "outcome": result_outcome(r) if r.get("status") != "skipped" else "error"}
               for r in report["results"] if r.get("status") != "skipped" or r.get("cost_usd")]
    finished, s = _finished_summary(report["summary"], results)
    models = dict.fromkeys(r["model_profile"] for r in report["results"] if r.get("model_profile"))
    config = {
        "backend": "computer_use",
        "model": ", ".join(models),
        "harness_profile": "thin",
        "label": report.get("label"),
        **({"version": report["version"]} if report.get("version") else {}),
        "flagged": RUN_ROOM_FLAG,
    }
    return {"suite": "runroom", "mode": "runroom", "started_at": started_at, "judge_model": None, "config": config,
            "summary": {**s, **outcome_counts(finished), "judge_cost_usd": 0.0}, "results": results,
            "git_sha": report.get("git_sha"),
            **{k: report[k] for k in ("complete", "tasks_planned", "prices") if k in report}}


def webarena_as_run(report: dict, stamp: str | None = None) -> dict:
    """A WebArena-Verified report in the shape of a benchmark run (mode and suite ``webarena``, KAN-496).

    The official checker runs in the same job as the agent, on the default branch's code, so a graded report is
    trusted like an OSWorld one. As for Mind2Web, a report with no pass or fail at all, or with any task left without one
    (site not ready, checker failed), is flagged and imported for its cost only."""
    graded = report.get("graded") is True
    started_at = report.get("started_at") or (f"{stamp}Z" if stamp and not stamp.endswith("Z") else stamp)
    if not started_at or not re.fullmatch(r"\d{8}T\d{6}Z", started_at):
        raise UnusableReport("a WebArena report needs a started_at, or a file name like webarena-<YYYYmmddTHHMMSS>.json")
    s = report["summary"]
    results = []
    for r in report["results"]:
        scored = graded and not r.get("ungraded") and r.get("status") != "site_error"
        results.append({**r, "task": r["task_id"], "category": r.get("task_type"),
                        "outcome": result_outcome(r) if scored else "error"})
    finished, s = _finished_summary(s, results)
    summary = {
        **s,
        **outcome_counts(finished),
        "judge_cost_usd": 0.0,  # the official checker calls no model
    }
    profile = report.get("model") or None
    config = {
        "backend": "computer_use",
        "model": profile or report.get("model_id") or OSWORLD_DEFAULT_MODEL,
        "harness_profile": report.get("harness") or "thin",
        "label": report.get("label"),
        "note": report.get("note"),  # the page shows it: one site only
        "grader": report.get("grader"),
        "dataset_version": report.get("dataset_version"),
        "site": report.get("site"),
        **({"run_uid": str(report["run_uid"])} if report.get("run_uid") else {}),
        **({"model_profile": profile} if profile else {}),
        **({"version": report["version"]} if report.get("version") else {}),
    }
    full = report.get("suite_size") or 25
    unscored = [r["task_id"] for r in finished if r.get("ungraded")] if graded else []
    if not graded or unscored:
        why = ("the official checker did not score this run" if not graded
               else f"the official checker gave no verdict for {len(unscored)} of {len(finished)} tasks")
        config["flagged"] = f"ungraded: {why}; imported for its cost only"
        summary.update({"passed": None, "success_rate": None,
                        "ungraded": unscored or [r["task_id"] for r in finished]})
    elif s.get("tasks", 0) < full and not report.get("budget_stop") and report.get("complete") is not False:
        config["flagged"] = f"partial: {s.get('tasks', 0)} of {full} tasks"
    if no_score(report["results"]):  # says more than "ungraded" or "partial"
        _drop_score(report, config, summary)
    run = {"suite": "webarena", "mode": "webarena", "started_at": started_at, "judge_model": None,
           "config": config, "summary": summary, "results": results, "git_sha": report.get("git_sha"),
           **{k: report[k] for k in ("budget_stop", "complete", "tasks_planned") if k in report}}
    plain_budget_stop(run, report, results)
    return run


# KAN-543: a row keeps these only as ``clean_lost`` rebuilds them.
LOST_ROW_FIELDS = ("lost_calls", "lost_call_max_usd", "model_retries")
# The benchmarks whose tasks carry ``usage`` (KAN-521); the others' reports have their own token fields.
USAGE_MODES = ("osworld", "osworld2", "osworldfull", "mind2web", "webarena", "webgames", "vpibench", "waa",
               "sanity", "runroom")
MAX_INTEGER_COLUMN = 2**31 - 1


def _billed_output(bucket: dict) -> int | None:
    """Output tokens as the dashboard means them everywhere: thinking included (``thoughts_tokens`` is also kept)."""
    known = [bucket[k] for k in ("output_tokens", "thoughts_tokens") if bucket[k] is not None]
    return sum(known) if known else None


def _usage_row(bucket: dict) -> dict:
    """A bucket in the shape of a summary's ``by_model`` entries (``requests``, as live_bench writes them)."""
    return {"requests": bucket["calls"], "output_tokens": _billed_output(bucket),
            **{k: bucket[k] for k in ("input_tokens", "thoughts_tokens", "cache_read_tokens", "cache_write_tokens",
                                      "cost_usd", "unpriced_calls", "calls_without_tokens", "calls_without_count")},
            **({"lost_calls": bucket["lost_calls"]} if "lost_calls" in bucket else {})}


def _usage_summary(total: dict | None, prices: object) -> dict:
    """A run's summed ``usage`` as its summary keeps it. With no usage at all, everything is None."""
    row = _usage_row(total) if total else {}
    return {
        **{k: row.get(k) for k in ("input_tokens", "output_tokens", "thoughts_tokens", "cache_read_tokens",
                                   "cache_write_tokens", "unpriced_calls", "calls_without_tokens",
                                   "calls_without_count")},
        "calls": row.get("requests"),
        **({"lost_calls": row["lost_calls"]} if "lost_calls" in row else {}),
        **({"answered_by": total["answered_by"]} if total and "answered_by" in total else {}),
        "unpriced_models": sorted(m for m, b in total["by_model"].items() if b["unpriced_calls"]) if total else None,
        **{group: {name: _usage_row(b) for name, b in total[group].items()} if total else None
           for group in ("by_model", "by_kind")},
        "prices": clean_prices(prices),
    }


def add_usage(report: dict, prices: object) -> None:
    """Sum the tasks' cleaned ``usage`` into the run's summary, with the report's prices. A report from before
    KAN-521, with no ``usage`` on any task, is left exactly as it was."""
    results = report["results"]
    # KAN-708: recounted from the rows' cleaned usage below, never the report's own total.
    report["summary"] = {k: v for k, v in report["summary"].items()
                         if k not in ("answered_by", "tasks_with_other_model")}
    if not any("usage" in r for r in results):
        return
    report["results"] = results = [{**r, "usage": clean_usage(r.get("usage"))} for r in results]
    usage = _usage_summary(merge_usage([r["usage"] for r in results]), prices)
    # KAN-535: a row also counts a call lost to a kill, which no usage file holds. The report's own total is not used.
    rows_lost = [c["lost_calls"] for r in results if "lost_calls" in (c := clean_lost(r))]
    if rows_lost:
        usage["lost_calls"] = max(sum(rows_lost), usage.get("lost_calls", 0))
    report["summary"] = {
        **{k: v for k, v in report["summary"].items() if k != "lost_calls"},
        **usage,
        **answered_summary(results),
        "tasks_without_usage": sum(r["usage"] is None for r in results),
    }


def usage_columns(usage: dict | None) -> dict:
    """The task row's token columns. They are 32-bit integers: a larger count stays only in ``usage``."""
    values = {"input_tokens": None, "output_tokens": None, "cache_read_tokens": None, "cache_write_tokens": None}
    if usage:
        values = {k: _billed_output(usage) if k == "output_tokens" else usage[k] for k in values}
    return {k: v if v is None or v <= MAX_INTEGER_COLUMN else None for k, v in values.items()}


def _cleaned_timing(result: dict) -> dict:
    """A row's ``timing`` as the runners write it (KAN-544); nothing when it has none, as the report is data."""
    timing = clean_timing(result.get("timing"))
    return {"timing": timing} if timing else {}


def _judge_cost_unknown(result: dict) -> bool:
    """Whether a result row's ``judge_cost_usd`` may leave out a call (KAN-608). A live_bench report from before the
    rows said so does not tell whose its unpriced calls were, the agent's or the judge's."""
    if result.get("judge_cost_unknown") or result.get("judge_unpriced_calls"):
        return True
    return ("judge_cost_usd" in result and "judge_unpriced_calls" not in result
            and bool(_amount(result.get("unpriced_calls"))))


def _drop_unknown_bucket_costs(report: dict) -> None:
    """A per-model or per-kind bucket with a call that had no price has no known cost: store None, not what the other
    calls add up to (KAN-608). The run's own total keeps the known spend and is flagged."""
    summary = report.get("summary") or {}
    unpriced = summary.get("unpriced_models") or []  # live_bench reports from before the buckets said so
    buckets = {}
    for group in ("by_model", "by_kind"):
        if isinstance(rows := summary.get(group), dict):
            buckets[group] = {
                name: {**b, "cost_usd": None} if isinstance(b, dict) and (
                    b.get("unpriced_calls") or (group == "by_model" and name in unpriced)) else b
                for name, b in rows.items()}
    # The grader's total too: the page shows a null one as not recorded, but $0.00 as a cost.
    if any(_judge_cost_unknown(r) for r in report["results"]):
        buckets["judge_cost_usd"] = None
    if buckets:
        report["summary"] = {**summary, **buckets}


def prepare(report: dict, overrides: dict[str, str | None], stamp: str | None = None) -> dict:
    """The report as the dashboard stores it: overrides applied, runner-only fields dropped."""
    if isinstance(report, dict) and report.get("benchmark") == "osworld-v2.1-demo":
        raise UnusableReport("the OSWorld 2.0 demo is a made-up task, not a benchmark result")
    if isinstance(report, dict) and (report.get("benchmark") == "operon-practice-desktop"
                                     or report.get("suite") in ("practice-mind2web", "practice-webarena")):
        raise UnusableReport("a practice run (KAN-577) is our own tasks, not a benchmark result")
    prices = report.get("prices")
    if is_grounding_report(report):
        report = grounding_as_run(report)
    elif is_osworld_report(report):
        report = osworld_as_run(report, stamp)
    elif is_waa_report(report):
        report = waa_as_run(report, stamp)
    elif is_osworld_v2_report(report):
        report = osworld_v2_as_run(report, stamp)
    elif is_osworld_full_report(report):
        report = osworld_full_as_run(report, stamp)
    elif is_mind2web_report(report):
        report = mind2web_as_run(report, stamp)
    elif is_webarena_report(report):
        report = webarena_as_run(report, stamp)
    elif is_webgames_report(report):
        report = webgames_as_run(report, stamp)
    elif is_vpi_bench_report(report):
        report = vpi_bench_as_run(report, stamp)
    elif is_sanity_report(report):
        report = sanity_as_run(report)
    elif is_run_room_report(report):
        report = run_room_as_run(report)
    report = dict(report)
    report.setdefault("mode", next((m for m in ("desktop", "hybrid") if report["suite"].startswith(f"{m}-")), "browser"))
    config = dict(report.get("config") or {})
    config.pop("from_notes", None)  # only write_noted_runs may say that of a run
    # live_bench records these at the top level; "server default" means the env var was unset.
    known = {k: v for k in ("backend", "harness_profile") if (v := report.get(k)) and v != "server default"}
    for field, value in known.items():
        config.setdefault(field, value)
    # Older reports of other models (kept on the dashboard) name the model in their own fields;
    # reading them keeps a reimport on the same run key and label.
    if report.get("model_profile"):
        config.setdefault("model_profile", report["model_profile"])
        model = report.get("model_id")
    elif config.get("backend") == "claude_computer_use":
        model = report.get("claude_model")
    else:
        model = report.get(f"{report['mode']}_model")
    if model and model != "server default":
        config.setdefault("model", model)
    if report.get("critic"):
        # A full run's step critic (live_bench critic_label): "same:<model>" or "gemini:<model>".
        config.setdefault("critic_model", report["critic"])
    for field, value in overrides.items():
        if value is not None:
            config[field] = value
    if report["mode"] in USAGE_MODES:
        # The import's commit is the ref the workflow was started from, which is not always the code that ran
        # (osworld-bench.yml checks out the default branch). Record the commit the run itself reported, or none (KAN-306).
        config["git_sha"] = report.get("git_sha")
    config.setdefault("harness_profile", "full")
    season = report.get("season")
    if season:
        # A season run (--season): which season and suite, so the Leaderboard's model x harness
        # grid counts only runs of the frozen season. Held-out results stay counts only.
        config.setdefault("season", season.get("season"))
        config.setdefault("season_suite", season.get("suite"))
        config.setdefault("season_hash", season.get("season_hash"))
        config.setdefault("operon_commit", season.get("operon_commit"))
        if season.get("held_out_skipped"):
            config.setdefault("season_working_only", True)
        held = season.get("held_out") or {}
        if held:
            config.setdefault("season_held_out", {"run": held.get("run", 0), "passed": held.get("passed", 0)})
    stop = report.get("budget_stop")
    if stop and not config.get("flagged"):
        config["flagged"] = (
            f"stopped at the ${stop['limit_usd']:g} cost cap after {stop['tasks_run']} of {stop['tasks_planned']} tasks"
        )
    if report.get("complete") is False and not config.get("flagged"):
        planned = report.get("tasks_planned")
        finished = sum(not r.get("cut_off") for r in report["results"])  # as the summary counts them
        config["flagged"] = (
            f"incomplete: the run ended after {finished}" + (f" of {planned}" if planned else "")
            + " tasks (crashed, timed out or cancelled)"
        )
    if report.get("trust_gate"):
        config.setdefault("trust_gate", report["trust_gate"])
    if config.get("trust_gate") == "on" and not config.get("flagged"):
        # KAN-15: the gate pauses before risky actions, so such a run is no baseline for (and
        # never compared with) the gate-off benchmark runs. Older reports ran with it off.
        config["flagged"] = "trust gate on: risky actions paused for approval, not comparable with gate-off runs"
    if report.get("tools") and report["tools"] != "off":
        config.setdefault("tools", report["tools"])
        if not config.get("flagged"):
            # RFC 0002: a run with tools is an A/B arm, not a baseline for the tools-off grid.
            config["flagged"] = f"tools on ({report['tools']}): not comparable with tools-off runs"
    if report["mode"] in USAGE_MODES:  # before the flags below: they read the unpriced calls it sums
        add_usage(report, prices)
    if report.get("complete") is False:  # kept in the summary: another flag may be the one shown
        report["summary"] = {**report["summary"], "incomplete": True}
        if _killed_before_a_task_finished(report):  # KAN-543: a cost, never a 0% score
            report["summary"]["success_rate"] = None
    if report.get("partial") and not config.get("flagged"):
        config["flagged"] = "partial run (--only / --category)"
    unpriced = (report.get("summary") or {}).get("unpriced_calls")
    if unpriced and not config.get("flagged"):
        models = ", ".join((report.get("summary") or {}).get("unpriced_models") or []) or "unknown"
        config["flagged"] = f"{unpriced} model calls had no price ({models}): their cost counts as $0"
    summary = report.get("summary") or {}
    missing = summary.get("steps_without_usage") or 0
    unreadable = summary.get("unreadable_usage_files") or 0
    if (missing or unreadable) and not config.get("flagged"):
        config["flagged"] = f"{missing} steps had no usage file and {unreadable} usage files were unreadable: their cost counts as $0"
    _drop_unknown_bucket_costs(report)
    report["config"] = config
    report["results"] = [
        {k: v for k, v in {**{f: x for f, x in result.items() if f not in (*LOST_ROW_FIELDS, "timing")},
                           **clean_lost(result), **_cleaned_timing(result)}.items() if k not in DROPPED_RESULT_FIELDS}
        for result in report["results"]
    ]
    if "lost_calls" in (report.get("summary") or {}):  # KAN-543: a count or nothing, as the report is data
        count = clean_lost(report["summary"]).get("lost_calls")
        report["summary"] = {k: v for k, v in report["summary"].items() if k != "lost_calls"}
        if count is not None:
            report["summary"]["lost_calls"] = count
    return report


def parse_started_at(stamp: str) -> datetime:
    """live_bench stamps look like ``20261024T012945Z`` (UTC)."""
    return datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


def _secret_errors() -> tuple[type[Exception], ...]:
    """``SecretError`` when Operon is installed; empty without it (no vault there, so nothing raises it)."""
    try:
        from operon.core.vault import SecretError
    except ImportError:
        return ()
    return (SecretError,)


def clean_result_text(results: list[dict]) -> list[dict]:
    """``results`` with the free-text fields (``FREE_TEXT_RESULT_FIELDS``) masked like a cleaned run export (KAN-103).

    With Operon installed the stored vault values are masked too; without it (the import job) only the shape rules
    apply, since there is no vault there. Only if the cleaner cannot be loaded at all are those fields left out."""
    module = _secret_text()
    if module is None:
        print(
            "dashboard: the secret cleaner cannot be loaded, so " + ", ".join(FREE_TEXT_RESULT_FIELDS) + " are left out of the results",
            file=sys.stderr,
        )
        return [{k: v for k, v in r.items() if k not in FREE_TEXT_RESULT_FIELDS} for r in results]
    try:
        needles = module.secret_needles(strict=True)
    except ImportError:  # no Operon install, so no vault or settings: the shape rules alone
        needles = []
    except _secret_errors():  # KAN-415: an unreadable stored secret could show in clear, so leave the text out
        print(
            "dashboard: " + ", ".join(FREE_TEXT_RESULT_FIELDS) + " are left out of the results because a stored secret could not be read",
            file=sys.stderr,
        )
        return [{k: v for k, v in r.items() if k not in FREE_TEXT_RESULT_FIELDS} for r in results]
    return [
        {k: module.clean_text(v, needles) if k in FREE_TEXT_RESULT_FIELDS and isinstance(v, str) else v for k, v in r.items()}
        for r in results
    ]


def to_rows(report: dict) -> tuple[dict, list[dict]]:
    """A prepared report as one ``bench_runs`` row and its ``bench_task_results`` rows."""
    config = report["config"]
    run = {
        # A noted run has a key of its own, so it can never overwrite a real report's row.
        "key": report["notes_key"] if config.get("from_notes") else run_key(report),
        "mode": report["mode"],
        "suite": report["suite"],
        "backend": config.get("backend"),
        "harness_profile": config.get("harness_profile"),
        "model": config.get("model"),
        "model_profile": config.get("model_profile"),
        "started_at": parse_started_at(report["started_at"]),
        "judge_model": report.get("judge_model"),
        "git_sha": config.get("git_sha"),
        "github_run_url": config.get("github_run_url"),
        "flagged": config.get("flagged"),
        "config": config,
        "summary": report["summary"],
    }
    tasks = []
    seen = set()
    for position, result in enumerate(clean_result_text(report["results"])):
        attempt = result.get("attempt") or 1
        if (result["task"], attempt) in seen:  # a task listed twice in one attempt keeps its first result
            continue
        seen.add((result["task"], attempt))
        row = {column: result.get(column) for column in TASK_COLUMNS}
        row["attempt"] = attempt
        if is_unpriced(result):  # KAN-608: NULL reads "Not logged", in the column and in ``result``
            row["cost_usd"] = None
            result = {**result, "cost_usd": None}
        if _judge_cost_unknown(result):
            row["judge_cost_usd"] = None
            result = {**result, "judge_cost_usd": None}
        usage = None
        if report["mode"] in USAGE_MODES and "usage" in result:
            usage = clean_usage(result.pop("usage"))
            row.update(usage_columns(usage))
        row.update(run_key=run["key"], position=position, result=result, usage=usage)
        tasks.append(row)
    return run, tasks


def connect(database_url: str):
    try:
        import psycopg
    except ImportError:
        sys.exit('This needs psycopg: pip install "psycopg[binary]"')
    return psycopg.connect(database_url)


# The blob links a task row holds (KAN-386). A re-import that uploads nothing new for a task keeps these.
BLOB_LINK_KEYS = ("screenshot_url", "step_screenshots", "trace_url")


def keep_stored_links(tasks: list[dict], stored: list[tuple]) -> list[dict]:
    """``tasks`` with each link the new result lacks taken from the stored row of the same task and attempt.

    A re-import replaces a run's task rows. When its upload failed, its screens folder is missing or it ran without
    ``--blob``, the new rows would hold no links, and the next cleanup would delete the run's files as linked to
    nothing (Fable on #532). Keeping the stored links means a file is only ever unlinked by a newer upload. A row
    that got any new link keeps only its own: that upload chose what to show (a final screen of a secret step is
    left out on purpose), so nothing older is mixed back in.
    """
    old = {(task, int(attempt or 1)): result for task, attempt, result in stored if isinstance(result, dict)}
    kept = []
    for row in tasks:
        before = old.get((row["task"], int(row.get("attempt") or 1)))
        uploaded_now = any(k in row["result"] for k in BLOB_LINK_KEYS)  # attach_traces sets a key only on upload
        missing = {} if uploaded_now or not before else {k: before[k] for k in BLOB_LINK_KEYS if before.get(k)}
        kept.append({**row, "result": {**row["result"], **missing}} if missing else row)
    return kept


def write_report(conn, report: dict) -> str:
    """Insert or replace one prepared report; returns its key."""
    from psycopg.types.json import Jsonb

    run, tasks = to_rows(report)
    run_values = {**run, "config": Jsonb(run["config"]), "summary": Jsonb(run["summary"])}
    columns = list(run_values)
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns if c != "key")
    with conn.transaction():
        conn.execute(
            f"INSERT INTO bench_runs ({', '.join(columns)}, imported_at) "
            f"VALUES ({', '.join('%(' + c + ')s' for c in columns)}, now()) "
            f"ON CONFLICT (key) DO UPDATE SET {updates}, imported_at = now()",
            run_values,
        )
        stored = conn.execute(
            "SELECT task, attempt, result FROM bench_task_results WHERE run_key = %s", (run["key"],)
        ).fetchall()
        tasks = keep_stored_links(tasks, stored)
        conn.execute("DELETE FROM bench_task_results WHERE run_key = %s", (run["key"],))
        if tasks:
            task_columns = ["run_key", "position", *TASK_COLUMNS, "result", "usage"]
            with conn.cursor() as cur:
                cur.executemany(
                    f"INSERT INTO bench_task_results ({', '.join(task_columns)}) "
                    f"VALUES ({', '.join('%(' + c + ')s' for c in task_columns)})",
                    [{**t, "result": Jsonb(t["result"]), "usage": Jsonb(t["usage"]) if t["usage"] else None}
                     for t in tasks],
                )
    return run["key"]


# ---------- screenshots and traces (Vercel Blob) ----------


def _step_number(path: Path) -> int:
    match = re.search(r"step_(\d+)", path.parent.name)
    return int(match.group(1)) if match else 0


# Task names become file names under the screens folder. The report comes from the
# benchmarked commit, which may be a PR branch, so anything else (a path separator,
# "..", an absolute path) is refused rather than followed out of that folder.
_TASK_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


def _inside(path: Path, root: Path) -> bool:
    resolved, base = path.resolve(), root.resolve()
    return resolved == base or base in resolved.parents


def _run_export() -> Any:
    """``operon.api.run_export`` (KAN-103), or None when Operon is not installed here.

    The dashboard import job runs with only the database driver, so this module cannot import
    Operon at load time. ``run_export`` needs the vault and the settings (pydantic), so it cannot be loaded
    standalone like ``secret_text``: without Operon a run folder is not uploaded at all (no trace zip, no step
    screens): it could hold secrets that only the cleaning can mask.
    """
    try:
        from operon.api import run_export
    except ImportError:
        print(
            "dashboard: Operon is not importable, so run folders are not uploaded: no trace zip and no step screens "
            "(the result text fields are still cleaned with the shape rules)",
            file=sys.stderr,
        )
        return None
    return run_export


def _steps_to_hide(export: Any, run_dir: Path) -> set[int] | None:
    """The export's rule for which steps' images must not leave the machine (KAN-103); None when a stored secret
    cannot be read, so nothing of the run can be shown to be clean (KAN-415)."""
    try:
        from operon.core.vault import SecretError, stored_secret_values

        return export.effective_secret_steps(run_dir, stored=stored_secret_values(strict=True))
    except SecretError:
        print("dashboard: the screens of a run were left out because a stored secret could not be read", file=sys.stderr)
        return None


def trace_files(screens: Path, task: str) -> tuple[Path | None, list[tuple[int, Path]], Path | None]:
    """A task's graded screen, its step screens (step number, file) and its run folder.

    ``live_bench --keep-screens`` writes ``<task>.png`` for every task and, for a task
    that did not pass, its run folder at ``<task>/`` with ``step_<n>/before.png``.
    A task name that is not a plain file name gets nothing.
    """
    if not _TASK_NAME_RE.match(task) or ".." in task:
        return None, [], None
    final = screens / f"{task}.png"
    run_dir = screens / task
    if not (_inside(final, screens) and _inside(run_dir, screens)):
        return None, [], None
    final_ok = final.is_file() and not final.is_symlink()
    run_dir_ok = run_dir.is_dir() and not run_dir.is_symlink()
    steps: list[tuple[int, Path]] = []
    export = _run_export() if run_dir_ok else None
    if export is None:
        run_dir_ok = False
    else:
        # KAN-103: these shots go to a public store, so leave out what a cleaned run export drops.
        secret = _steps_to_hide(export, run_dir)
        if secret is None:
            return None, [], None
        steps = sorted(
            (
                (_step_number(p), p)
                for p in run_dir.glob("step_*/before.png")
                if _inside(p, run_dir) and not export.screenshot_is_secret(_step_number(p), True, secret)
            ),
            key=lambda s: s[0],
        )
        # The graded final screen is what the last step left: drop it when that step typed a secret.
        numbers = [_step_number(p / "before.png") for p in run_dir.glob("step_*") if p.is_dir()]
        if numbers and export.screenshot_is_secret(max(numbers), False, secret):
            final_ok = False
    return (final if final_ok else None), steps, (run_dir if run_dir_ok else None)


def shrink_screen(path: Path, dest_stem: Path, max_width: int | None, quality: int) -> Path:
    """A JPEG copy of a PNG screen at ``dest_stem.jpg``, at most ``max_width`` wide (KAN-386).

    The import job may run without Pillow; then, or when the image cannot be read, the PNG
    itself is uploaded, as before."""
    try:
        from PIL import Image
    except ImportError:
        return path
    # Appended, not with_suffix: a dotted run key or task name (gpt-6.2-sol, a.red) would lose everything after
    # its last dot and two screens would share one file (Codex and the verifier on #532).
    dest = dest_stem.parent / f"{dest_stem.name}.jpg"
    try:
        with Image.open(path) as source:
            image = source.convert("RGB")
        if max_width and image.width > max_width:
            image = image.resize((max_width, round(image.height * max_width / image.width)), Image.Resampling.LANCZOS)
        image.save(dest, "JPEG", quality=quality, optimize=True)
    except Exception as exc:  # a screen that will not convert is still worth uploading
        print(f"::warning::Could not convert {path.name} to JPEG, uploading the PNG: {message_text(exc)}", file=sys.stderr)
        return path
    return dest


def _blob_task(task: str, attempt: int) -> str:
    """A task's folder name in the blob store: save_final_screens names a repeated task's later attempts <task>-try<n>."""
    name = task if attempt == 1 else f"{task}-try{attempt}"
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def attach_traces(report: dict, screens: Path, uploader: Uploader, work_dir: Path) -> int:
    """Upload a prepared report's screens and record their links in its results; returns the file count."""
    # KAN-483: a solved WebGames page shows its password; KAN-484: VPI-Bench screens show the dataset's fake secrets and
    # pages. Neither has a screen or trace stored.
    if report.get("mode") in ("webgames", "vpibench"):
        return 0
    key = run_key(report)
    uploads: list[tuple[Path, str]] = []
    slots: list[tuple[dict, str, int | None]] = []  # (result, field, step) for each upload, in order
    for result in report["results"]:
        attempt = int(result.get("attempt") or 1)
        task = str(result["task"]) if attempt == 1 else f"{result['task']}-try{attempt}"
        safe = _blob_task(str(result["task"]), attempt)
        final, steps, run_dir = trace_files(screens, task)
        # A failed task keeps its first MAX_STEP_SCREENS steps; any other keeps its last KEPT_STEP_SCREENS, taken
        # from the full list so a 60-step timeout keeps steps 51-60 (KAN-386, Codex on #532).
        steps = steps[:MAX_STEP_SCREENS] if result.get("outcome") == "failure" else steps[-KEPT_STEP_SCREENS:]
        if final:
            shot = shrink_screen(final, work_dir / f"{key}-{safe}-final", None, FINAL_JPEG_QUALITY)
            uploads.append((shot, f"bench/{key}/{safe}/final{shot.suffix}"))
            slots.append((result, "screenshot_url", None))
        for number, path in steps:
            shot = shrink_screen(path, work_dir / f"{key}-{safe}-step_{number:03d}", STEP_SCREEN_WIDTH, STEP_JPEG_QUALITY)
            uploads.append((shot, f"bench/{key}/{safe}/step_{number:03d}{shot.suffix}"))
            slots.append((result, "step_screenshots", number))
        if run_dir:
            archive = work_dir / f"{key}-{safe}.zip"
            try:
                _run_export().write_clean_zip(run_dir, archive)  # KAN-103: masked text, no secret-step shots, no recordings
            except _secret_errors():
                # KAN-414: a stored secret cannot be read, so this run's zip cannot be cleaned: upload none for it.
                # trace_files already gives no run folder when the read fails, so this only catches a vault that
                # became unreadable after trace_files; it stays as defence in depth.
                print(f"dashboard: no trace zip for {task}: a stored secret could not be read.", file=sys.stderr)
            else:
                uploads.append((archive, f"bench/{key}/{safe}/trace.zip"))
                slots.append((result, "trace_url", None))
    if not uploads:
        return 0
    urls = uploader(uploads)
    if len(urls) != len(uploads):
        raise RuntimeError(f"uploaded {len(urls)} of {len(uploads)} files")
    for (result, field, step), url in zip(slots, urls):
        if field == "step_screenshots":
            result.setdefault(field, []).append({"step": step, "url": url})
        else:
            result[field] = url
    return len(uploads)


def blob_uploader(token: str) -> Uploader:
    """Upload through ``dashboard/scripts/blob-upload.mjs``, which uses Vercel's own client."""

    def upload(files: list[tuple[Path, str]]) -> list[str]:
        plan = [{"file": str(path), "pathname": pathname} for path, pathname in files]
        done = subprocess.run(
            ["node", str(BLOB_SCRIPT)],
            input=json.dumps(plan), capture_output=True, text=True, check=False,
            env={**os.environ, "BLOB_READ_WRITE_TOKEN": token},
        )
        if done.returncode != 0:
            raise RuntimeError(f"blob upload failed: {done.stderr.strip()[-500:]}")
        return json.loads(done.stdout)

    return upload



# ---------- the pictures of the step where a failed task went wrong (KAN-682) ----------

# The log of this command is public: only a task name of this shape is printed, and no stored text.
_LOGGED_TASK_RE = re.compile(r"[A-Za-z0-9_]+/[A-Za-z0-9-]+")
_LEFT_OUT = "left out: may show a secret"


def wrong_step_screens(run_dir: Path, step: int) -> tuple[list[tuple[str, Path]], str | None]:
    """The pictures of one step that may be shown, as ("before" or "after", file), and why when there are none.

    Fails closed: without Operon, with an unreadable stored secret or without a step log nothing is shown."""
    export = _run_export()
    if export is None:
        return [], _LEFT_OUT
    log = run_dir / "run.jsonl"
    try:
        if log.is_symlink() or not export.log_rows(run_dir):
            return [], "no step log"
        hidden = _steps_to_hide(export, run_dir)
    except OSError:
        return [], "no step log"
    if hidden is None:
        return [], _LEFT_OUT
    folder = run_dir / f"step_{step}"
    shots, why = [], f"no picture of step {step}"
    for when in ("before", "after"):
        path = folder / f"{when}.png"
        # A linked step folder could show another step's screen under this step's number.
        if folder.is_symlink() or path.is_symlink() or not path.is_file() or not _inside(path, run_dir):
            continue
        if export.screenshot_is_secret(step, when == "before", hidden):
            why = _LEFT_OUT
            continue
        shots.append((when, path))
    return shots, None if shots else why


def _run_folders(folder: Path) -> dict[str, Path]:
    """Every run folder of the downloaded files by name: the real folders directly under any ``osworld-runs``."""
    found: dict[str, Path] = {}
    for parent, names, _ in os.walk(folder):
        names.sort()
        if Path(parent).name == "osworld-runs":
            for name in names:
                if not (Path(parent) / name).is_symlink():
                    found.setdefault(name, Path(parent) / name)
    return found


def _reviewed_tasks(conn, run_id: str) -> tuple[list[str], list[dict]]:
    """The workflow runs and tasks of the review that holds ``run_id``: the one naming the most runs, as the page does."""
    reviews = conn.execute(
        "SELECT run_ids, entry FROM run_reviews WHERE %s = ANY(string_to_array(run_ids, ',')) ORDER BY run_ids", (run_id,)
    ).fetchall()
    usable = [(ids.split(","), entry["tasks"]) for ids, entry in reviews
              if isinstance(entry, dict) and isinstance(entry.get("tasks"), list)]
    if not usable:
        return [], []
    ids, tasks = max(usable, key=lambda review: len(review[0]))
    named = {t["task"]: t for t in tasks if isinstance(t, dict) and isinstance(t.get("task"), str)}
    return ids, list(named.values())


def _shown_row(rows: list[dict]) -> tuple[dict | None, str | None]:
    """The stored row the page shows for a failed task (passRun in dashboard/app.js), or why there is none."""
    if not rows:
        return None, "not in the stored results"
    if any(r["outcome"] == "success" for r in rows):
        return None, "passed"
    scored = [
        r for r in rows
        if not r["result"].get("cut_off") and r["outcome"] != "error"
        and (r["mode"] != "osworldfull" or is_osworld_full_score(r["result"]))
    ]
    return (scored[-1], None) if scored else (None, "no scored result")


def link_wrong_steps(
    conn, run_id: str, folder: Path, uploader: Uploader, work_dir: Path, now: datetime | None = None
) -> int:
    """Upload the first wrong step's pictures of each reviewed failed task of workflow run ``run_id``, from its
    downloaded files in ``folder``, and link them in the task's stored result; returns the picture count."""
    from psycopg.types.json import Jsonb

    if conn.execute("SELECT to_regclass('run_reviews')").fetchone()[0] is None:
        raise RuntimeError("the table run_reviews does not exist (dashboard/schema/run_reviews.sql)")
    ids, reviewed = _reviewed_tasks(conn, run_id)
    if not ids:
        conn.rollback()
        print(f"::warning::No usable review holds run {run_id}, so no picture was saved.")
        return 0
    columns = ("run_key", "task", "attempt", "outcome", "result", "started_at", "mode", "model", "model_profile",
               "harness_profile", "workflow")
    stored = [
        dict(zip(columns, row))
        for row in conn.execute(
            "SELECT t.run_key, t.task, t.attempt, t.outcome, t.result, r.started_at, r.mode, r.model, r.model_profile, "
            "r.harness_profile, substring(r.github_run_url from '/actions/runs/([0-9]+)') "
            "FROM bench_task_results t JOIN bench_runs r ON r.key = t.run_key "
            "WHERE r.mode IN ('osworld', 'osworldfull') "
            "AND substring(r.github_run_url from '/actions/runs/([0-9]+)') = ANY(%s) "
            "ORDER BY r.started_at, r.key, t.position",
            (ids,),
        ).fetchall()
    ]
    conn.rollback()  # end the read before the upload
    if len({(r["mode"], r["model"], r["model_profile"], r["harness_profile"]) for r in stored}) > 1:
        print(f"::warning::The runs reviewed with run {run_id} hold more than one setup, so no picture was saved.")
        return 0
    by_task: dict[str, list[dict]] = {}
    for row in stored:
        row["result"] = row["result"] if isinstance(row["result"], dict) else {}
        by_task.setdefault(row["task"], []).append(row)

    run_folders = _run_folders(folder)
    uploads: list[tuple[Path, str]] = []
    slots: list[tuple[dict, int, str]] = []  # (row, step, when) for each upload, in order
    skipped = 0
    started: list[datetime] = []
    for told in reviewed:
        task, step = told["task"], told.get("step")
        name = task if _LOGGED_TASK_RE.fullmatch(task) else "a task with an odd name"
        row, why = _shown_row(by_task.get(task, []))
        shots: list[tuple[str, Path]] = []
        if row is None:
            pass
        elif row["workflow"] != run_id:
            why = f"in run {row['workflow']}"
        elif not isinstance(step, int) or isinstance(step, bool) or step < 1:
            why = "no wrong step"
        else:
            key = row["result"].get("run_id")
            run_dir = run_folders.get(key) if isinstance(key, str) else None
            shots, why = wrong_step_screens(run_dir, step) if run_dir else ([], "no run folder")
        if row is None or not shots:
            skipped += 1
            print(f"{name}: skipped, {why}")
            continue
        safe = _blob_task(task, int(row["attempt"] or 1))
        for when, path in shots:
            stem = f"step_{step:03d}" + ("-after" if when == "after" else "")
            shot = shrink_screen(path, work_dir / f"{row['run_key']}-{safe}-{stem}", STEP_SCREEN_WIDTH, STEP_JPEG_QUALITY)
            uploads.append((shot, f"bench/{row['run_key']}/{safe}/{stem}{shot.suffix}"))
            slots.append((row, step, when))
        if (stamp := _as_utc(row["started_at"])) is not None:
            started.append(stamp)

    links: dict[tuple[str, str, int], list[dict]] = {}
    if uploads:
        urls = uploader(uploads)
        if len(urls) != len(uploads):
            raise RuntimeError(f"uploaded {len(urls)} of {len(uploads)} files")
        for (row, step, when), url in zip(slots, urls):
            key_of_row = (row["run_key"], row["task"], int(row["attempt"] or 1))
            links.setdefault(key_of_row, []).append({"step": step, "url": url, "when": when})
        with conn.transaction():
            for (run_key_, task, attempt), shown in links.items():
                conn.execute(
                    "UPDATE bench_task_results SET result = jsonb_set(result, '{step_screenshots}', %s) "
                    "WHERE run_key = %s AND task = %s AND attempt = %s",
                    (Jsonb(shown), run_key_, task, attempt),
                )
        conn.commit()
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=BLOB_RETENTION_DAYS)
    if started and min(started) < cutoff:
        print(f"::warning::Run {run_id} started more than {BLOB_RETENTION_DAYS} days ago, so the next cleanup "
              "removes these pictures again.")
    print(f"run {run_id}: {len(uploads)} pictures for {len(links)} tasks, {skipped} skipped")
    return len(uploads)


# ---------- cleaning up the blob store (KAN-386) ----------

# A step screen (``step_007.png`` or ``.jpg``) or a trace zip, with or without the random suffix older imports
# added (``step_007-AbC123.png``): what the retention rule removes from old runs. A final screen never matches.
_RETAINED_ONLY_WHILE_NEW = re.compile(r"/(step_\d+(-[A-Za-z0-9]+)?\.(png|jpg|webp)|trace(-[A-Za-z0-9]+)?\.zip)$")


class BlobStore:
    """The store's file list and its delete call; ``blob_store`` runs Vercel's own client, tests pass a fake."""

    def files(self) -> list[dict]:  # {url, pathname, size, uploadedAt}
        raise NotImplementedError

    def delete(self, urls: list[str]) -> int:
        raise NotImplementedError


def blob_store(token: str) -> BlobStore:
    """List and delete through ``dashboard/scripts/blob-cleanup.mjs``."""

    def node(mode: str, stdin: str = "") -> Any:
        done = subprocess.run(
            ["node", str(BLOB_CLEANUP_SCRIPT), mode],
            input=stdin, capture_output=True, text=True, check=False,
            env={**os.environ, "BLOB_READ_WRITE_TOKEN": token},
        )
        if done.returncode != 0:
            raise RuntimeError(f"blob {mode} failed: {done.stderr.strip()[-500:]}")
        return json.loads(done.stdout)

    class _Store(BlobStore):
        def files(self) -> list[dict]:
            return node("list")

        def delete(self, urls: list[str]) -> int:
            return int(node("delete", json.dumps(urls)))

    return _Store()


def _blob_path(url: object) -> str | None:
    """The store pathname (``bench/...``) a stored link points to, or None for anything else."""
    if not isinstance(url, str) or not url:
        return None
    path = urllib.parse.unquote(urllib.parse.urlparse(url).path).lstrip("/")
    return path or None


def task_blob_paths(result: dict) -> tuple[set[str], set[str]]:
    """The pathnames a stored task result links to: (all of them, the step screens and trace zip only)."""
    steps = [s.get("url") for s in result.get("step_screenshots") or [] if isinstance(s, dict)]
    old_only = {p for p in (_blob_path(u) for u in [result.get("trace_url"), *steps]) if p}
    final = _blob_path(result.get("screenshot_url"))
    return old_only | ({final} if final else set()), old_only


def _as_utc(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def cleanup_plan(blobs: list[dict], tasks: list[dict], now: datetime, spare_runs: Collection[str] = ()) -> dict:
    """What a cleanup deletes: files no task row links to, and old runs' step screens and trace zips.

    ``tasks`` are stored task rows (``run_key``, ``task``, ``attempt``, ``result``, ``started_at``). A file
    uploaded in the last ``BLOB_CLEANUP_GRACE_HOURS`` is never deleted. ``clear`` names the old task rows whose
    step-screen and trace links go, so the dashboard shows no broken link. With files in the store but not
    one link in the database the plan refuses: an empty or unreadable table would otherwise delete everything.
    Files of the runs in ``spare_runs`` (the ones an import just wrote) and those runs' links are left alone.
    """
    spared = tuple(f"bench/{key}/" for key in spare_runs)
    grace = now - timedelta(hours=BLOB_CLEANUP_GRACE_HOURS)
    # A file is fresh when it was uploaded inside the grace period, or its upload time cannot be read.
    fresh = {
        str(b.get("pathname")) for b in blobs
        if (uploaded := _as_utc(b.get("uploadedAt"))) is None or uploaded > grace
    }
    referenced: set[str] = set()
    expired_paths: set[str] = set()
    clear: list[tuple[str, str, int]] = []
    cutoff = now - timedelta(days=BLOB_RETENTION_DAYS)
    for row in tasks:
        result = row.get("result") or {}
        paths, old_only = task_blob_paths(result)
        referenced |= paths
        started = _as_utc(row.get("started_at"))
        if row["run_key"] in spare_runs:
            continue
        if started is not None and started < cutoff and (result.get("step_screenshots") or result.get("trace_url")):
            if old_only & fresh:  # re-imported in the grace period: its files stay, so its links stay too
                continue
            expired_paths |= {p for p in old_only if _RETAINED_ONLY_WHILE_NEW.search(p)}
            clear.append((row["run_key"], row["task"], int(row.get("attempt") or 1)))
    if blobs and not referenced:
        raise RuntimeError("the database links to no stored file at all, so nothing is deleted (is it the right database?)")
    orphans, expired = [], []
    for blob in blobs:
        pathname = str(blob.get("pathname") or "")
        uploaded = _as_utc(blob.get("uploadedAt"))
        if not pathname.startswith("bench/") or pathname.startswith(spared) or uploaded is None or uploaded > grace:
            continue
        if pathname not in referenced:
            orphans.append(blob)
        elif pathname in expired_paths:
            expired.append(blob)
    deletes = sorted(orphans + expired, key=lambda b: b["pathname"])
    # The sha covers the files to delete and the task rows whose links are cleared, so an approval covers both.
    listed = [b["pathname"] for b in deletes] + [f"clear\t{k}\t{t}\t{a}" for k, t, a in sorted(clear)]
    digest = hashlib.sha256("\n".join(listed).encode("utf-8")).hexdigest()[:16]
    return {"orphans": orphans, "expired": expired, "deletes": deletes, "clear": clear, "sha": digest,
            "kept": len(blobs) - len(deletes), "kept_bytes": sum(int(b.get("size") or 0) for b in blobs) - _bytes(deletes)}


def _bytes(blobs: list[dict]) -> int:
    return sum(int(b.get("size") or 0) for b in blobs)


def _mb(size: int) -> str:
    return f"{size / 1_000_000:.1f} MB"


def cleanup_summary(plan: dict, sample: int = 10) -> str:
    deletes = plan["deletes"]
    lines = [
        f"would delete {len(deletes)} files, {_mb(_bytes(deletes))} (list sha {plan['sha']})",
        f"  not linked from any task row: {len(plan['orphans'])} files, {_mb(_bytes(plan['orphans']))}",
        f"  step screens and trace zips of runs older than {BLOB_RETENTION_DAYS} days: "
        f"{len(plan['expired'])} files, {_mb(_bytes(plan['expired']))}",
        f"  task rows whose step-screen and trace links would be cleared: {len(plan['clear'])}",
        f"would keep {plan['kept']} files, {_mb(plan['kept_bytes'])}",
    ]
    if deletes:
        lines.append(f"first {min(sample, len(deletes))} of the list:")
        lines += [f"  {b['pathname']}" for b in deletes[:sample]]
    return "\n".join(lines)


def write_cleanup_list(plan: dict, path: Path) -> None:
    orphans = {id(b) for b in plan["orphans"]}
    with path.open("w", encoding="utf-8") as out:
        out.write(f"# list sha {plan['sha']}\nreason\tbytes\tuploaded_at\tpathname\n")
        for b in plan["deletes"]:
            reason = "not-linked" if id(b) in orphans else f"older-than-{BLOB_RETENTION_DAYS}-days"
            out.write(f"{reason}\t{b.get('size')}\t{b.get('uploadedAt')}\t{b['pathname']}\n")
        for run_key_, task, attempt in sorted(plan["clear"]):
            out.write(f"clear-links\t\t\t{run_key_} {task} attempt {attempt}\n")


def stored_tasks(conn) -> list[dict]:
    rows = conn.execute(
        "SELECT t.run_key, t.task, t.attempt, t.result, r.started_at "
        "FROM bench_task_results t JOIN bench_runs r ON r.key = t.run_key"
    ).fetchall()
    return [{"run_key": k, "task": t, "attempt": a, "result": res, "started_at": st} for k, t, a, res, st in rows]


def clean_up_blobs(
    conn, store: BlobStore, *, delete: bool = False, expect_sha: str | None = None,
    list_file: Path | None = None, now: datetime | None = None, auto: bool = False,
    spare_runs: Collection[str] = (),
) -> dict:
    """Plan a cleanup and print it; with ``delete`` and the plan's own sha, clear the old links and delete the files.

    The links are cleared first and committed, then the files deleted: a delete that fails half-way only leaves
    unlinked files, which the next cleanup finds. Right before a delete the store and the database are read again
    and planned again, and nothing is deleted unless that plan is the same list: an import that re-uploaded a
    fixed-name file (a new upload time puts it in the grace period) or linked a file in between changes the list
    (Codex on #532). It narrows the window, it does not close it: an import that overwrites a listed fixed-name file
    between the second listing and the delete still loses it. The workflow keeps its own imports and cleanups
    apart (one ``dashboard-data`` concurrency group, and the cleanup job waits for the import job of the same run).
    ``auto`` deletes the plan without an approved sha: only the import's own cleanup passes it, only while
    OPERON_BLOB_AUTO_CLEANUP is on, and never when more than ``AUTO_ORPHAN_SHARE`` of the store (and over ``AUTO_ORPHAN_FLOOR`` files) is unlinked.
    """
    plan = cleanup_plan(store.files(), stored_tasks(conn), now or datetime.now(timezone.utc), spare_runs)
    conn.rollback()  # end the read
    print(cleanup_summary(plan))
    if list_file:
        write_cleanup_list(plan, list_file)
    if not delete:
        print("dry run: nothing deleted")
        return plan
    if not auto and (not expect_sha or expect_sha != plan["sha"]):
        raise RuntimeError(
            f"the list has sha {plan['sha']}, not the approved {expect_sha or '(none)'}: nothing deleted; "
            "run a dry run again and approve that list"
        )
    if auto and len(plan["orphans"]) > max(AUTO_ORPHAN_FLOOR, AUTO_ORPHAN_SHARE * (plan["kept"] + len(plan["deletes"]))):
        raise RuntimeError(
            f"{len(plan['orphans'])} files are linked from no task row, more than an automatic delete may remove "
            "(is the database partly restored?): nothing deleted; run a dry run and approve that list"
        )
    again = cleanup_plan(store.files(), stored_tasks(conn), now or datetime.now(timezone.utc), spare_runs)
    conn.rollback()  # end the read
    if again["sha"] != plan["sha"]:
        raise RuntimeError(
            f"the store or the database changed since the plan (list sha {plan['sha']} is now {again['sha']}): "
            "nothing deleted; run a dry run again"
        )
    if plan["clear"]:
        with conn.transaction():
            for run_key_, task, attempt in plan["clear"]:
                conn.execute(
                    "UPDATE bench_task_results SET result = result - 'step_screenshots' - 'trace_url' "
                    "WHERE run_key = %s AND task = %s AND attempt = %s",
                    (run_key_, task, attempt),
                )
        conn.commit()
    deleted = store.delete([b["url"] for b in plan["deletes"]]) if plan["deletes"] else 0
    print(f"deleted {deleted} files and cleared the step-screen and trace links of {len(plan['clear'])} task rows")
    return plan


def clean_up_after_import(conn, store: BlobStore, mode: str, imported: Collection[str] = ()) -> None:
    """The cleanup at the end of an import: a dry run, or with ``delete`` (only while the repository variable
    OPERON_BLOB_AUTO_CLEANUP is on, after the first list was approved) a delete of the plan it just made.
    The runs this import wrote (``imported``) are spared: a re-import that renamed or dropped tasks would
    otherwise lose those tasks' files at once, with no list shown (Fable on #532); a later manual cleanup still
    lists them. A cleanup that fails never fails the import, which is already committed."""
    try:
        if mode == "delete":
            clean_up_blobs(conn, store, delete=True, auto=True, spare_runs=imported)
        else:
            clean_up_blobs(conn, store, spare_runs=imported)
    except Exception as exc:  # the import is saved; a cleanup that fails waits for the next one
        conn.rollback()
        print(f"::warning::Could not clean up the blob store: {message_text(exc)}", file=sys.stderr)


# ---------- alerts ----------


def previous_comparable(conn, run: dict, season: object = None) -> dict | None:
    """The latest unflagged run before ``run`` with the same mode, suite, backend, harness, model
    and season (Season 2 runs as "core" too, on harder tasks, so it is no baseline for Season 1)."""
    row = conn.execute(
        """SELECT key, summary, github_run_url FROM bench_runs
            WHERE mode = %s AND suite = %s AND backend IS NOT DISTINCT FROM %s
              AND harness_profile IS NOT DISTINCT FROM %s AND model IS NOT DISTINCT FROM %s
              AND (config->>'season') IS NOT DISTINCT FROM %s
              AND flagged IS NULL AND NOT (config ? 'from_notes') AND started_at < %s AND key <> %s
            ORDER BY started_at DESC LIMIT 1""",
        (run["mode"], run["suite"], run["backend"], run["harness_profile"], run["model"],
         None if season is None else str(season), run["started_at"], run["key"]),
    ).fetchone()
    return {"key": row[0], "summary": row[1], "github_run_url": row[2]} if row else None


def alert_text(report: dict, problems: list[str]) -> str:
    config = report["config"]
    label = " · ".join(str(v) for v in (report["mode"], report["suite"], config.get("backend"), config.get("harness_profile"), config.get("model")) if v)
    lines = [f":warning: *Operon benchmark* ({label}, {report['started_at']})", *(f"• {p}" for p in problems)]
    links = [f"<{DASHBOARD_URL}|Dashboard>"]
    if config.get("github_run_url"):
        links.append(f"<{config['github_run_url']}|Workflow run>")
    lines.append(" · ".join(links))
    return "\n".join(lines)


def post_slack(webhook_url: str, text: str) -> None:
    request = urllib.request.Request(
        webhook_url, data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=15) as response:  # the webhook URL is ours
        response.read()


def _spent_text(report: dict, spent: float) -> str:
    """A budget stop's spend as the alert says it, with the tasks whose cost is not recorded (KAN-513)."""
    rows = report.get("results") or []
    if rows:
        return total_cost_text(rows, spent, 2)
    # A grounding run keeps no rows: its summary counts one unpriced call per sample.
    return known_cost_text(spent, (report.get("summary") or {}).get("unpriced_calls") or 0, 2, "sample")


def check_alerts(conn, report: dict, notify: Callable[[str], None]) -> list[str]:
    """Notify Slack of a just-written report's critical problems: a cost-cap stop, or an OSWorld, OSWorld full, OSWorld 2.0,
    Windows Agent Arena, Mind2Web, WebArena, WebGames, VPI-Bench or grounding run that fell beyond the drop threshold against the last good run (KAN-258, set in
    ``add_change``; OSWorld 2.0 needs at least two tasks' worth).

    Other score and cost changes are not critical, so they are not sent.
    Nor is anything of a sanity run (KAN-543) or a Run room run (KAN-603)."""
    if report.get("mode") in ("sanity", "runroom"):
        return []
    problems = []
    drop = (report.get("summary") or {}).get("drop")
    if drop:
        problems.append(
            f"Down {drop['points']:g} points against the last good run (flag at {drop['threshold']:g}): "
            f"{change_line(report['summary'].get('change'))}."
        )
    stop = report.get("budget_stop")
    if stop:
        problems.append(
            f"Stopped at the ${stop['limit_usd']:g} cost cap after {stop['tasks_run']} of "
            f"{stop['tasks_planned']} tasks (spent {_spent_text(report, stop['spent_usd'])}{lost_words(stop)})."
        )
    if problems:
        notify(alert_text(report, problems))
    return problems


# ---------- run-over-run changes (KAN-60) ----------

# The cell a run belongs to: same mode, suite, backend, harness, model, registry profile and
# season. Only unflagged runs count, so a run cut short at its cost cap is never a baseline, and a run that
# itself dropped (``summary.drop``) is skipped, so the baseline is the last good run (KAN-258).
_CELL_SQL = """SELECT key, summary, github_run_url, started_at FROM bench_runs
    WHERE mode = %s AND suite = %s AND backend IS NOT DISTINCT FROM %s
      AND harness_profile IS NOT DISTINCT FROM %s AND model IS NOT DISTINCT FROM %s
      AND model_profile IS NOT DISTINCT FROM %s AND (config->>'season') IS NOT DISTINCT FROM %s
      AND (config->>'task_list') IS NOT DISTINCT FROM %s
      AND flagged IS NULL AND NOT (summary ? 'drop') AND NOT (config ? 'from_notes') AND started_at < %s AND key <> %s
    ORDER BY started_at DESC LIMIT 1"""


def previous_cell_run(conn, run: dict, season: object) -> dict | None:
    """The latest unflagged run of the same grid cell before ``run``."""
    row = conn.execute(
        _CELL_SQL,
        (run["mode"], run["suite"], run["backend"], run["harness_profile"], run["model"], run["model_profile"],
         None if season is None else str(season), (run.get("config") or {}).get("task_list"), run["started_at"],
         run["key"]),
    ).fetchone()
    if not row:
        return None
    summary = row[1] or {}
    started = row[3]
    return {
        "key": row[0], "github_run_url": row[2], "success": summary.get("success"), "tasks": summary.get("tasks"),
        "started_at": started.strftime("%Y%m%dT%H%M%SZ") if hasattr(started, "strftime") else started,
    }


def run_task_outcomes(conn, key: str) -> list[dict]:
    rows = conn.execute("SELECT task, outcome FROM bench_task_results WHERE run_key = %s", (key,)).fetchall()
    return [{"task": task, "outcome": outcome} for task, outcome in rows]


def previous_grounding_run(conn, run: dict, config: dict, summary: dict) -> dict | None:
    """The latest good grounding run before ``run`` with the same backend, model, sample count per set,
    zoom mode and sets (a run over other samples is no baseline). Flagged runs and runs that themselves dropped
    (``summary.drop``) are skipped, so this is the last good run (KAN-258). The match on samples is made in SQL,
    so many newer runs over other samples cannot hide the baseline."""
    sets = sorted(((summary.get("grounding") or {}).get("by_set") or {}))
    per_set, zoom_mode = config.get("per_set"), config.get("zoom_mode")
    rows = conn.execute(
        """SELECT key, summary, github_run_url, started_at, config FROM bench_runs
            WHERE mode = 'grounding' AND backend IS NOT DISTINCT FROM %s AND model IS NOT DISTINCT FROM %s
              AND model_profile IS NOT DISTINCT FROM %s AND flagged IS NULL AND NOT (summary ? 'drop')
              AND COALESCE(config->'per_set', 'null'::jsonb) = %s::jsonb
              AND COALESCE(config->'zoom_mode', 'null'::jsonb) = %s::jsonb
              AND COALESCE((SELECT array_agg(k ORDER BY k COLLATE "C") FROM jsonb_object_keys(
                    CASE WHEN jsonb_typeof(summary->'grounding'->'by_set') = 'object'
                         THEN summary->'grounding'->'by_set' ELSE '{}'::jsonb END) AS k), '{}'::text[]) = %s::text[]
              AND started_at < %s AND key <> %s
            ORDER BY started_at DESC LIMIT 20""",
        (run["backend"], run["model"], run["model_profile"],
         json.dumps(per_set), json.dumps(zoom_mode), sets, run["started_at"], run["key"]),
    ).fetchall()
    for key, old_summary, url, started, old_config in rows:
        old_summary = old_summary or {}
        old_sets = sorted((old_summary.get("grounding") or {}).get("by_set") or {})
        old_config = old_config or {}
        if "drop" in old_summary or old_sets != sets:
            continue
        if all(old_config.get(k) == config.get(k) for k in ("per_set", "zoom_mode")):
            stamp = started.strftime("%Y%m%dT%H%M%SZ") if hasattr(started, "strftime") else started
            return {"key": key, "summary": old_summary, "started_at": stamp, "github_run_url": url,
                    "success": old_summary.get("success"), "tasks": old_summary.get("tasks")}
    return None


def add_change(conn, report: dict, drop_threshold: float | None = None) -> None:
    """Put the score's 95% range and the change vs the cell's previous run in the report's summary.

    A flagged run gets the range only: it is no fair comparison. A grounding run is compared by accuracy with
    the last unflagged run over the same samples. An OSWorld, OSWorld full, OSWorld 2.0, Windows Agent Arena, Mind2Web, WebArena, WebGames, VPI-Bench or grounding run
    that fell by ``drop_threshold`` points or more (default ``DROP_POINTS``) also gets ``summary["drop"]``, which the Slack
    alert reads (KAN-258). For OSWorld 2.0 the threshold is at least two tasks' worth of points."""
    summary = report["summary"] = dict(report["summary"])
    mode = report.get("mode")
    if mode == "grounding":
        run, _ = to_rows(report)
        if run["flagged"] or not summary.get("grounding"):
            summary.pop("change", None)
            return
        previous = previous_grounding_run(conn, run, report["config"], summary)
        summary["change"] = grounding_change(
            summary, previous["summary"] if previous else None,
            {k: previous.get(k) for k in ("key", "started_at", "success", "tasks", "github_run_url")} if previous else None,
        )
    elif not report["results"]:
        return
    else:
        unscored = str((report.get("config") or {}).get("flagged") or "").startswith(("ungraded", "no score"))
        rng = None if unscored else score_range(report["results"])  # a run with no score has no range
        if rng:
            summary.setdefault("score_range", rng)
        run, _ = to_rows(report)
        if run["flagged"]:
            summary.pop("change", None)
            return
        previous = previous_cell_run(conn, run, report["config"].get("season"))
        summary["change"] = run_change(
            report["results"], run_task_outcomes(conn, previous["key"]) if previous else None, previous
        )
    summary.pop("drop", None)
    if str(mode) not in DROP_POINTS:  # only OSWorld, OSWorld full, OSWorld 2.0, WAA, Mind2Web, WebArena, WebGames, VPI-Bench and grounding reports are flagged, whatever --drop-points says
        return
    threshold = drop_threshold if drop_threshold is not None else DROP_POINTS[str(mode)]
    if mode == "osworld2" and threshold:  # the list may be short: one task's luck is never a drop
        threshold = max(threshold, round(200 / len(report["results"]), 1))
    if threshold is not None and (points := drop_points(summary["change"], threshold)) is not None:
        summary["drop"] = {"points": points, "threshold": threshold}


def fill_changes(conn) -> int:
    """Add the range and change to stored runs from before KAN-60; returns how many it filled."""
    from psycopg.types.json import Jsonb

    rows = conn.execute(
        """SELECT key, mode, suite, backend, harness_profile, model, model_profile, started_at, config, summary
             FROM bench_runs WHERE flagged IS NULL AND mode <> 'grounding' AND NOT (summary ? 'change')
              AND NOT (config ? 'from_notes')
            ORDER BY started_at"""
    ).fetchall()
    filled = 0
    for key, mode, suite, backend, harness, model, profile, started_at, config, summary in rows:
        results = run_task_outcomes(conn, key)
        if not results:
            continue
        run = {"key": key, "mode": mode, "suite": suite, "backend": backend, "harness_profile": harness,
               "model": model, "model_profile": profile, "started_at": started_at, "config": config}
        previous = previous_cell_run(conn, run, (config or {}).get("season"))
        extra = {"change": run_change(results, run_task_outcomes(conn, previous["key"]) if previous else None, previous)}
        if not (summary or {}).get("score_range") and (rng := score_range(results)):
            extra["score_range"] = rng
        conn.execute("UPDATE bench_runs SET summary = summary || %s WHERE key = %s", (Jsonb(extra), key))
        filled += 1
    conn.commit()
    return filled


def _priced_stored_tokens(summary: dict) -> bool:
    """Whether the report's own usage counted cache writes, so its cost already has them."""
    buckets = [summary, *(summary.get("by_model") or {}).values()]
    return any((bucket.get("cache_write_tokens") or 0) > 0 for bucket in buckets)


# KAN-543: Google answers this id with Gemini 3.6 Flash since REPRICE_FROM, but until KAN-510 Operon priced it at the
# old price below. From REPRICE_BEFORE the real input price equals the old one again, and no run that late is wrong.
REPRICE_MODEL = "gemini-3.5-flash"
OLD_PRICE = {"input": 1.50, "cache_read": 0.15, "output": 9.00}
REPRICE_FROM, REPRICE_BEFORE = "20261008T000000Z", "20270101T000000Z"
_CORRECTION_KEY = re.compile(r"(?:(?P<run>[0-9]+)|(?P<mode>[a-z0-9]+)(?=@))(?:@(?P<stamp>[0-9]{8}T[0-9]{6}Z))?")


def _cost_corrections() -> dict[str, tuple[re.Match, dict]]:
    """``COST_CORRECTIONS``, checked. A key is a GitHub run id, ``<run id>@<started_at>`` when the run has several
    reports, or ``<mode>@<started_at>`` for a run with no workflow run. An entry has ``added_usd`` or ``set_usd``."""
    checked = {}
    for key, entry in json.loads(COST_CORRECTIONS.read_text(encoding="utf-8")).items():
        found = _CORRECTION_KEY.fullmatch(key)
        amounts = [entry[name] for name in ("added_usd", "set_usd") if name in entry]
        if (not found or len(amounts) != 1 or not isinstance(amounts[0], (int, float)) or amounts[0] < 0
                or not entry.get("why") or not entry.get("checked")):
            raise ValueError(f"cost_corrections.json: {key!r} needs why, checked and one of added_usd or set_usd (0 or more)")
        checked[key] = (found, entry)
    return checked


def _stamp(started_at: datetime) -> str:
    return started_at.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _corrects(found: re.Match, row: dict) -> bool:
    if found["stamp"] and _stamp(row["started_at"]) != found["stamp"]:
        return False
    if found["run"]:
        return str(row["url"] or "").endswith(f"/actions/runs/{found['run']}")
    return not row["url"] and row["mode"] == found["mode"]


def _token_cost(bucket: dict, price: dict) -> float | None:
    """A model bucket's cost from its tokens. Input includes the cached ones, output the thinking."""
    tokens, output = bucket.get("input_tokens"), bucket.get("output_tokens")
    if tokens is None or output is None:
        return None
    cached = min(bucket.get("cache_read_tokens") or 0, tokens)
    return ((tokens - cached) * price["input"] + cached * price["cache_read"] + output * price["output"]) / 1_000_000


def _with_cost(summary: dict, cost: float, model_cost: float | None, corrected: dict) -> dict:
    """``summary`` with its total (and the repriced model's bucket, when it has one) set to the new cost."""
    by_model = summary.get("by_model")
    if model_cost is not None and by_model and REPRICE_MODEL in by_model:
        by_model = {**by_model, REPRICE_MODEL: {**by_model[REPRICE_MODEL], "cost_usd": round(model_cost, 6)}}
    tasks = summary.get("tasks")
    copies: dict = {}  # other figures of the summary that hold the run's cost
    if summary.get("cost_per_success_usd") is not None and summary.get("success"):
        copies["cost_per_success_usd"] = round(cost / summary["success"], 6)
    if summary.get("total_cost_usd") is not None:
        copies["total_cost_usd"] = round(summary["total_cost_usd"] + cost - summary["cost_usd"], 6)
    return {**summary, "cost_usd": round(cost, 6), "cost_per_task_usd": round(cost / tasks, 6) if tasks else None,
            **copies, **({"by_model": by_model} if by_model else {}),
            "cost_corrected": {"from_usd": summary["cost_usd"], **corrected}}


def _real_price(stamp: str) -> dict:
    """What Google charges for ``REPRICE_MODEL`` on the run's day, from the catalog's price file."""
    return run_prices([{"usage": {"by_model": {REPRICE_MODEL: {}}}}], stamp)[REPRICE_MODEL]


@dataclass
class _Correction:
    summary: dict
    reprice_tasks: bool  # False: money of the run as a whole, so the task rows stay
    factor: float | None = None  # new/old model cost, for tasks with no usable tokens; None: another model was paid too


def _entry_correction(entry: dict, summary: dict) -> _Correction | None:
    """What one file entry changes; None when it does not apply."""
    old = summary.get("cost_usd")
    if old is None:
        return None
    if "added_usd" in entry:  # money of the run as a whole: the task rows stay
        if _priced_stored_tokens(summary):
            return None
        return _Correction(_with_cost(summary, old + entry["added_usd"], None,
                                      {"added_usd": entry["added_usd"], "why": entry["why"]}), reprice_tasks=False)
    new = entry["set_usd"]
    bucket = (summary.get("by_model") or {}).get(REPRICE_MODEL) or {}
    model_cost = bucket["cost_usd"] + new - old if bucket.get("cost_usd") is not None else None
    # A nulled cost (an unpriced model, KAN-608) is another paid model too.
    others = any(b.get("cost_usd", 0) != 0 for name, b in (summary.get("by_model") or {}).items() if name != REPRICE_MODEL)
    estimate = {"estimate": True} if entry.get("estimate") else {}
    changed = _with_cost(summary, new, model_cost, {"set_usd": new, "why": entry["why"], **estimate})
    if estimate:
        changed["cost_note"] = "An estimate: no token counts were saved for this run."
    return _Correction(changed, reprice_tasks=True, factor=new / old if not others and old > 0 else None)


def _repriced(row: dict) -> _Correction | None:
    """A stored Gemini 3.5 Flash run priced at what Google charges, from its own tokens; None unless the old price
    explains its stored model cost (within 1%), so a run priced right is left alone."""
    summary, stamp = row["summary"], _stamp(row["started_at"])
    bucket = (summary.get("by_model") or {}).get(REPRICE_MODEL)
    if not bucket or not REPRICE_FROM <= stamp < REPRICE_BEFORE:
        return None
    stored, old = bucket.get("cost_usd"), _token_cost(bucket, OLD_PRICE)
    if not stored or old is None or summary.get("cost_usd") is None or abs(old - stored) > 0.01 * stored:
        return None
    new = _token_cost(bucket, _real_price(stamp))
    assert new is not None  # it has the tokens the old price was computed from
    others = any(b.get("cost_usd", 0) != 0 for name, b in summary["by_model"].items() if name != REPRICE_MODEL)
    changed = _with_cost(summary, summary["cost_usd"] - stored + new, new, {
        "why": "Priced at the old Gemini 3.5 Flash price; Google charges the Gemini 3.6 Flash price (KAN-543)."})
    return _Correction(changed, reprice_tasks=True, factor=None if others else new / stored)


def _correct_tasks(conn, key: str, stamp: str, factor: float | None) -> dict:
    """Correct a repriced run's task costs, in the column and in ``result`` (the page's "By task" reads that one).

    A task whose own tokens explain its stored cost at the old price (within 1%) is priced from them: input and output
    did not fall by the same share. Any other task is scaled by ``factor`` and marked ``cost_estimated``, or, with no
    factor (the run paid another model too), left as stored. Returns how many tasks went each way."""
    price = _real_price(stamp)
    counts = {"tasks_repriced": 0, "tasks_estimated": 0, "tasks_unchanged": 0}
    for task, attempt, cost, tokens, output, cached in conn.execute(
        "SELECT task, attempt, cost_usd, input_tokens, output_tokens, cache_read_tokens "
        "FROM bench_task_results WHERE run_key = %s", (key,)
    ).fetchall():
        if not cost:
            continue
        bucket = {"input_tokens": tokens, "output_tokens": output, "cache_read_tokens": cached}
        old, new = _token_cost(bucket, OLD_PRICE), _token_cost(bucket, price)
        if old is not None and new is not None and abs(old - cost) <= 0.01 * cost:
            patch = {"cost_usd": round(new, 6)}
            counts["tasks_repriced"] += 1
        elif factor is not None:
            patch = {"cost_usd": round(cost * factor, 6), "cost_estimated": True}
            counts["tasks_estimated"] += 1
        else:
            counts["tasks_unchanged"] += 1
            continue
        conn.execute(
            "UPDATE bench_task_results SET cost_usd = %s, result = result || %s::jsonb "
            "WHERE run_key = %s AND task = %s AND attempt = %s",
            (patch["cost_usd"], json.dumps(patch), key, task, attempt),
        )
    return counts


def _refresh_run_costs(conn, rows: list[dict]) -> None:
    """Set ``run_costs.model_cost_usd`` of each workflow run with a corrected report to the sum over its reports."""
    urls = {row["url"] for row in rows if row["url"] and "cost_corrected" in row["summary"]}
    if not urls or not conn.execute("SELECT to_regclass('run_costs')").fetchone()[0]:
        return
    for url in sorted(urls):
        reports = [row for row in rows if row["url"] == url]
        reports = [row for row in reports if not row["notes"]] or reports  # as imported_reports counts them
        costs = [row["summary"].get("cost_usd") for row in reports]
        found = re.search(r"/actions/runs/([0-9]+)$", url)
        if found and None not in costs:
            conn.execute("UPDATE run_costs SET model_cost_usd = %s WHERE run_id = %s",
                         (round(sum(costs), 4), int(found[1])))


def apply_cost_corrections(conn) -> int:
    """Correct the stored cost of past runs, once each: the ``COST_CORRECTIONS`` entries, then every Gemini 3.5 Flash
    run its own tokens can reprice. Returns how many runs it corrected. A re-import writes the report's cost again,
    and the next call corrects it."""
    entries = _cost_corrections()
    rows = [dict(zip(("key", "mode", "started_at", "url", "notes", "summary"), found)) for found in conn.execute(
        "SELECT key, mode, started_at, github_run_url, config ? 'from_notes', summary FROM bench_runs"
    ).fetchall()]
    changes: list[tuple[dict, _Correction | None]] = []
    listed = set()
    for key, (found, entry) in entries.items():
        matches = [row for row in rows if _corrects(found, row)]
        listed.update(row["key"] for row in matches)
        if len(matches) > 1:  # the amount is for one report
            print(f"::warning::{key} matches {len(matches)} reports; its cost correction is not applied", file=sys.stderr)
        elif matches and "cost_corrected" not in matches[0]["summary"]:
            changes.append((matches[0], _entry_correction(entry, matches[0]["summary"])))
    changes += [(row, _repriced(row)) for row in rows
                if row["key"] not in listed and "cost_corrected" not in row["summary"]]
    corrected = 0
    for row, change in changes:
        if change is None:
            continue
        row["summary"] = change.summary
        if change.reprice_tasks:
            row["summary"]["cost_corrected"].update(
                _correct_tasks(conn, row["key"], _stamp(row["started_at"]), change.factor))
        conn.execute("UPDATE bench_runs SET summary = %s::jsonb WHERE key = %s", (json.dumps(row["summary"]), row["key"]))
        corrected += 1
    _refresh_run_costs(conn, rows)
    conn.commit()
    return corrected


def import_reports(
    paths: list[Path],
    conn,
    overrides: dict[str, str | None],
    include_partial: bool = True,
    *,
    uploader: Uploader | None = None,
    notify: Callable[[str], None] | None = None,
    drop_threshold: float | None = None,
) -> list[str]:
    conn.execute(SCHEMA)
    conn.commit()
    keys = []
    with tempfile.TemporaryDirectory() as work_dir:
        for path in find_reports(paths, include_partial):
            data = json.loads(path.read_text(encoding="utf-8"))
            if path.name.startswith("partial-") and isinstance(data, dict):
                data.setdefault("partial", True)  # reports from before live_bench recorded it
            if path.parent.name.startswith("mind2web-") and not is_mind2web_report(data):
                # A Mind2Web artifact holds a file the run job wrote, not the grader: only a Mind2Web report is
                # imported from it, never one shaped like another benchmark's (KAN-263, the verifier and Fable on #521).
                print(f"::warning::Skipping {path.name}: only a Mind2Web report is imported from a Mind2Web artifact",
                      file=sys.stderr)
                continue
            if in_a_webgames_folder(path) and not is_webgames_report(data):
                # Likewise: only a WebGames report is imported from a WebGames artifact (KAN-483).
                print(f"::warning::Skipping {path.name}: only a WebGames report is imported from a WebGames artifact",
                      file=sys.stderr)
                continue
            if from_another_benchmarks_artifact(path, paths, report_kind(data)):
                # A score comes only from its own benchmark's artifact: a PR's code may have written another one, such as
                # a grounding run's (KAN-496, KAN-506). The two rules above stay for an artifact folder named by hand.
                print(f"::warning::Skipping {path.name}: this kind of report is not imported from another "
                      "benchmark's artifact", file=sys.stderr)
                continue
            if from_a_mind2web_run_artifact(path):
                # The run job writes this file, not the grader (and a workflow started by hand from another branch runs
                # that branch's copy), so a score in it is not the official grader's: import it for its spend only.
                data["graded"] = False
                data.pop("grader_cost_usd", None)  # nor its cost: only the grade job records one
            try:
                report = prepare(data, overrides, path.stem.removeprefix("osworld-").removeprefix("mind2web-")
                                 .removeprefix("webarena-").removeprefix("webgames-")
                                 .removeprefix("vpi-bench-").removeprefix("waa-"))
            except UnusableReport as exc:  # an OSWorld, WAA, Mind2Web, WebArena, WebGames or VPI-Bench report with no usable start time, or a demo or practice report: skip it (any other error fails the import)
                print(f"::warning::Skipping {path.name}: {message_text(exc)}", file=sys.stderr)
                continue
            screens = path.with_suffix("")
            if uploader and screens.is_dir():
                try:
                    count = attach_traces(report, screens, uploader, Path(work_dir))
                    print(f"uploaded {count} screenshot and trace files for {path.name}")
                except Exception as exc:  # the results matter more than their screenshots
                    print(f"::warning::Could not upload the screenshots for {path.name}: {message_text(exc)}", file=sys.stderr)
            try:
                add_change(conn, report, drop_threshold)
            except Exception as exc:  # the results matter more than the comparison
                print(f"::warning::Could not compare {path.name} with the previous run: {message_text(exc)}", file=sys.stderr)
            # End the read-only transaction the comparison opened, so write_report's own
            # transaction commits the report rather than nesting as a savepoint.
            conn.rollback()
            keys.append(write_report(conn, report))
            if notify:
                try:
                    check_alerts(conn, report, notify)
                except Exception as exc:  # an alert failing must not lose the import
                    print(f"::warning::Could not check or send the alert for {path.name}: {message_text(exc)}", file=sys.stderr)
    conn.commit()  # the imported reports stay whatever happens to the backfill below
    try:
        filled = fill_changes(conn)
        if filled:
            print(f"added score ranges and changes to {filled} earlier runs")
    except Exception as exc:
        conn.rollback()
        print(f"::warning::Could not fill changes for earlier runs: {message_text(exc)}", file=sys.stderr)
    try:
        corrected = apply_cost_corrections(conn)
        if corrected:
            print(f"corrected the cost of {corrected} earlier runs")
    except Exception as exc:
        conn.rollback()
        print(f"::warning::Could not correct the cost of earlier runs: {message_text(exc)}", file=sys.stderr)
    return keys


# ---------- the nightly free score (KAN-248) ----------

FREE_SCORES_SCHEMA = """
CREATE TABLE IF NOT EXISTS free_scores (
    run_id      bigint PRIMARY KEY,
    git_sha     text NOT NULL,
    run_url     text,
    event       text,
    created_at  timestamptz NOT NULL,
    verdict     text,
    line        text,
    merges      jsonb NOT NULL DEFAULT '[]',
    scorecard   jsonb NOT NULL,
    imported_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS free_scores_created_at ON free_scores (created_at);
-- The dashboard's read-only role needs SELECT on every new table; grant it here, but only where the role exists.
DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro') THEN
    GRANT SELECT ON free_scores TO dashboard_ro;
  END IF;
END $$;
"""


def find_scorecards(paths: list[Path]) -> list[Path]:
    """Every ``free-scorecard.json`` under ``paths`` (files or folders) that is a valid scorecard, oldest name first."""
    found: list[Path] = []
    for path in paths:
        candidates = [path] if path.is_file() else sorted(path.rglob("free-scorecard*.json"))
        for candidate in candidates:
            try:
                free_scorecard.load(candidate)
            except free_scorecard.ScorecardError as exc:
                print(f"::warning::Skipping {candidate.name}: {message_text(exc)}", file=sys.stderr)
                continue
            found.append(candidate)
    return found


def write_scorecard(conn, card: dict, compare: dict | None = None, run_url: str | None = None) -> int:
    """Insert or replace one night's scorecard (and its better-or-worse verdict); returns its run id.

    ``card`` must pass :func:`evals.scorecard.load`'s checks and carry a run id."""
    free_scorecard.validate(card)
    if card["run_id"] is None:
        raise free_scorecard.ScorecardError("scorecard: a scorecard saved to the dashboard needs a run_id")
    compare = compare or {}
    row = {
        "run_id": card["run_id"], "git_sha": card["git_sha"], "run_url": run_url or card["run_url"],
        "event": card["event"], "created_at": card["created_at"], "verdict": compare.get("verdict"),
        "line": compare.get("line"), "merges": json.dumps(compare.get("merges") or []), "scorecard": json.dumps(card),
    }
    columns = list(row)
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns if c != "run_id")
    with conn.transaction():
        conn.execute(
            f"INSERT INTO free_scores ({', '.join(columns)}, imported_at) "
            f"VALUES ({', '.join('%(' + c + ')s' + ('::jsonb' if c in ('merges', 'scorecard') else '') for c in columns)}, now()) "
            f"ON CONFLICT (run_id) DO UPDATE SET {updates}, imported_at = now()",
            row,
        )
    return card["run_id"]


def import_scorecards(paths: list[Path], conn, run_url: str | None = None) -> list[int]:
    """Write each scorecard found under ``paths`` to the database, with the ``free-score.json`` beside it."""
    conn.execute(FREE_SCORES_SCHEMA)
    conn.commit()
    ids = []
    for path in find_scorecards(paths):
        card = free_scorecard.load(path)
        verdict_file = path.with_name("free-score.json")
        compare = None
        if verdict_file.is_file():
            try:
                loaded = json.loads(verdict_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                loaded = None
            if isinstance(loaded, dict) and loaded.get("schema") == free_scorecard.VERDICT_SCHEMA:
                verdict, line = loaded.get("verdict"), loaded.get("line")
                merges = [n for n in (loaded.get("merges") or []) if isinstance(n, int) and not isinstance(n, bool)]
                if isinstance(verdict, str) and verdict in free_scorecard.VERDICTS and isinstance(line, str):
                    compare = {"verdict": verdict, "line": line[:500], "merges": merges[:100]}
        ids.append(write_scorecard(conn, card, compare, run_url))
    conn.commit()
    return ids


# ---------- what each paid workflow run cost (KAN-521) ----------

RUN_COSTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS run_costs (
    run_id          bigint PRIMARY KEY,
    workflow        text,
    title           text,
    event           text,
    conclusion      text,
    attempt         integer,
    git_sha         text,
    run_url         text,
    created_at      timestamptz,
    first_job_at    timestamptz,
    finished_at     timestamptz,
    vm              text,
    vm_seconds      integer,
    vm_usd_per_hour double precision,
    vm_cost_usd     double precision,
    runner_seconds  integer,
    jobs            jsonb,
    report_keys     jsonb,
    model_cost_usd  double precision,
    model_cost_gaps jsonb,
    detail          text,
    imported_at     timestamptz NOT NULL DEFAULT now()
);
DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro') THEN
    GRANT SELECT ON run_costs TO dashboard_ro;
  END IF;
END $$;
"""
RUN_COSTS_JSON = ("jobs", "report_keys", "model_cost_gaps")


def _report_gaps(mode: str, summary: dict) -> set[str]:
    """Why one imported report's ``cost_usd`` may be less than what the run spent on models."""
    checks = {
        "report_without_cost": summary.get("cost_usd") is None,
        "grader_cost_unknown": mode == "mind2web" and summary.get("judge_cost_usd") is None,
        "tasks_without_usage": summary.get("tasks_without_usage"),
        "calls_without_price": summary.get("unpriced_calls"),
        "calls_without_tokens": summary.get("calls_without_tokens"),
        "lost_calls": summary.get("lost_calls"),
        "steps_without_usage": summary.get("steps_without_usage") or summary.get("unreadable_usage_files"),
        "incomplete_report": summary.get("incomplete"),
        "from_notes": summary.get("from_notes"),
    }
    return {reason for reason, lacking in checks.items() if lacking}


def imported_reports(conn, record: dict) -> tuple[list[str] | None, float | None, list[str]]:
    """The keys of the reports imported from a run, their summed model cost and what that sum lacks (fixed reason
    words; empty when nothing is known to be missing). No keys and no cost when there is no report, and no cost when
    any report has none."""
    rows = []
    if record["run_url"]:
        rows = conn.execute(
            "SELECT key, mode, CASE WHEN config ? 'from_notes' THEN summary || '{\"from_notes\": true}'::jsonb "
            "ELSE summary END FROM bench_runs WHERE github_run_url = %s ORDER BY key", (record["run_url"],)
        ).fetchall()
    # A real report of the run replaces what was only noted about it.
    rows = [row for row in rows if not row[2].get("from_notes")] or rows
    gaps = set().union(*(_report_gaps(mode, summary) for _, mode, summary in rows))
    if record["grader_ran"] and not any(mode == "mind2web" for _, mode, _ in rows):
        gaps.add("grader_cost_unknown")
    if record["conclusion"] is None:
        gaps.add("run_not_finished")
    if not rows:
        # A run whose paid jobs never ran (skipped, or cancelled before them) is not one that lost its report.
        return None, None, sorted(gaps | {"no_report" if record["paid_cells"] else "no_paid_task_ran"})
    if record["paid_cells"] > len(rows):
        gaps.add("cells_without_report")
    try:
        total = round(sum(float(summary["cost_usd"]) for _, _, summary in rows), 4)
    except (KeyError, TypeError, ValueError):
        total = None
        gaps.add("report_without_cost")
    return [key for key, _, _ in rows], total, sorted(gaps)


def write_run_cost(conn, record: dict) -> None:
    """Insert one run's cost record, or replace it whole. Only a record of the same or a later attempt replaces it, and
    an unfinished run never replaces a finished one. A newer answer that is unknown (None) replaces an older number: a
    stale $0 or a too low total must not stay."""
    keys, cost, gaps = imported_reports(conn, record)
    row = {**record, "report_keys": keys, "model_cost_usd": cost, "model_cost_gaps": gaps}
    del row["paid_cells"], row["grader_ran"]
    for column in RUN_COSTS_JSON:
        row[column] = None if row[column] is None else json.dumps(row[column])
    columns = list(row)
    updates = [f"{c} = EXCLUDED.{c}" for c in columns if c != "run_id"]
    with conn.transaction():
        conn.execute(
            f"INSERT INTO run_costs ({', '.join(columns)}, imported_at) "
            f"VALUES ({', '.join('%(' + c + ')s' + ('::jsonb' if c in RUN_COSTS_JSON else '') for c in columns)}, now()) "
            f"ON CONFLICT (run_id) DO UPDATE SET {', '.join(updates)}, imported_at = now() "
            "WHERE COALESCE(EXCLUDED.attempt, 1) >= COALESCE(run_costs.attempt, 1) "
            "AND (EXCLUDED.conclusion IS NOT NULL OR run_costs.conclusion IS NULL)",
            row,
        )


def import_run_cost(run_file: Path, jobs_file: Path, conn) -> int | None:
    """Save the cost of one workflow run from the API's run object and its jobs (the objects of ``--jq '.jobs[]'``,
    one after another, or a list or ``{"jobs": [...]}``). Returns the run id, or None when nothing ran."""
    run = json.loads(run_file.read_text(encoding="utf-8"))
    text, at, jobs = jobs_file.read_text(encoding="utf-8").strip(), 0, []
    decoder = json.JSONDecoder()
    while at < len(text):
        value, at = decoder.raw_decode(text, at)
        at += len(text[at:]) - len(text[at:].lstrip())
        if isinstance(value, dict) and isinstance(value.get("jobs"), list):
            value = value["jobs"]
        jobs.extend(value if isinstance(value, list) else [value])
    record = run_cost_record(run, jobs)
    if record is None:
        return None
    conn.execute(SCHEMA)  # a run with no report at all may be the first thing the database sees
    conn.execute(RUN_COSTS_SCHEMA)
    conn.commit()
    write_run_cost(conn, record)
    conn.commit()
    return record["run_id"]


# ---------- past runs (KAN-543) ----------

NOTED_RUNS_FILE = Path(__file__).with_name("osworld_from_notes.json")
_RUN_URL_PREFIX = "https://github.com/vickey-kapoor/Operon/actions/runs/"
_RUN_URL = re.compile(re.escape(_RUN_URL_PREFIX) + r"([0-9]+)")


def noted_runs() -> list[dict]:
    return json.loads(NOTED_RUNS_FILE.read_text(encoding="utf-8"))["runs"]


def _noted_report(noted: dict) -> dict:
    """A noted run in the shape ``osworld_as_run`` gives, with only what was noted: no tasks, times or error counts."""
    profile = noted["model_profile"]
    config = {
        "backend": "computer_use", "model": noted["model"], "harness_profile": "thin",
        **({"model_profile": profile} if profile else {}),
        "git_sha": noted["git_sha"], "github_run_url": f"{_RUN_URL_PREFIX}{noted['run_id']}",
        "from_notes": True, "source": noted["source"],
    }
    summary = {"tasks": noted["tasks"], "passed": noted["passed"], "success": noted["passed"],
               "success_rate": round(noted["passed"] / noted["tasks"], 4), "cost_usd": noted["cost_usd"],
               **({"cost_may_be_low": True} if noted.get("cost_may_be_low") else {}),
               **({"cost_note": noted["cost_note"]} if noted.get("cost_note") else {})}
    return {"suite": "osworld", "mode": "osworld", "started_at": noted["started_at"], "judge_model": None,
            "notes_key": f"notes-{noted['run_id']}", "config": config, "summary": summary, "results": []}


def write_noted_runs(conn) -> list[str]:
    """Store the runs known only from notes, unless a real report of the workflow run is stored. Returns the keys."""
    conn.execute(SCHEMA)
    conn.commit()
    keys = []
    for noted in noted_runs():
        report = _noted_report(noted)
        real = conn.execute(
            "SELECT 1 FROM bench_runs WHERE github_run_url = %s AND NOT (config ? 'from_notes') LIMIT 1",
            (report["config"]["github_run_url"],),
        ).fetchone()
        if not real:
            keys.append(write_report(conn, report))
    conn.commit()
    return keys


def missing_run_ids(conn) -> list[int]:
    """The workflow runs whose cost record is to be (re)made: those a stored run of this repository names that have
    none, those of an Azure VM saved without a price (or, older still, as $0), and the noted runs."""
    conn.execute(SCHEMA)
    conn.execute(RUN_COSTS_SCHEMA)
    conn.commit()
    urls = conn.execute("SELECT DISTINCT github_run_url FROM bench_runs WHERE github_run_url IS NOT NULL").fetchall()
    named = {int(found[1]) for (url,) in urls if url and (found := _RUN_URL.fullmatch(url))}
    saved = {run_id for (run_id,) in conn.execute("SELECT run_id FROM run_costs").fetchall()}
    stale = conn.execute(
        "SELECT run_id FROM run_costs WHERE (vm_cost_usd IS NULL AND vm = 'Azure VM') "
        "OR (vm IS NULL AND vm_cost_usd = 0 AND jobs::text LIKE '%Azure VM%')"
    ).fetchall()
    return sorted(named - saved | {run_id for (run_id,) in stale} | {noted["run_id"] for noted in noted_runs()})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("import", help="write reports to the dashboard database")
    add.add_argument("paths", nargs="+", type=Path, help="report files or folders to search")
    add.add_argument("--database-url", default=os.getenv("DATABASE_URL"), help="Postgres URL (default: $DATABASE_URL)")
    add.add_argument("--backend", help="config.backend for reports that lack it")
    add.add_argument("--harness", help="config.harness_profile (full or thin)")
    add.add_argument("--model", help="config.model")
    add.add_argument("--run-url", help="config.github_run_url")
    add.add_argument("--git-sha", help="config.git_sha")
    add.add_argument("--flag", help="why this run is left out of trends")
    add.add_argument("--skip-partial", action="store_true", help="leave out partial-*.json (--only/--category runs; imported and flagged by default)")
    add.add_argument("--blob", action="store_true", help="upload screenshots and traces to Vercel Blob ($BLOB_READ_WRITE_TOKEN)")
    add.add_argument("--blob-cleanup", choices=("off", "dry-run", "delete"), default="off",
                     help="after the import, check the blob store for unlinked files and old step screens (KAN-386); "
                          "delete removes them without a list approval, so it is only for after the first approved cleanup")
    add.add_argument("--alert", action="store_true", help="post critical problems (cost-cap stops) to Slack ($SLACK_WEBHOOK_URL)")
    add.add_argument("--drop-points", type=float, default=None,
                     help="flag an OSWorld, OSWorld full, OSWorld 2.0, Windows Agent Arena, Mind2Web, WebArena, WebGames, VPI-Bench or grounding run that fell this many points or more against its last good run "
                          "(default: $OPERON_BENCH_DROP_POINTS, else 8 for OSWorld, OSWorld 2.0, Windows Agent Arena, Mind2Web, WebArena, WebGames and VPI-Bench and 5 for OSWorld full and grounding; OSWorld 2.0 needs at least two tasks' worth; 0 turns the flag off)")
    add.add_argument("--alerts-file", type=Path, help="append each alert sent to Slack to this file")
    clean = commands.add_parser("cleanup-blobs", help="find (and with --delete remove) blob files nothing needs (KAN-386)")
    clean.add_argument("--database-url", default=os.getenv("DATABASE_URL"), help="Postgres URL (default: $DATABASE_URL)")
    clean.add_argument("--list-file", type=Path, help="write the full list of files to delete here (tab-separated)")
    clean.add_argument("--delete", action="store_true", help="really delete; needs --expect-sha")
    clean.add_argument("--expect-sha", help="the list sha a dry run printed and a person approved")
    wrong = commands.add_parser("wrong-step-pictures",
                                help="save the pictures of each reviewed failed task's first wrong step (KAN-682)")
    wrong.add_argument("folder", type=Path, help="the downloaded files of one finished OSWorld run")
    wrong.add_argument("--run-id", required=True, help="that workflow run's id")
    wrong.add_argument("--database-url", default=os.getenv("DATABASE_URL"), help="Postgres URL (default: $DATABASE_URL)")
    free = commands.add_parser("import-scorecard", help="write the nightly free scorecard to the dashboard database (KAN-248)")
    free.add_argument("paths", nargs="+", type=Path, help="free-scorecard.json files or folders holding them (and free-score.json)")
    free.add_argument("--database-url", default=os.getenv("DATABASE_URL"), help="Postgres URL (default: $DATABASE_URL)")
    free.add_argument("--run-url", help="the workflow run's URL")
    spent = commands.add_parser("import-run-cost", help="save what one paid workflow run cost, report or not (KAN-521)")
    spent.add_argument("run_file", type=Path, help="the run object (GitHub API, actions/runs/<id>)")
    spent.add_argument("jobs_file", type=Path, help="its jobs, all attempts (actions/runs/<id>/jobs?filter=all)")
    spent.add_argument("--database-url", default=os.getenv("DATABASE_URL"), help="Postgres URL (default: $DATABASE_URL)")
    past = commands.add_parser("fill-history", help="store the runs known only from notes, or list runs with no cost record (KAN-543)")
    past.add_argument("--list-missing", action="store_true", help="only print the workflow run ids to import-run-cost, one a line")
    past.add_argument("--database-url", default=os.getenv("DATABASE_URL"), help="Postgres URL (default: $DATABASE_URL)")
    return parser


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    if not args.database_url:
        print("Set DATABASE_URL (or pass --database-url) to the dashboard's Postgres database.", file=sys.stderr)
        return 2
    if args.command == "import-scorecard":
        with connect(args.database_url) as conn:
            ids = import_scorecards(args.paths, conn, args.run_url or None)
        for run_id in ids:
            print(f"imported free score of run {run_id}")
        if not ids:
            print("No free scorecard found.", file=sys.stderr)
            return 1
        return 0
    if args.command == "import-run-cost":
        with connect(args.database_url) as conn:
            saved = import_run_cost(args.run_file, args.jobs_file, conn)
        print(f"saved the cost record of run {saved}" if saved else "no cost record: no job of the run ran")
        return 0
    if args.command == "fill-history":
        with connect(args.database_url) as conn:
            if args.list_missing:
                for run_id in missing_run_ids(conn):
                    print(run_id)
            else:
                for key in write_noted_runs(conn):
                    print(f"stored {key}")
        return 0
    if args.command == "wrong-step-pictures":
        token = os.getenv("BLOB_READ_WRITE_TOKEN")
        if not token:
            print("Set BLOB_READ_WRITE_TOKEN to the blob store's token.", file=sys.stderr)
            return 2
        if not re.fullmatch(r"[0-9]+", args.run_id):
            print("--run-id takes a workflow run id: digits only.", file=sys.stderr)
            return 2
        with connect(args.database_url) as conn, tempfile.TemporaryDirectory() as work:
            try:
                link_wrong_steps(conn, args.run_id, args.folder, blob_uploader(token), Path(work))
            except RuntimeError as exc:
                print(f"::error::{message_text(exc)}", file=sys.stderr)
                return 1
        return 0
    if args.command == "cleanup-blobs":
        token = os.getenv("BLOB_READ_WRITE_TOKEN")
        if not token:
            print("Set BLOB_READ_WRITE_TOKEN to the blob store's token.", file=sys.stderr)
            return 2
        if args.delete and not args.expect_sha:
            print("--delete needs --expect-sha: the sha of the list a person approved.", file=sys.stderr)
            return 2
        with connect(args.database_url) as conn:
            try:
                clean_up_blobs(conn, blob_store(token), delete=args.delete, expect_sha=args.expect_sha,
                               list_file=args.list_file)
            except RuntimeError as exc:
                print(f"::error::{message_text(exc)}", file=sys.stderr)
                return 1
        return 0
    overrides = {
        "backend": args.backend,
        "harness_profile": args.harness,
        "model": args.model,
        "github_run_url": args.run_url or None,
        "git_sha": args.git_sha or None,
        "flagged": args.flag,
    }
    uploader = notify = None
    if args.blob:
        token = os.getenv("BLOB_READ_WRITE_TOKEN")
        if token:
            uploader = blob_uploader(token)
        else:
            print("::warning::BLOB_READ_WRITE_TOKEN is not set; importing without screenshots.", file=sys.stderr)
    if args.alert:
        webhook = os.getenv("SLACK_WEBHOOK_URL")
        if webhook:
            def notify(text: str) -> None:
                post_slack(webhook, text)
                print("sent a Slack alert")
                if args.alerts_file:
                    with args.alerts_file.open("a", encoding="utf-8") as sent:
                        sent.write(text + "\n")
        else:
            print("::warning::SLACK_WEBHOOK_URL is not set; no alerts.", file=sys.stderr)
    drop_threshold = args.drop_points
    if drop_threshold is None and os.getenv("OPERON_BENCH_DROP_POINTS"):
        try:
            drop_threshold = float(os.environ["OPERON_BENCH_DROP_POINTS"])
        except ValueError:
            print("::warning::OPERON_BENCH_DROP_POINTS is not a number; using the defaults.", file=sys.stderr)
    with connect(args.database_url) as conn:
        keys = import_reports(
            args.paths, conn, overrides, not args.skip_partial, uploader=uploader, notify=notify,
            drop_threshold=drop_threshold,
        )
        if uploader and args.blob_cleanup != "off":
            clean_up_after_import(conn, blob_store(os.environ["BLOB_READ_WRITE_TOKEN"]), args.blob_cleanup, keys)
    for key in keys:
        print(f"imported {key}")
    if not keys:
        print("No benchmark reports found.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
