"""Canonical architecture docs and comments match the current tree."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_architecture_doc_matches_the_current_loop_capture_and_hybrid_tools() -> None:
    text = _read("docs/architecture.md")
    assert "Last refreshed: 2026-11-19" not in text
    assert "about 3,000 lines" not in text
    assert "there is no GPU capture path" not in text
    assert "OPERON_CAPTURE_BACKEND" in text
    assert "environments/" in text
    assert "once they exist and are switched on" not in text
    assert "OPERON_STRUCTURE" in text
    assert "Gemini computer-use backends" in text


def test_architecture_docs_test_does_not_pin_the_loop_line_count() -> None:
    """Every edit to loop.py moved its line count and failed the docs test, so the exact count is not pinned (the needles are split so this test does not match itself)."""
    source = Path(__file__).read_text(encoding="utf-8")
    assert "loop" + "_lines" not in source
    assert "formatted" + "} lines" not in source


def test_rfc_0004_status_says_structure_tools_are_built() -> None:
    text = _read("docs/rfcs/0004-hybrid-structure-tools.md")
    assert "no code yet" not in text
    assert "OPERON_STRUCTURE" in text
    assert "Implemented behind" in text


def test_readme_does_not_describe_structure_tools_as_future_work() -> None:
    text = _read("README.md")
    assert "will also be able to pick screen-structure tools" not in text
    assert "OPERON_STRUCTURE" in text


def test_runtime_comments_do_not_describe_the_old_browser_only_retrying_loop() -> None:
    assert "browser-only agent" not in _read("src/operon/api/server.py")
    assert "in-step retries" not in _read("src/operon/agent/loop.py")
    assert "once, no retry" in _read("src/operon/agent/loop.py")


_UNUSED_DOC_IMAGES = (
    "docs/assets/claude-vs-gemini-benchmark.png",
    "docs/assets/osworld/operon-osworld-result.png",
    "docs/assets/live-view/1-agent-working.png",
    "docs/assets/live-view/2-you-in-control.png",
    "docs/assets/live-view/3-result.png",
    "docs/assets/desktop-v01/1-home.png",
    "docs/assets/desktop-v01/2-live-run.png",
    "docs/assets/desktop-v01/3-run-recording.png",
)


def test_architecture_doc_does_not_say_the_loop_still_handles_legacy_verification_states() -> None:
    text = _read("docs/architecture.md")
    assert "The loop still handles them" not in text
    assert "are handled by the loop but no verifier" not in text
    assert "no longer handles them" in text
    assert "PENDING" in text
    assert "STABLE_WAIT" in text
    assert "PROGRESSING_STABLE" in text


def test_architecture_doc_does_not_claim_thin_harness_runs_take_reset_side_effects() -> None:
    text = _read("docs/architecture.md")
    assert "applies CONTEXT_RESET and SESSION_RESET side effects" not in text
    assert "The recovery manager only chooses the strategy" not in text
    assert "ThinRecovery never chooses them" in text
    assert "ThinRecovery returns" in text
    assert "STOP" in text and "ADVANCE" in text
    assert "retry ladder" in text
    assert "KAN-183" in text
    assert "RecoveryManager" in text
    assert "CONTEXT_RESET" in text
    assert "SESSION_RESET" in text
    assert "tests inject" in text


def test_secrets_doc_does_not_mention_the_full_harness() -> None:
    text = _read("docs/secrets.md")
    assert "thin and full harness" not in text
    assert "in the thin harness" in text


def test_force_fresh_perception_description_names_the_hand_back_setter() -> None:
    text = _read("src/operon/models/state.py")
    assert "no-progress recovery rule" not in text
    assert "visual perturbation" not in text
    assert "hand-back after a takeover" in text
    assert "force_fresh_perception" in text


def test_loop_settle_comment_does_not_name_retired_verification_states() -> None:
    text = _read("tests/agent/test_loop.py")
    assert "STABLE_WAIT / PENDING" not in text
    assert "settle, change-note and expect-check tests" in text


def test_unused_doc_images_are_gone() -> None:
    for rel in _UNUSED_DOC_IMAGES:
        assert not (ROOT / rel).exists(), rel


def test_eval_expansion_plan_does_not_use_the_old_tests_eval_paths() -> None:
    text = _read("docs/eval-expansion-plan.md")
    assert "tests/eval/" not in text
    assert "evals/scenarios.py" in text
    assert "evals/live_tasks.py" in text
    assert "evals/desktop_tasks.py" in text


def test_eval_categories_docstring_does_not_claim_both_harnesses() -> None:
    text = _read("evals/categories.py")
    assert "both harnesses (thin and full)" not in text
    assert "3 x 2 grid" not in text
    assert "3-cell grid" in text
    assert "KAN-183" in text


def test_eval_categories_docstring_does_not_present_bench_browser_thin_as_current() -> None:
    text = _read("evals/categories.py")
    assert "/bench browser thin" not in text
    assert "--suite core" in text


def test_season_comment_does_not_claim_one_grid_cell_per_harness() -> None:
    # The comment wraps after "one grid cell", so join lines before matching.
    collapsed = " ".join(_read("evals/leaderboard/season.py").replace("#", " ").split())
    assert "one grid cell per harness" not in collapsed
    assert "one grid cell per category" in collapsed
    categories = _read("evals/categories.py")
    assert "3-cell grid" in categories
    assert "one cell per category" in categories


def test_azure_desktop_runner_does_not_claim_a_hosted_hybrid_workflow_sets_edge_policies() -> None:
    text = _read("docs/azure-desktop-runner.md")
    assert "GitHub's hosted runner gets" not in text
    assert "from the workflow before each Hybrid run" not in text
    assert "scripts/edge-policies.ps1" in text
    assert "Do it on this Azure VM before" in text


def test_thin_policy_comment_does_not_claim_an_in_step_retry() -> None:
    text = _read("tests/agent/policy/test_thin.py")
    assert "in-step retry only runs on FAILURE" not in text
    assert "the thin harness runs the action once, with no retry" in text


def test_patience_retries_comment_says_the_field_is_kept_for_old_reports() -> None:
    text = _read("src/operon/models/verification.py")
    line = next(row for row in text.splitlines() if "patience_retries" in row)
    assert "PENDING re-verify attempts" not in line
    assert "old reports load" in line
    assert "patience_retries" in text


def test_fresh_look_stop_test_name_does_not_mention_a_no_progress_update() -> None:
    source = _read("tests/agent/test_loop_fresh_look.py")
    lessons = _read("src/operon/agent/CLAUDE.md")
    old = "test_a_stop_during_the_look_writes_no_trace_hint_or_no_progress_update"
    new = "test_a_stop_during_the_look_writes_no_trace_or_hint"
    assert old not in source
    assert old not in lessons
    assert new in source
    assert new in lessons


def test_anthropic_client_tests_do_not_mention_the_full_harness_critic() -> None:
    text = _read("tests/clients/test_anthropic_client.py")
    assert "full harness's critic" not in text
    assert "the planner uses it" in text


def test_local_apps_doc_does_not_present_bench_apps_as_a_current_pr_command() -> None:
    text = _read("docs/reports/local-apps.md")
    intro = text.split("## How grading works", 1)[0]
    assert "/bench apps` on a PR" not in intro
    assert "live_bench --suite apps" in intro
    # Historical run quotes later in the file still name past /bench apps run ids.
    assert "Run 40260176479 (`/bench apps`)" in text
    assert "Run 40451042257 (`/bench apps`)" in text


def test_local_apps_doc_says_live_bench_is_local() -> None:
    text = _read("docs/reports/local-apps.md")
    assert "hosted Ubuntu runner" not in text
    assert "a Windows laptop" in text
    assert "the Azure VM" in text
    assert "another machine you run it on" in text


def test_loop_pause_test_docstring_does_not_mention_retry_gating() -> None:
    text = _read("tests/agent/test_loop_pause_and_retry_gates.py")
    first = text.splitlines()[0]
    assert "retry gating" not in text
    assert "pause" in first.lower()
    assert "correction" in first.lower()
    assert "run selection" in first.lower()


def test_desktop_tasks_docstring_does_not_claim_a_hosted_live_desktop_workflow() -> None:
    collapsed = " ".join(_read("evals/desktop_tasks.py").split())
    assert "they also run on a GitHub-hosted" not in collapsed
    assert "windows-latest" not in collapsed
    assert "the runner's Documents folder" not in collapsed
    assert "apps that ship with Windows" in collapsed
    assert "OperonBench" in collapsed
    assert "OperonFiles" in collapsed
    assert "OperonDesk" in collapsed


def test_azure_desktop_runner_does_not_compare_calculator_to_a_hosted_runner() -> None:
    text = _read("docs/azure-desktop-runner.md")
    assert "as it does on the hosted runner" not in text
    assert "hosted runner" not in text
    assert "Server has no Calculator" in text
    assert "calculator_multiply" in text


def test_executor_reset_docstrings_do_not_mention_the_recovery_ladder() -> None:
    browser = _read("src/operon/executor/browser.py")
    desktop = _read("src/operon/executor/desktop.py")
    native = _read("src/operon/executor/browser_native.py")
    linux = _read("src/operon/executor/linux_desktop.py")
    assert "recovery ladder" not in browser
    assert "recovery ladder" not in desktop
    assert "recovery ladder" not in native
    assert "recovery ladder" not in linux
    assert "The default is a no-op" in browser
    assert "CONTEXT_RESET" in desktop
    assert "ThinRecovery never chooses it" in desktop
    assert "tests inject it" in desktop
    assert "never clicks" in desktop
    assert "blank" in desktop
