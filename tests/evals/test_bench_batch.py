"""The benchmark batch reader (evals/bench_batch.py, KAN-105, KAN-184: public benchmarks only)."""

from __future__ import annotations

import fnmatch
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from evals import bench_batch, bench_runner
from evals.bench_batch import (
    BatchError,
    matrices,
    parse_batch,
    parse_line,
    resolve_refs,
)

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
ROOT_EVALS = Path(__file__).resolve().parents[2] / "evals"


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def test_a_grounding_cell_reads_like_a_bench_comment() -> None:
    cell = parse_line("grounding zoom=always per_set=50 pr=242 cap=1.5", 1)
    assert (cell.kind, cell.zoom, cell.per_set, cell.pr, cell.cap) == ("grounding", "always", 50, "242", 1.5)
    assert cell.label == "Gemini · Grounding · zoom always · 50 per set · PR #242"


def test_grounding_defaults() -> None:
    cell = parse_line("grounding gemini thin", 1)
    assert (cell.zoom, cell.per_set, cell.ref, cell.cap) == ("off", 100, "", 3.0)
    assert cell.label == "Gemini · Grounding"
    assert parse_line("grounding zoom", 1).zoom == "dense"
    assert parse_line("grounding ref=main", 1).label == "Gemini · Grounding · main"


def test_a_grounding_cell_can_name_one_set() -> None:
    cell = parse_line("grounding set=OSWorld-G per_set=564", 1)
    assert (cell.set_name, cell.per_set) == ("osworld-g", 564)
    assert cell.label == "Gemini · Grounding · OSWorld-G · 564 per set"
    assert parse_line("grounding per_set=564 set=osworld-g", 1).per_set == 564  # whatever the word order
    assert parse_line("grounding zoom set=pro pr=7", 1).label == "Gemini · Grounding · pro · zoom dense · PR #7"
    assert parse_line("grounding", 1).set_name == ""
    (row,) = matrices([cell])["grounding"]["include"]
    assert row["set"] == "osworld-g" and matrices(parse_batch("grounding"))["grounding"]["include"][0]["set"] == ""
    parse_batch("grounding\ngrounding set=pro\ngrounding set=osworld-g", 0)  # different cells
    with pytest.raises(BatchError, match="twice"):
        parse_batch("grounding set=pro\ngrounding set=pro cap=1", 0)


def test_the_batch_names_the_same_sets_as_the_grounding_eval() -> None:
    from evals import grounding

    assert bench_batch.GROUNDING_SETS == grounding.ALL_SETS


def test_a_leading_bench_word_is_refused_like_any_unknown_word() -> None:
    with pytest.raises(BatchError, match="unknown word '/bench'"):
        parse_line("/bench grounding gemini thin", 1)


def test_an_osworld_cell_and_its_defaults() -> None:
    cell = parse_line("osworld", 1)
    assert (cell.limit, cell.only, cell.steps, cell.cap) == (25, "", 50, 3.0)
    assert cell.label == "Gemini 3.5 Flash-Lite · OSWorld · 25 tasks"
    assert parse_line("osworld limit=5 steps=30 cap=1", 1).label == "Gemini 3.5 Flash-Lite · OSWorld · 5 tasks · 30 steps"
    assert parse_line("osworld limit=0", 1).limit == 25  # 0 is all 25
    only = parse_line("osworld only=3E5a-9 limit=5", 1)
    assert only.only == "3e5a-9" and only.label == "Gemini 3.5 Flash-Lite · OSWorld · task 3e5a-9"


@pytest.mark.parametrize("word", ["browser", "desktop", "core", "smoke", "all", "safety", "apps", "hard", "long",
                                  "dynamic", "tools", "settle", "note", "planner", "expect", "x3", "season=2"])
def test_own_suite_words_are_refused(word) -> None:
    for line in (f"{word} thin", f"grounding {word}", f"osworld {word}", f"mind2web {word}", f"webarena {word}", f"webgames {word}", f"vpibench {word}"):
        with pytest.raises(BatchError, match=r"own suites no longer run on paid runs \(KAN-184\); use osworld, mind2web, webarena, webgames, vpibench or grounding cells"):
            parse_line(line, 1)


@pytest.mark.parametrize("word", ["full", "same-critic"])
def test_the_removed_full_harness_words_are_errors(word) -> None:
    with pytest.raises(BatchError, match=r"Full harness was removed \(KAN-183\)"):
        parse_line(f"grounding {word}", 1)


def test_blank_and_comment_lines_are_skipped_and_semicolons_split_cells() -> None:
    cells = parse_batch("# today's queue\n\ngrounding; osworld limit=5  # KAN-104\n")
    assert [c.label for c in cells] == ["Gemini · Grounding", "Gemini 3.5 Flash-Lite · OSWorld · 5 tasks"]


def test_ref_keeps_its_case() -> None:
    assert parse_line("grounding ref=claude/Feature-X", 1).ref == "claude/Feature-X"


@pytest.mark.parametrize(
    "line, message",
    [
        ("thin cap=2", "start with the kind"),
        ("grounding osworld", "one kind"),
        ("grounding per_set=0", "per_set="),
        ("grounding per_set=501", "per_set="),
        ("grounding per_set=x", "per_set="),
        ("grounding limit=5", "unknown word"),
        ("osworld zoom", "unknown word"),
        ("osworld per_set=5", "unknown word"),
        ("osworld limit=26", "limit="),
        ("osworld limit=-1", "limit="),
        ("osworld only=xyz", "only="),
        ("osworld only=", "only="),
        ("osworld steps=0", "steps="),
        ("osworld steps=201", "steps="),
        ("osworld pr=5", "default branch on its own VM"),
        ("osworld ref=main", "default branch on its own VM"),
        ("grounding pr=12a", "pr="),
        ("grounding ref=-rf", "ref="),
        ("grounding ref=a..b", "ref="),
        ("grounding cap=0", "cap="),
        ("grounding cap=lots", "cap="),
        ("grounding pr=1 ref=main", "not both"),
        ("grounding turbo", "unknown word"),
        ("grounding set=v2-mobile", "set= must be one of v2-desktop, v2-web, pro, osworld-g"),
        ("grounding set=", "set= must be one of"),
        ("grounding set=pro set=v2-web", "one set="),
        ("grounding set=pro per_set=501", "from 1 to 500"),
        ("grounding set=osworld-g per_set=565", "from 1 to 564"),
        ("osworld set=pro", "set= is for grounding cells"),
        ("mind2web set=pro", "set= is for grounding cells"),
        ("webarena set=osworld-g", "set= is for grounding cells"),
        ("webgames set=pro", "set= is for grounding cells"),
    ],
)
def test_bad_lines_are_refused_with_their_line(line: str, message: str) -> None:
    with pytest.raises(BatchError, match=message) as err:
        parse_batch(f"grounding\n{line}")
    assert "line 2" in str(err.value) or "twice" in str(err.value)


def test_a_batch_needs_cells_and_no_repeats() -> None:
    with pytest.raises(BatchError, match="no cells"):
        parse_batch("# nothing queued\n")
    with pytest.raises(BatchError, match="twice"):
        parse_batch("grounding pr=5\ngrounding pr=5")
    with pytest.raises(BatchError, match="twice"):
        parse_batch("osworld limit=5\nosworld limit=5 cap=1")  # the cap is not part of the cell's identity
    # Cells that differ in any field are not repeats.
    parse_batch("grounding pr=5\ngrounding pr=6\ngrounding zoom pr=5\ngrounding per_set=10 pr=5", 0)
    parse_batch("osworld limit=5\nosworld limit=6\nosworld only=3e\nosworld steps=30", 0)


def test_only_overrides_limit_so_it_is_not_a_different_cell() -> None:
    with pytest.raises(BatchError, match="twice"):
        parse_batch("osworld only=3e5a\nosworld only=3e5a limit=5")


def test_ref_keys_are_case_insensitive_but_values_keep_their_case() -> None:
    assert parse_line("grounding REF=Main", 1).ref == "Main"
    assert parse_line("grounding Ref=Claude/X cap=1", 1).ref == "Claude/X"


def test_azure_is_refused_as_an_own_suite() -> None:
    with pytest.raises(BatchError, match=r"KAN-184"):
        parse_line("grounding azure", 1)


def test_osworld_checks_out_the_default_branch() -> None:
    steps = _workflow("osworld-bench.yml")["jobs"]["bench"]["steps"]
    checkout = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout"))
    assert checkout["with"]["ref"] == "${{ github.event.repository.default_branch }}"


def test_a_batch_has_a_most_cells() -> None:
    text = "\n".join(f"grounding per_set={n}" for n in range(1, bench_batch.MAX_CELLS + 2))
    with pytest.raises(BatchError, match="the most is"):
        parse_batch(text, 0)


def test_the_caps_must_fit_in_the_batch_cap() -> None:
    cells = "grounding\nosworld limit=5\ngrounding zoom"  # 3 x $3 default
    assert bench_batch.total_cap(parse_batch(cells, 10)) == 9
    with pytest.raises(BatchError, match=r"\$9.00, above the batch cap of \$8.00"):
        parse_batch(cells, 8)
    assert len(parse_batch(cells + "\nosworld cap=50", 0)) == 4  # 0: no batch cap


def test_pr_cells_are_pinned_to_their_head_once_per_pr() -> None:
    cells = parse_batch("grounding pr=242\ngrounding zoom pr=242\ngrounding pr=7\ngrounding ref=main\nosworld", 0)
    calls = []
    resolve_refs(cells, lambda pr: calls.append(pr) or f"sha{pr}")
    assert calls == ["242", "7"]
    assert [c.ref for c in cells] == ["sha242", "sha242", "sha7", "main", ""]


def test_matrices_split_grounding_from_osworld_and_give_unique_artifact_names() -> None:
    out = matrices(parse_batch("osworld limit=5 only=3e5a steps=30 cap=1.5\ngrounding zoom=always per_set=20 ref=abc\nosworld limit=0"))
    assert out["has_grounding"] and out["has_osworld"] and out["total_cap"] == "7.5"
    assert out["grounding"]["include"] == [
        {"label": "Gemini · Grounding · zoom always · 20 per set · abc", "ref": "abc", "zoom": "always", "per_set": "20", "set": "", "cap": "3", "suffix": "-cell2"}
    ]
    assert out["osworld"]["include"] == [
        {"label": "Gemini 3.5 Flash-Lite · OSWorld · task 3e5a · 30 steps", "limit": "5", "only": "3e5a", "steps": "30", "model": "", "gemini_model": "", "done_check": "off", "hybrid": "off", "running_plan": "off", "planner": "", "done_proof": "off", "cap": "1.5", "suffix": "-cell1"},
        {"label": "Gemini 3.5 Flash-Lite · OSWorld · 25 tasks", "limit": "25", "only": "", "steps": "50", "model": "", "gemini_model": "", "done_check": "off", "hybrid": "off", "running_plan": "off", "planner": "", "done_proof": "off", "cap": "3", "suffix": "-cell3"},
    ]
    only_osworld = matrices(parse_batch("osworld"))
    assert only_osworld["has_grounding"] is False and only_osworld["grounding"] == {"include": []}


def test_main_writes_the_workflow_outputs(tmp_path, monkeypatch) -> None:
    out, summary = tmp_path / "out", tmp_path / "summary.md"
    monkeypatch.setattr("sys.stdin", io.StringIO("grounding zoom\nosworld limit=5"))
    code = bench_batch.main(["--github-output", str(out), "--summary", str(summary), "--max-total-usd", "6"])
    assert code == 0
    values = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
    assert json.loads(values["grounding"])["include"][0]["zoom"] == "dense"
    assert json.loads(values["osworld"])["include"][0]["limit"] == "5"
    assert values["has_grounding"] == "true" and values["has_osworld"] == "true" and values["total_cap"] == "6"
    assert set(values) == {"grounding", "osworld", "mind2web", "webarena", "webgames", "vpibench", "has_grounding", "has_osworld",
                           "has_mind2web", "has_webarena", "has_webgames", "has_vpibench", "total_cap"}
    assert values["has_mind2web"] == "false" and values["has_webarena"] == "false" and values["has_webgames"] == "false" and values["has_vpibench"] == "false"
    assert "Gemini 3.5 Flash-Lite · OSWorld · 5 tasks" in summary.read_text(encoding="utf-8")


def test_main_refuses_a_bad_batch(monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("grounding\nosworld"))
    assert bench_batch.main(["--max-total-usd", "4", "--github-output", "", "--summary", ""]) == 1
    assert "::error::" in capsys.readouterr().out
    monkeypatch.setattr("sys.stdin", io.StringIO("browser thin"))
    assert bench_batch.main(["--github-output", "", "--summary", ""]) == 1
    assert "KAN-184" in capsys.readouterr().out


def test_the_batch_workflow_passes_every_cell_field_to_the_called_workflows() -> None:
    batch = _workflow("benchmark.yml")
    jobs = batch["jobs"]
    assert jobs["batch-osworld"]["strategy"]["max-parallel"] == 1
    assert jobs["batch-osworld"]["permissions"] == {"contents": "write", "actions": "write", "id-token": "write"}
    for job, called in (("batch-grounding", "grounding.yml"), ("batch-osworld", "osworld-bench.yml"), ("batch-mind2web", "mind2web.yml"),
                        ("batch-webarena", "webarena.yml"), ("batch-webgames", "webgames.yml"),
                        ("batch-vpibench", "vpi-bench.yml")):
        inputs = _workflow(called)[True]["workflow_call"]["inputs"]
        assert set(jobs[job]["with"]) <= set(inputs), f"{job} passes an input {called} does not take"
        # The model keys are passed by name (KAN-282; a reusable workflow gets an empty one otherwise) and the
        # callee declares each of them; their values come from the paid-runs environment of the called job.
        assert jobs[job]["secrets"] != "inherit"
        assert {"GEMINI_API_KEY"} <= set(jobs[job]["secrets"]) <= set(_workflow(called)[True]["workflow_call"]["secrets"])
        # Each cell's artifact gets its own name; a manual run (empty suffix) keeps today's name.
        assert jobs[job]["with"]["artifact_suffix"] == "${{ matrix.suffix }}"
        assert inputs["artifact_suffix"]["default"] == ""
    # Every matrix field the workflow reads is one the parser writes.
    fields = {"grounding": ("label", "ref", "zoom", "per_set", "set", "cap", "suffix"), "osworld": ("label", "limit", "only", "steps", "model", "gemini_model", "done_check", "hybrid", "running_plan", "planner", "done_proof", "cap", "suffix"),
              "mind2web": ("label", "limit", "only", "steps", "model", "gemini_model", "cap", "suffix"),
              "webarena": ("label", "limit", "only", "steps", "model", "gemini_model", "cap", "suffix"),
              "webgames": ("label", "limit", "only", "steps", "model", "gemini_model", "cap", "suffix"),
              "vpibench": ("label", "limit", "only", "steps", "model", "gemini_model", "cap", "suffix")}
    for job, kind in (("batch-grounding", "grounding"), ("batch-osworld", "osworld"), ("batch-mind2web", "mind2web"),
                      ("batch-webarena", "webarena"), ("batch-webgames", "webgames"),
                      ("batch-vpibench", "vpibench")):
        text = json.dumps(jobs[job])
        for used in {part.split("}}")[0].split("||")[0].strip() for part in text.split("matrix.")[1:]}:  # a `|| default` is allowed
            assert used in fields[kind], f"{job} reads matrix.{used}"
        assert set(matrices(parse_batch(kind))[kind]["include"][0]) == set(fields[kind])
    # The dashboard import listens for the Benchmark workflow by its name.
    dashboard = _workflow("dashboard-data.yml")
    assert batch["name"] in dashboard[True]["workflow_run"]["workflows"]


def test_the_dashboard_import_listens_for_osworld_and_downloads_its_report() -> None:
    dashboard = _workflow("dashboard-data.yml")
    listed = dashboard[True]["workflow_run"]["workflows"]
    assert _workflow("osworld-bench.yml")["name"] in listed
    assert "Run OSWorld test tasks (own VM)" in listed
    assert _workflow("osworld-v2-bench.yml")["name"] in listed and _workflow("waa-bench.yml")["name"] in listed
    assert _workflow("osworld-full-bench.yml")["name"] in listed
    assert "Run browser test tasks (engine)" not in listed and "Run desktop test tasks (engine)" not in listed
    downloads = [ln for step in dashboard["jobs"]["import"]["steps"] if "run" in step for ln in step["run"].splitlines() if "gh run download" in ln and "--pattern" in ln]
    assert len(downloads) == 2
    assert all("--pattern 'osworld-report*'" in ln for ln in downloads)
    assert _workflow("mind2web.yml")["name"] == "Run Online-Mind2Web web tasks (engine)"
    assert "Run Online-Mind2Web web tasks (engine)" in listed
    assert all("--pattern 'mind2web-report*'" in ln for ln in downloads)
    assert _workflow("webarena.yml")["name"] == "Run WebArena-Verified web tasks (engine)"
    assert "Run WebArena-Verified web tasks (engine)" in listed
    assert all("--pattern 'webarena-report*'" in ln for ln in downloads)
    assert _workflow("webgames.yml")["name"] == "Run WebGames browser puzzles (engine)"
    assert "Run WebGames browser puzzles (engine)" in listed
    assert all("--pattern 'webgames-report*'" in ln and "webgames-run" not in ln for ln in downloads)
    assert _workflow("vpi-bench.yml")["name"] == "Run VPI-Bench trick pages (engine)"
    assert "Run VPI-Bench trick pages (engine)" in listed
    assert all("--pattern 'vpi-bench-report*'" in ln for ln in downloads)


def test_paid_runs_start_by_hand_only() -> None:
    wf = _workflow("benchmark.yml")
    assert set(wf[True]) == {"workflow_dispatch"}  # no PR comment, push or schedule
    assert wf["run-name"] == "Paid run · started by hand"
    assert wf["concurrency"] == {"group": "benchmark-queue", "cancel-in-progress": False}


@pytest.mark.parametrize("name, artifact", [("grounding.yml", "grounding-computer_use"), ("osworld-bench.yml", "osworld-report"),
                                            ("mind2web.yml", "mind2web-run"), ("mind2web.yml", "mind2web-report"),
                                            ("mind2web.yml", "run-videos-mind2web"), ("webarena.yml", "webarena-report"),
                                            ("webarena.yml", "run-videos-webarena"), ("webgames.yml", "webgames-site"),
                                             ("webgames.yml", "webgames-report"), ("webgames.yml", "webgames-run"),
                                            ("vpi-bench.yml", "vpi-bench-report")])
def test_called_workflows_suffix_their_artifact_names(name, artifact) -> None:
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    assert f"name: {artifact}${{{{ inputs.artifact_suffix }}}}\n" in text
    # The dashboard import downloads grounding artifacts by pattern, so a suffix still matches.
    if artifact.startswith("grounding"):
        assert "--pattern 'grounding-*'" in (WORKFLOWS / "dashboard-data.yml").read_text(encoding="utf-8")


def test_run_videos_are_kept_for_batch_osworld_cells_only() -> None:
    jobs = _workflow("benchmark.yml")["jobs"]
    assert jobs["publish-videos"]["needs"] == ["batch-osworld", "batch-webarena"]
    assert jobs["batch-osworld"]["with"]["publish_videos"] == "false"
    # A caller must grant what the called workflow's jobs ask for.
    assert jobs["batch-osworld"]["permissions"] == {"contents": "write", "actions": "write", "id-token": "write"}
    osworld = _workflow("osworld-bench.yml")
    assert osworld["jobs"]["bench"]["permissions"] == {"contents": "read"}
    assert "publish_videos != 'false'" in osworld["jobs"]["publish-videos"]["if"]
    text = (WORKFLOWS / "osworld-bench.yml").read_text(encoding="utf-8")
    assert "name: run-videos-osworld${{ inputs.artifact_suffix }}\n" in text  # still matches 'run-videos-osworld*'
    (script,) = [s["run"] for s in jobs["publish-videos"]["steps"]]
    patterns = re.findall(r"--pattern '([^']+)'", script)
    assert patterns == ["run-videos-osworld*", "run-videos-webarena*"]
    # KAN-408: Mind2Web records live sites, so none of its artifacts may be picked up, with or without a cell suffix.
    for artifact in ("run-videos-mind2web", "run-videos-mind2web-cell3", "mind2web-run", "mind2web-report-cell1"):
        assert not any(fnmatch.fnmatchcase(artifact, p) for p in patterns), artifact
    assert "batch-mind2web" not in json.dumps(jobs["publish-videos"])


def test_the_osworld_workflow_can_be_called_and_keeps_its_vm_lock() -> None:
    wf = _workflow("osworld-bench.yml")
    assert set(wf[True]) == {"workflow_dispatch", "workflow_call"}
    assert set(wf[True]["workflow_call"]["inputs"]) == {"limit", "only", "max_cost_usd", "max_steps", "model", "gemini_model", "done_check", "hybrid", "running_plan", "planner", "done_proof", "exact_task", "artifact_suffix", "publish_videos", "dry_run"}
    assert wf["concurrency"]["group"] == "gcp-osworld-vm"


def test_benchmark_workflow_jobs_only_wait_on_jobs_that_exist() -> None:
    wf = _workflow("benchmark.yml")
    jobs = wf["jobs"]
    for name, job in jobs.items():
        needs = job.get("needs", [])
        for need in [needs] if isinstance(needs, str) else needs:
            assert need in jobs, f"{name} waits on {need}, which is not a job"
    # Paid runs are public benchmarks only: no own-suite job is left.
    assert set(jobs) == {"plan", "batch-grounding", "batch-osworld", "batch-mind2web", "batch-webarena", "batch-webgames",
                         "batch-vpibench", "publish-videos"}
    assert wf[True]["workflow_dispatch"]["inputs"]["cells"]["required"] is True


def test_the_paid_run_workflow_points_to_no_own_suite() -> None:
    text = (WORKFLOWS / "benchmark.yml").read_text(encoding="utf-8")
    assert "KAN-184" in text
    assert "live-bench.yml" not in text and "live-desktop-bench.yml" not in text and "start-vm" not in text


def test_the_old_benchmark_entry_points_are_gone() -> None:
    for old in ("bench-batch.yml", "bench-command.yml", "nightly.yml"):
        assert not (WORKFLOWS / old).exists(), f"{old} was merged into benchmark.yml"


def test_batch_jobs_run_only_after_a_checked_run_list() -> None:
    jobs = _workflow("benchmark.yml")["jobs"]
    for name in ("batch-grounding", "batch-osworld"):
        condition = jobs[name]["if"]
        assert "!cancelled()" in condition, name
        assert "needs.plan.result == 'success'" in condition, name
    assert "needs" not in jobs["plan"] and "if" not in jobs["plan"]
    assert jobs["plan"]["permissions"] == {"contents": "read", "pull-requests": "read"}  # the pr=<n> lookup


# --- OSWorld cells on Claude and GPT (KAN-184 follow-up) -------------------------------------


def test_an_osworld_cell_takes_a_model_profile() -> None:
    claude = parse_line("osworld model=claude-sonnet-5-5 limit=25", 1)
    assert claude.model == "claude-sonnet-5-5" and claude.label == "Claude Sonnet 5.5 · OSWorld · 25 tasks"
    assert parse_line("osworld model=openai-computer-use limit=5 steps=30", 1).label == "GPT computer use · OSWorld · 5 tasks · 30 steps"
    assert parse_line("osworld", 1).model == "" and parse_line("osworld", 1).label.startswith("Gemini")


def test_model_cells_refuse_other_profiles_and_grounding() -> None:
    with pytest.raises(BatchError, match="model= must be one of"):
        parse_line("osworld model=claude-sonnet-5", 1)
    with pytest.raises(BatchError, match="model= must be one of"):
        parse_line("osworld model=", 1)
    with pytest.raises(BatchError, match="grounding calls Gemini's API directly"):
        parse_line("grounding model=claude-sonnet-5-5", 1)


def test_the_model_is_part_of_a_cells_identity_and_the_matrix() -> None:
    cells = parse_batch("osworld limit=5\nosworld limit=5 model=claude-sonnet-5-5\nosworld limit=5 model=openai-computer-use", 0)
    assert len(cells) == 3
    with pytest.raises(BatchError, match="twice"):
        parse_batch("osworld model=claude-sonnet-5-5\nosworld model=claude-sonnet-5-5 cap=1", 0)
    include = matrices(cells)["osworld"]["include"]
    assert [c["model"] for c in include] == ["", "claude-sonnet-5-5", "openai-computer-use"]
    assert len({c["suffix"] for c in include}) == 3  # artifact names never clash


def test_osworld_bench_workflow_takes_a_model_and_gates_the_keys() -> None:
    wf = _workflow("osworld-bench.yml")
    dispatch = wf[True]["workflow_dispatch"]["inputs"]["model"]
    # The expected lists come from the catalog (models.yaml, KAN-377), whose values tests/models/test_catalog.py pins to
    # main's literals. A model added there needs this workflow edited by Vickey.
    fix = "models.yaml lists a model this workflow does not: edit .github/workflows/osworld-bench.yml (Vickey must)"
    profiles = list(bench_runner.MODEL_LABELS)
    assert dispatch["type"] == "choice" and dispatch["options"] == ["", *profiles], fix
    assert wf[True]["workflow_call"]["inputs"]["model"] == {"type": "string", "default": ""}
    assert set(wf[True]["workflow_call"]["secrets"]) == {
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "RUNNER_ADMIN_TOKEN",
    }
    bench = wf["jobs"]["bench"]
    env = {**bench["env"], **next(s for s in bench["steps"] if s.get("name") == "Run the tasks")["env"]}
    assert env["ANTHROPIC_API_KEY"] == (  # KAN-516: or a planner model
        "${{ (startsWith(inputs.model, 'claude') || inputs.planner != '') && secrets.ANTHROPIC_API_KEY || '' }}")
    # KAN-361: the new OpenAI profiles start with gpt-, and still get the key; no other model does.
    assert env["OPENAI_API_KEY"] == "${{ (startsWith(inputs.model, 'openai') || startsWith(inputs.model, 'gpt-')) && secrets.OPENAI_API_KEY || '' }}"
    steps = {s.get("name"): s.get("run", "") for s in bench["steps"]}
    assert 'args+=(--model "$MODEL")' in steps["Run the tasks"]
    check = next(s["run"] for s in wf["jobs"]["check"]["steps"] if s.get("name") == "Check the inputs")
    assert " | ".join(profiles) in check, fix
    assert wf["jobs"]["start-vm"]["with"]["model"] == "${{ inputs.model }}"
    assert env["OSWORLD_GEMINI_MODEL"] == "${{ inputs.gemini_model }}"
    assert 'args+=(--gemini-model "$OSWORLD_GEMINI_MODEL")' in steps["Run the tasks"] and '-z "$MODEL"' in steps["Run the tasks"]
    # The shell variable must not be named like Operon's own GEMINI_MODEL setting: it would leak into every `operon run`.
    envs = [bench["env"]]
    for job in [*wf["jobs"].values(), *_workflow("osworld-vm-start.yml")["jobs"].values()]:
        envs.append(job.get("env", {}))
        envs.extend(step.get("env", {}) for step in job.get("steps", []))
    assert all("GEMINI_MODEL" not in e for e in envs)
    gem = wf[True]["workflow_dispatch"]["inputs"]["gemini_model"]
    assert gem["type"] == "choice" and gem["default"] == bench_runner.DEFAULT_GEMINI_MODEL, fix
    assert gem["options"] == list(bench_runner.GEMINI_MODELS), fix
    text = (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "osworld-bench.yml").read_text(encoding="utf-8")
    # The old names still pass where a model is typed or passed in: a pinned workflow_call here, and the text inputs
    # of Mind2Web and WebArena (KAN-510). This workflow's manual menu is a choice list without them.
    allowed = "(" + " | ".join(['""', *bench_runner.GEMINI_MODELS, *bench_runner.GEMINI_ALIASES]) + ")"
    assert text.count(f'case "$OSWORLD_GEMINI_MODEL" in {allowed}') == 1, fix  # the free check job
    assert wf[True]["workflow_call"]["inputs"]["gemini_model"] == {"type": "string", "default": bench_runner.DEFAULT_GEMINI_MODEL}
    jobs = _workflow("benchmark.yml")["jobs"]
    assert jobs["batch-osworld"]["with"]["model"] == "${{ matrix.model }}"
    # An empty matrix value must not override the called workflow's default.
    assert jobs["batch-osworld"]["with"]["gemini_model"] == f"${{{{ matrix.gemini_model || '{bench_runner.DEFAULT_GEMINI_MODEL}' }}}}"
    assert set(jobs["batch-osworld"]["secrets"]) == {
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "RUNNER_ADMIN_TOKEN",
    }
    assert set(jobs["batch-grounding"]["secrets"]) == {"GEMINI_API_KEY"}  # grounding never gets the other keys


@pytest.mark.parametrize("name", ["osworld-v2-bench.yml", "waa-bench.yml", "osworld-full-bench.yml"])
def test_the_split_benchmark_workflows_take_the_catalogs_models(name: str) -> None:
    """KAN-511: each new workflow has its own choice lists and allow-lists, held to the catalog like osworld-bench.yml's."""
    wf = _workflow(name)
    dispatch = wf[True]["workflow_dispatch"]["inputs"]
    fix = f"models.yaml lists a model this workflow does not: edit .github/workflows/{name} (Vickey must)"
    profiles = list(bench_runner.MODEL_LABELS)
    assert dispatch["model"]["type"] == "choice" and dispatch["model"]["options"] == ["gemini", *profiles], fix
    gem = dispatch["gemini_model"]
    assert gem["type"] == "choice" and gem["default"] == bench_runner.DEFAULT_GEMINI_MODEL, fix
    assert gem["options"] == list(bench_runner.GEMINI_MODELS), fix
    check = next(s["run"] for s in wf["jobs"]["check"]["steps"] if s.get("name") == "Check the inputs")
    assert " | ".join(profiles) in check, fix
    allowed = "(" + " | ".join(['""', *bench_runner.GEMINI_MODELS, *bench_runner.GEMINI_ALIASES]) + ")"  # KAN-510
    assert f'case "$OSWORLD_GEMINI_MODEL" in {allowed}' in check, fix
    jobs = {"osworld-v2-bench.yml": ["osworld_v2"], "waa-bench.yml": ["waa"],
            "osworld-full-bench.yml": ["bench", "split"]}[name]
    for job in (wf["jobs"][job_id] for job_id in jobs):
        run = next(s for s in job["steps"] if s.get("name") == "Run the tasks")
        env = {**job.get("env", {}), **run.get("env", {})}
        model = "inputs.model != 'gemini' && inputs.model || ''"  # these workflows say "gemini" for Gemini
        assert env["MODEL"] == f"${{{{ {model} }}}}"
        assert env["ANTHROPIC_API_KEY"] == f"${{{{ startsWith({model}, 'claude') && secrets.ANTHROPIC_API_KEY || '' }}}}"
        assert env["OPENAI_API_KEY"] == (
            f"${{{{ (startsWith({model}, 'openai') || startsWith({model}, 'gpt-')) && secrets.OPENAI_API_KEY || '' }}}}")
        assert env["OSWORLD_GEMINI_MODEL"] == "${{ inputs.gemini_model }}"
        assert 'args+=(--model "$MODEL")' in run["run"] and 'args+=(--gemini-model "$OSWORLD_GEMINI_MODEL")' in run["run"]
    envs = [j.get("env", {}) for j in wf["jobs"].values()]
    envs += [s.get("env", {}) for j in wf["jobs"].values() for s in j.get("steps", [])]
    assert all("GEMINI_MODEL" not in e for e in envs)


def test_mind2web_workflow_models_match_the_registry_and_the_gemini_list() -> None:
    """The allow-lists of mind2web.yml are the registry profiles and the Gemini models the runner accepts (as osworld's)."""
    import re

    from evals.bench_runner import GEMINI_ALIASES
    from evals.mind2web import GEMINI_MODELS, MODEL_LABELS
    text = (WORKFLOWS / "mind2web.yml").read_text(encoding="utf-8")
    profiles = re.findall(r'case "\$MIND2WEB_MODEL" in \(([^)]*)\)', text)
    gemini = re.findall(r'case "\$MIND2WEB_GEMINI_MODEL" in \(([^)]*)\)', text)
    assert profiles and gemini
    for allowed in profiles:
        assert [x.strip() for x in allowed.split("|") if x.strip() not in ("", '""')] == list(MODEL_LABELS)
    for allowed in gemini:
        assert [x.strip() for x in allowed.split("|") if x.strip() not in ("", '""')] == [*GEMINI_MODELS, *GEMINI_ALIASES]


def test_webgames_workflow_models_match_the_registry_and_the_gemini_list() -> None:
    import re

    from evals.bench_runner import GEMINI_ALIASES, GEMINI_MODELS, MODEL_LABELS
    text = (WORKFLOWS / "webgames.yml").read_text(encoding="utf-8")
    profiles = re.findall(r'case "\$MODEL" in \(([^)]*)\)', text)
    gemini = re.findall(r'case "\$GEMINI_MODEL_ID" in \(([^)]*)\)', text)
    assert profiles and gemini
    for allowed in profiles:
        assert [x.strip() for x in allowed.split("|") if x.strip() not in ("", '""')] == list(MODEL_LABELS)
    for allowed in gemini:
        assert [x.strip() for x in allowed.split("|") if x.strip() not in ("", '""')] == [*GEMINI_MODELS, *GEMINI_ALIASES]


def test_the_webgames_numbers_match_the_runner_and_the_workflow() -> None:
    # Needs evals/webgames.py.
    import re

    from evals import webgames

    assert bench_batch.WEBGAMES_TASKS == webgames.SUITE_SIZE
    assert bench_batch.WEBGAMES_STEPS == webgames.DEFAULT_STEPS
    assert bench_batch.WEBGAMES_CAP_USD == webgames.DEFAULT_CAP_USD
    on = _workflow("webgames.yml")[True]
    for inputs in (on["workflow_dispatch"]["inputs"], on["workflow_call"]["inputs"]):
        assert inputs["steps"]["default"] == str(webgames.DEFAULT_STEPS)
        assert float(inputs["max_cost_usd"]["default"]) == webgames.DEFAULT_CAP_USD
    script = _workflow("webgames.yml")["jobs"]["check-inputs"]["steps"][0]["run"]
    pattern = re.search(r'"\$LIMIT" \| grep -Eq \'([^\']+)\'', script).group(1)
    assert re.match(pattern, str(webgames.SUITE_SIZE)) and not re.match(pattern, str(webgames.SUITE_SIZE + 1))
    only = re.search(r'"\$ONLY" \| grep -Eq \'([^\']+)\'', script).group(1)
    ids = [t["task_id"] for t in json.loads(webgames.TASKS_FILE.read_text(encoding="utf-8"))["tasks"]]
    assert ids and all(re.match(only, i[:40]) and bench_batch._WEBGAMES_PREFIX.match(i[:40]) for i in ids)


def test_the_donecheck_word_turns_the_done_check_on_for_an_osworld_cell() -> None:
    cell = parse_line("osworld limit=5 donecheck", 1)
    assert cell.done_check is True and cell.label == "Gemini 3.5 Flash-Lite · OSWorld · 5 tasks · done check"
    assert parse_line("osworld limit=5", 1).done_check is False
    assert matrices([cell])["osworld"]["include"][0]["done_check"] == "on"
    assert matrices([parse_line("osworld", 1)])["osworld"]["include"][0]["done_check"] == "off"


def test_donecheck_is_not_for_grounding_and_is_not_an_own_suite_word() -> None:
    with pytest.raises(BatchError, match="donecheck is for osworld cells"):
        parse_line("grounding donecheck", 1)
    from evals.bench_batch import OWN_SUITE_WORDS

    assert "donecheck" not in OWN_SUITE_WORDS


@pytest.mark.parametrize(
    "word",
    [
        pytest.param("donecheck", id="test_a_done_check_cell_is_not_a_repeat_of_the_same_cell_without_it"),
        pytest.param("hybrid", id="test_a_hybrid_cell_is_not_a_repeat_of_the_same_cell_without_it"),
        pytest.param("running_plan", id="a_running_plan_cell_is_not_a_repeat"),
        pytest.param("planner=claude-opus-5-5", id="a_planner_cell_is_not_a_repeat"),
        pytest.param("doneproof", id="a_done_proof_cell_is_not_a_repeat"),
    ],
)
def test_a_switched_cell_is_not_a_repeat_of_the_same_cell_without_it(word) -> None:
    assert len(parse_batch(f"osworld limit=5\nosworld limit=5 {word}", 0)) == 2
    with pytest.raises(BatchError, match="twice"):
        parse_batch(f"osworld limit=5 {word}\nosworld limit=5 {word} cap=1", 0)


def test_the_osworld_workflow_takes_and_checks_the_done_check_input() -> None:
    workflow = _workflow("osworld-bench.yml")
    assert workflow[True]["workflow_call"]["inputs"]["done_check"]["default"] == "off"
    assert workflow[True]["workflow_dispatch"]["inputs"]["done_check"]["default"] == "off"
    text = (WORKFLOWS / "osworld-bench.yml").read_text(encoding="utf-8")
    assert "DONE_CHECK: ${{ inputs.done_check }}" in text and '--done-check "$DONE_CHECK"' in text


def test_hybrid_alone_or_on_a_grounding_line_is_still_refused() -> None:
    """KAN-276: "hybrid" is an osworld cell's switch; with no kind it still names Operon's own suite (KAN-184)."""
    for line in ("hybrid thin", "hybrid"):
        with pytest.raises(BatchError, match=r"own suites no longer run on paid runs \(KAN-184\)"):
            parse_line(line, 1)
    with pytest.raises(BatchError, match="hybrid is for osworld cells"):
        parse_line("grounding hybrid", 1)


def test_the_hybrid_word_turns_hybrid_on_for_an_osworld_cell() -> None:
    cell = parse_line("osworld limit=5 steps=30 hybrid donecheck", 1)
    assert cell.hybrid is True and cell.label == "Gemini 3.5 Flash-Lite · OSWorld · 5 tasks · 30 steps · hybrid · done check"
    assert parse_line("osworld limit=5", 1).hybrid is False
    assert matrices([cell])["osworld"]["include"][0]["hybrid"] == "on"
    assert matrices([parse_line("osworld", 1)])["osworld"]["include"][0]["hybrid"] == "off"


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "openai-computer-use"])
def test_hybrid_with_a_registry_model_is_refused(model) -> None:
    """KAN-276: the model adapter sends no tool or structure declarations, so hybrid would run vision-only."""
    for line in (f"osworld hybrid model={model}", f"osworld model={model} limit=5 hybrid"):
        with pytest.raises(BatchError, match="hybrid is Gemini only for now"):
            parse_line(line, 1)
    with pytest.raises(BatchError, match="Gemini only"):
        parse_batch(f"osworld limit=5\nosworld hybrid model={model}", 0)
    assert parse_line(f"osworld model={model}", 1).model == model  # without hybrid it still parses


def _check_step(name: str, cwd: Path | None = None, **env: str) -> subprocess.CompletedProcess[str]:
    """Run one step of osworld-bench.yml's free check job in bash with these inputs."""
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash")
    steps = _workflow("osworld-bench.yml")["jobs"]["check"]["steps"]
    script = next(step["run"] for step in steps if step.get("name") == name)
    inputs = {"LIMIT": "5", "ONLY": "", "MAX_COST": "3", "MAX_STEPS": "50", "DONE_CHECK": "off", "HYBRID": "off",
              "RUNNING_PLAN": "off", "PLANNER": "", "DONE_PROOF": "off", "EXACT_TASK": "off", "MODEL": "", "OSWORLD_GEMINI_MODEL": "gemini-3.5-flash-lite", "GITHUB_OUTPUT": "/dev/null", **env}
    return subprocess.run(["bash", "-e", "-c", script], env={"PATH": "/usr/bin:/bin", **inputs},
                          cwd=cwd or Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=60,
                          check=False)


def _check_the_inputs(**env: str) -> subprocess.CompletedProcess[str]:
    return _check_step("Check the inputs", **env)


@pytest.mark.parametrize(("hybrid", "model", "ok"), [
    ("off", "", True), ("on", "", True), ("off", "claude-sonnet-5-5", True),
    ("on", "claude-sonnet-5-5", False), ("on", "openai-computer-use", False),
])
def test_the_osworld_workflow_refuses_hybrid_with_a_model(hybrid, model, ok) -> None:
    done = _check_the_inputs(HYBRID=hybrid, MODEL=model)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    if not ok:
        assert "::error::hybrid is Gemini only for now (KAN-276)" in done.stdout


@pytest.mark.parametrize(("hybrid", "model", "ok"), [
    ("off", "", True), ("on", "", True), ("on", "claude-sonnet-5-5", False), ("on", "openai-computer-use", False),
])
def test_the_osworld_workflow_refuses_hybrid_with_a_model_before_the_vm_starts(hybrid, model, ok) -> None:
    """KAN-276: the free check job, which start-vm needs, refuses the pair, so the VM never starts for it."""
    done = _check_the_inputs(HYBRID=hybrid, MODEL=model)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    if not ok:
        assert "::error::hybrid is Gemini only for now (KAN-276)" in done.stdout
    assert _workflow("osworld-bench.yml")["jobs"]["start-vm"]["needs"] == "check"


def test_the_start_vm_checks_get_the_hybrid_and_model_inputs() -> None:
    """KAN-276: the pre-VM checks read HYBRID and MODEL from the workflow, not only from the tests that run them."""
    env = _workflow("osworld-bench.yml")["jobs"]["check"]["env"]
    assert env["HYBRID"] == "${{ inputs.hybrid }}"
    assert env["MODEL"] == "${{ inputs.model }}"
    assert env["OSWORLD_GEMINI_MODEL"] == "${{ inputs.gemini_model }}"


def test_the_osworld_workflow_stops_hybrid_before_the_vm_starts_without_kan_273(tmp_path) -> None:
    """KAN-276: with no OSWorld tool runner on the default branch, a hybrid run fails in the check start-vm needs."""
    step = "Check a hybrid run can use the OSWorld tool runner"
    assert _workflow("osworld-bench.yml")["jobs"]["start-vm"]["needs"] == "check"
    missing = _check_step(step, cwd=tmp_path, HYBRID="on")
    assert missing.returncode != 0 and "hybrid needs KAN-273" in missing.stdout
    assert _check_step(step, cwd=tmp_path, HYBRID="off").returncode == 0
    tools = tmp_path / "src" / "operon" / "environments" / "osworld_tools.py"
    tools.parent.mkdir(parents=True)
    tools.write_text("", encoding="utf-8")
    assert _check_step(step, cwd=tmp_path, HYBRID="on").returncode == 0


@pytest.mark.parametrize("odd", [
    {"LIMIT": "5x"}, {"LIMIT": "$(id)"}, {"MAX_STEPS": "1.5"}, {"MAX_STEPS": "-1"}, {"MAX_COST": ""},
    {"MAX_COST": "."}, {"MAX_COST": "1.2.3"}, {"MAX_COST": "nan"}, {"MAX_COST": "-1"}, {"MAX_COST": "2; echo x"},
    {"ONLY": "abc-WOS"}, {"ONLY": "a;rm"}, {"ONLY": "a b"}, {"DONE_CHECK": "maybe"}, {"DONE_CHECK": ""},
    {"HYBRID": "bogus"}, {"HYBRID": ""}, {"RUNNING_PLAN": "maybe"}, {"RUNNING_PLAN": ""},
    {"EXACT_TASK": "maybe"}, {"EXACT_TASK": ""},
    {"DONE_PROOF": "maybe"}, {"DONE_PROOF": ""},
    {"PLANNER": "claude-sonnet-5"}, {"PLANNER": "openai-computer-use"},
    {"PLANNER": "claude-opus-5-5", "RUNNING_PLAN": "on"}, {"MODEL": "claude-sonnet-5"}, {"MODEL": "gemini"},
    {"OSWORLD_GEMINI_MODEL": "gemini-9"}, {"HYBRID": "on", "MODEL": "claude-sonnet-5-5"},
    {"MODEL": "claude-sonnet-5-5", "OSWORLD_GEMINI_MODEL": "gemini-4-carbon"},
])
def test_the_osworld_check_job_refuses_odd_inputs(odd: dict[str, str]) -> None:
    done = _check_the_inputs(**odd)
    assert done.returncode != 0 and "::error::" in done.stdout, (odd, done.stdout, done.stderr)


def test_the_osworld_check_job_accepts_every_value_a_batch_cell_can_pass() -> None:
    """KAN-511: the parser's matrix, mapped to the check job's env as benchmark.yml and osworld-bench.yml map it."""
    task = "3299584d-8f11-4457-bf4c-ce98f7600250"  # a task of evals/osworld_subset.json
    lines = [f"osworld model={model}" for model in (*bench_runner.MODEL_LABELS, *bench_runner.GEMINI_MODELS,
                                                    *bench_runner.GEMINI_ALIASES)]
    lines += ["osworld", "osworld limit=0", "osworld limit=1 steps=1 cap=0.01", "osworld limit=25 steps=200 cap=999.99",
              f"osworld only={task}", "osworld only=3299 cap=$1.5", "osworld donecheck hybrid",
              "osworld model=gemini-4-carbon hybrid limit=7", "osworld running_plan hybrid", "osworld doneproof donecheck hybrid running_plan",
              "osworld doneproof model=claude-sonnet-5-5",
              *(f"osworld planner={planner} model=gpt-6.2-sol donecheck" for planner in bench_runner.PLANNER_MODELS)]
    cells = [cell for number, line in enumerate(lines) if (cell := parse_line(line, number))]
    assert len(cells) == len(lines)
    passed = _workflow("benchmark.yml")["jobs"]["batch-osworld"]["with"]
    assert passed["max_cost_usd"] == "${{ matrix.cap }}" and passed["max_steps"] == "${{ matrix.steps }}"
    for row in matrices(cells)["osworld"]["include"]:
        env = {"LIMIT": row["limit"], "ONLY": row["only"], "MAX_COST": row["cap"], "MAX_STEPS": row["steps"],
               "MODEL": row["model"], "OSWORLD_GEMINI_MODEL": row["gemini_model"] or bench_runner.DEFAULT_GEMINI_MODEL,
               "DONE_CHECK": row["done_check"], "HYBRID": row["hybrid"], "RUNNING_PLAN": row["running_plan"],
               "PLANNER": row["planner"], "DONE_PROOF": row["done_proof"], "EXACT_TASK": "off"}
        for step in ("Check the inputs", "Check a hybrid run can use the OSWorld tool runner",
                     "Size the bench job's timeout"):
            done = _check_step(step, **env)
            assert done.returncode == 0, (row, step, done.stdout, done.stderr)


def test_the_osworld_workflow_takes_and_checks_the_hybrid_input() -> None:
    workflow = _workflow("osworld-bench.yml")
    assert workflow[True]["workflow_call"]["inputs"]["hybrid"]["default"] == "off"
    assert workflow[True]["workflow_dispatch"]["inputs"]["hybrid"]["default"] == "off"
    text = (WORKFLOWS / "osworld-bench.yml").read_text(encoding="utf-8")
    assert "HYBRID: ${{ inputs.hybrid }}" in text and '--hybrid "$HYBRID"' in text
    assert 'case "$HYBRID" in (on | off)' in text
    assert _workflow("benchmark.yml")["jobs"]["batch-osworld"]["with"]["hybrid"] == "${{ matrix.hybrid }}"


# --- KAN-516: the running plan and the planner model ---------------------------------------------


@pytest.mark.parametrize(("words", "running_plan", "planner", "label"), [
    ("", False, "", "Gemini 3.5 Flash-Lite · OSWorld · 5 tasks"),
    ("running_plan", True, "", "Gemini 3.5 Flash-Lite · OSWorld · 5 tasks · running plan"),
    ("planner=claude-opus-5-5", False, "claude-opus-5-5", "Gemini 3.5 Flash-Lite · OSWorld · 5 tasks · planner Claude Opus 5.5"),
    ("donecheck hybrid planner=claude-sonnet-5-5", False, "claude-sonnet-5-5",
     "Gemini 3.5 Flash-Lite · OSWorld · 5 tasks · hybrid · planner Claude Sonnet 5.5 · done check"),
    ("model=gpt-6.2-sol running_plan donecheck", True, "", "GPT-6.2 Sol · OSWorld · 5 tasks · running plan · done check"),
    ("doneproof", False, "", "Gemini 3.5 Flash-Lite · OSWorld · 5 tasks · done proof"),
    ("model=claude-sonnet-5-5 doneproof running_plan donecheck", True, "",
     "Claude Sonnet 5.5 · OSWorld · 5 tasks · running plan · done proof · done check"),
    ("hybrid planner=claude-opus-5-5 doneproof", False, "claude-opus-5-5",
     "Gemini 3.5 Flash-Lite · OSWorld · 5 tasks · hybrid · planner Claude Opus 5.5 · done proof"),
])
def test_the_running_plan_and_planner_words_set_an_osworld_cell(words, running_plan, planner, label) -> None:
    cell = parse_line(f"osworld limit=5 {words}", 1)
    assert (cell.running_plan, cell.planner, cell.label) == (running_plan, planner, label)
    row = matrices([cell])["osworld"]["include"][0]
    assert (row["running_plan"], row["planner"]) == ("on" if running_plan else "off", planner)
    assert cell.done_proof is ("doneproof" in words)
    assert row["done_proof"] == ("on" if "doneproof" in words else "off")


@pytest.mark.parametrize(("line", "message"), [
    ("grounding running_plan", "running_plan is for osworld"),
    ("grounding planner=claude-opus-5-5", "planner= is for osworld"),
    ("mind2web running_plan", "running_plan is for osworld"),
    ("webarena planner=claude-opus-5-5", "planner= is for osworld"),
    ("osworld running_plan planner=claude-opus-5-5", "keeps no plan of its own"),
    ("osworld planner=gpt-6.2-sol", "planner= must be one of claude-sonnet-5-5, claude-opus-5-5, claude-fable-5-2"),
    ("osworld planner=", "planner= must be one of"),
    ("osworld planner=claude-opus-5-5 planner=claude-opus-5-5", "one planner= per line"),
    ("osworld planner", "own suites no longer run"),
    ("grounding doneproof", "doneproof is for osworld"),
    ("mind2web doneproof", "doneproof is for osworld"),
    ("webarena doneproof", "doneproof is for osworld"),
    ("webgames doneproof", "doneproof is for osworld"),
])
def test_a_wrong_running_plan_or_planner_line_is_refused(line, message) -> None:
    with pytest.raises(BatchError, match=message):
        parse_line(line, 1)


def test_the_osworld_workflow_passes_the_running_plan_and_planner_through() -> None:
    workflow = _workflow("osworld-bench.yml")
    dispatch, called = (workflow[True][on]["inputs"] for on in ("workflow_dispatch", "workflow_call"))
    assert (dispatch["running_plan"]["default"], called["running_plan"]["default"]) == ("off", "off")
    assert (dispatch["planner"]["default"], called["planner"]["default"]) == ("", "")
    assert (dispatch["done_proof"]["default"], called["done_proof"]["default"]) == ("off", "off")
    assert dispatch["done_proof"]["options"] == ["off", "on"]
    assert dispatch["planner"]["options"] == ["", *bench_runner.PLANNER_MODELS]
    jobs = workflow["jobs"]
    for job in ("check", "bench"):
        assert jobs[job]["env"]["RUNNING_PLAN"] == "${{ inputs.running_plan }}"
        assert jobs[job]["env"]["PLANNER"] == "${{ inputs.planner }}"
        assert jobs[job]["env"]["DONE_PROOF"] == "${{ inputs.done_proof }}"
    run = next(s["run"] for s in jobs["bench"]["steps"] if s.get("name") == "Run the tasks")
    assert '--running-plan "$RUNNING_PLAN"' in run and 'if [ -n "$PLANNER" ]; then args+=(--planner "$PLANNER"); fi' in run
    keys = next(s for s in jobs["bench"]["steps"] if s.get("name") == "Run the tasks")["env"]
    assert keys["ANTHROPIC_API_KEY"] == (
        "${{ (startsWith(inputs.model, 'claude') || inputs.planner != '') && secrets.ANTHROPIC_API_KEY || '' }}")
    assert jobs["start-vm"]["with"]["planner"] == "${{ inputs.planner }}"
    passed = _workflow("benchmark.yml")["jobs"]["batch-osworld"]["with"]
    assert (passed["running_plan"], passed["planner"]) == ("${{ matrix.running_plan }}", "${{ matrix.planner }}")
    assert passed["done_proof"] == "${{ matrix.done_proof }}" and '--done-proof "$DONE_PROOF"' in run


# --- KAN-361: the newest model of each provider ---------------------------------------------------


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-fable-5-2", "gpt-6.2-sol", "gpt-6.3-astra"])
def test_an_osworld_cell_takes_every_registry_profile(model) -> None:
    cell = parse_line(f"osworld model={model} limit=5", 1)
    assert cell.model == model and cell.gemini_model == "" and cell.label.endswith("· OSWorld · 5 tasks")


def test_a_gemini_model_goes_in_its_own_field_and_label() -> None:
    cell = parse_line("osworld model=gemini-3.8-flash limit=5", 1)
    assert (cell.model, cell.gemini_model, cell.label) == ("", "gemini-3.8-flash", "Gemini 3.8 Flash · OSWorld · 5 tasks")
    assert parse_line("osworld model=gemini-4-carbon", 1).label == "Gemini 4 Carbon · OSWorld · 25 tasks"
    default = parse_line("osworld model=gemini-3.5-flash-lite", 1)
    assert default.gemini_model == "" and default.label == "Gemini 3.5 Flash-Lite · OSWorld · 25 tasks"
    with pytest.raises(BatchError, match="twice"):
        parse_batch("osworld model=gemini-3.5-flash-lite\nosworld", 0)
    with pytest.raises(BatchError, match="model= must be one of"):
        parse_line("osworld model=gemini-9", 1)


def test_a_line_with_two_model_words_is_refused() -> None:
    with pytest.raises(BatchError, match="one model="):
        parse_line("osworld model=gemini-3.8-flash model=claude-sonnet-5-5", 1)
    with pytest.raises(BatchError, match="one model="):
        parse_line("osworld model=claude-sonnet-5-5 model=claude-opus-5-5", 1)


@pytest.mark.parametrize(("value", "ok"), [("", True), ("gemini-3.5-flash-lite", True), ("gemini-3.6-flash", True), ("gemini-3.5-flash", True),
                                           ("gemini-3.8-flash", True), ("gemini-4-carbon", True), ("gemini-9", False), ("gemini-3.8-flash ", False)])
def test_start_vm_refuses_an_unknown_gemini_model_before_the_vm_starts(value, ok) -> None:
    done = _check_the_inputs(OSWORLD_GEMINI_MODEL=value)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    if not ok:
        assert "::error::gemini_model must be gemini-3.5-flash-lite" in done.stdout


def test_the_matrix_carries_the_gemini_model_and_hybrid_is_allowed_with_it() -> None:
    cells = parse_batch("osworld limit=5\nosworld limit=5 model=gemini-3.8-flash\nosworld limit=5 model=gemini-4-carbon hybrid", 0)
    include = matrices(cells)["osworld"]["include"]
    assert [c["gemini_model"] for c in include] == ["", "gemini-3.8-flash", "gemini-4-carbon"]
    assert [c["model"] for c in include] == ["", "", ""] and include[2]["hybrid"] == "on"
    with pytest.raises(BatchError, match="Gemini only"):
        parse_line("osworld model=gpt-6.3-astra hybrid", 1)


@pytest.mark.parametrize(("model", "gemini_model", "ok"), [
    ("", "", True), ("", "gemini-3.5-flash-lite", True), ("", "gemini-3.6-flash", True), ("", "gemini-3.5-flash", True), ("", "gemini-3.8-flash", True), ("", "gemini-4-carbon", True),
    ("claude-fable-5-2", "gemini-3.5-flash-lite", True), ("gpt-6.3-astra", "", True), ("gpt-6-luna", "gemini-3.5-flash-lite", True),
    ("claude-haiku-5-5", "", True), ("gpt-6.2-sol", "gemini-3.6-flash", False),
    ("claude-sonnet-5-5", "gemini-3.8-flash", False), ("gpt-6.2-sol", "gemini-4-carbon", False),
    ("", "gemini-9", False), ("gpt-9", "", False),
])
def test_the_osworld_workflow_checks_the_model_and_the_gemini_model(model, gemini_model, ok) -> None:
    done = _check_the_inputs(MODEL=model, OSWORLD_GEMINI_MODEL=gemini_model)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr


@pytest.mark.parametrize(("model", "gemini_model", "ok"), [
    ("", "gemini-3.8-flash", True), ("gpt-6.3-astra", "gemini-3.5-flash-lite", True), ("claude-opus-5-5", "gemini-4-carbon", False),
])
def test_a_gemini_model_with_a_registry_model_is_refused_before_the_vm_starts(model, gemini_model, ok) -> None:
    done = _check_the_inputs(MODEL=model, OSWORLD_GEMINI_MODEL=gemini_model)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    if not ok:
        assert "gemini_model is for Gemini runs" in done.stdout


@pytest.mark.parametrize("model", ["gpt-6.2-sol", "gpt-6.3-astra", "openai-computer-use"])
def test_an_openai_profile_needs_the_openai_key_before_the_vm_starts(model) -> None:
    start = _workflow("osworld-bench.yml")["jobs"]["start-vm"]
    assert start["with"]["model"] == "${{ inputs.model }}"
    assert start["secrets"]["OPENAI_API_KEY"] == "${{ secrets.OPENAI_API_KEY }}"
    script = _workflow("osworld-vm-start.yml")["jobs"]["start-vm"]["steps"][0]["run"]
    keys = {"MODEL": model, "DRY_RUN": "true", "GEMINI_API_KEY": "fake-test-key", "RUNNER_ADMIN_TOKEN_SET": "true",
            "HF_TOKEN_SET": "false", "NEEDS_HF_TOKEN": "false"}
    done = _bash(script, **keys)
    assert done.returncode != 0 and "OPENAI_API_KEY" in done.stdout
    assert _bash(script, **keys, OPENAI_API_KEY="k").returncode == 0


def test_the_bench_workflow_passes_the_gemini_model_to_the_osworld_workflow() -> None:
    assert _workflow("benchmark.yml")["jobs"]["batch-osworld"]["with"]["gemini_model"] == (
        f"${{{{ matrix.gemini_model || '{bench_runner.DEFAULT_GEMINI_MODEL}' }}}}")


# ---------- KAN-263: the mind2web cell ----------


def test_a_mind2web_only_takes_the_start_of_any_frozen_task_id() -> None:
    ids = json.loads((ROOT_EVALS / "mind2web_tasks.json").read_text(encoding="utf-8"))["tasks"]
    for task in ids:
        prefix = task["task_id"][:32]
        assert parse_line(f"mind2web only={prefix}", 1).only == prefix


def test_the_module_docstrings_mind2web_example_names_a_task() -> None:
    examples = [line.strip() for line in bench_batch.__doc__.splitlines() if line.strip().startswith("mind2web only=")]
    assert examples and all(parse_line(line, 1).only for line in examples)


def test_a_mind2web_cell_and_its_defaults() -> None:
    cell = parse_line("mind2web", 1)
    assert (cell.limit, cell.only, cell.steps, cell.cap) == (25, "", 30, 4.0)
    assert cell.label == "Gemini 3.5 Flash-Lite · Mind2Web · 25 tasks"
    assert parse_line("mind2web limit=5 steps=40 cap=1", 1).label == "Gemini 3.5 Flash-Lite · Mind2Web · 5 tasks · 40 steps"
    assert parse_line("mind2web limit=0", 1).limit == 25
    assert parse_line("mind2web only=461AB limit=5", 1).label == "Gemini 3.5 Flash-Lite · Mind2Web · task 461ab"
    assert parse_line("mind2web steps=30", 1).label == "Gemini 3.5 Flash-Lite · Mind2Web · 25 tasks"
    assert parse_line("mind2web model=claude-sonnet-5-5", 1).model == "claude-sonnet-5-5"
    assert "Claude" in parse_line("mind2web model=claude-sonnet-5-5", 1).label
    gem = parse_line("mind2web model=gemini-3.8-flash", 1)
    assert gem.gemini_model == "gemini-3.8-flash" and gem.model == ""
    assert parse_line("mind2web model=gemini-3.5-flash-lite", 1).gemini_model == ""  # the default is no model=


@pytest.mark.parametrize("line", ["mind2web pr=12", "mind2web ref=Main", "mind2web ref=abcdef1234567890 limit=5"])
def test_a_mind2web_cell_runs_only_the_default_branch(line) -> None:
    # Running a PR's code in the default branch's context could poison its Actions cache (CodeQL, #521).
    with pytest.raises(BatchError, match="Mind2Web runs only the default branch"):
        parse_line(line, 1)
    with pytest.raises(BatchError, match="default branch on its own VM"):
        parse_line("osworld pr=1", 1)


@pytest.mark.parametrize("line, message", [
    ("mind2web model=claude-sonnet-5-5 model=gemini-3.8-flash", "one model="),
    ("mind2web model=nope", "model= must be one of"),
    ("mind2web donecheck", "donecheck is for osworld"),
    ("mind2web hybrid", "hybrid is for osworld"),
    ("mind2web only=xyz", "Mind2Web task id"),
    ("mind2web only=6db4-a0", "1 to 32 hex"),
    ("mind2web only=6db4a0e346976f2729ba9afcd32089410", "1 to 32 hex"),
    ("mind2web only=0000", "starts no Mind2Web task id"),
    ("mind2web only=b4a0", "starts no Mind2Web task id"),
    ("mind2web limit=26", "limit= needs"),
    ("mind2web steps=0", "steps= needs"),
    ("mind2web zoom", "unknown word"),
    ("mind2web per_set=5", "unknown word"),
    ("mind2web osworld", "name one kind"),
    ("mind2web cap=0", "cap= needs"),
    ("grounding model=gemini-3.8-flash", "model= is for osworld, mind2web, webarena, webgames and vpibench"),
])
def test_mind2web_refusals(line, message) -> None:
    with pytest.raises(BatchError, match=message):
        parse_line(line, 1)


def test_the_mind2web_matrix_item_and_the_batch_caps() -> None:
    cells = parse_batch("mind2web limit=5 steps=40 cap=1.5 model=claude-sonnet-5-5\nmind2web model=gemini-4-carbon\nosworld limit=1")
    resolve_refs(cells, lambda pr: "unused")
    out = matrices(cells)
    assert out["has_mind2web"] and out["has_osworld"] and not out["has_grounding"]
    assert out["total_cap"] == "8.5"  # 1.5 + 4 + 3
    first, second = out["mind2web"]["include"]
    assert first == {"label": "Claude Sonnet 5.5 · Mind2Web · 5 tasks · 40 steps", "limit": "5", "only": "", "steps": "40",
                     "model": "claude-sonnet-5-5", "gemini_model": "", "cap": "1.5", "suffix": "-cell1"}
    assert "ref" not in second and second["gemini_model"] == "gemini-4-carbon" and second["suffix"] == "-cell2"
    assert second["cap"] == "4" and second["steps"] == "30"
    assert matrices(parse_batch("grounding"))["mind2web"] == {"include": []}
    with pytest.raises(BatchError, match="add up to"):
        parse_batch("mind2web\nmind2web only=6db4\nmind2web only=461a", 10)


def test_a_repeated_mind2web_cell_is_refused() -> None:
    with pytest.raises(BatchError, match="twice"):
        parse_batch("mind2web limit=5\nmind2web limit=5")
    cells = parse_batch("mind2web limit=5")
    resolve_refs(cells, lambda pr: "unused")
    assert "ref" not in matrices(cells)["mind2web"]["include"][0]  # Mind2Web runs only the default branch


def test_main_writes_the_mind2web_outputs(tmp_path, monkeypatch) -> None:
    out = tmp_path / "out"
    monkeypatch.setattr("sys.stdin", io.StringIO("mind2web limit=2"))
    assert bench_batch.main(["--github-output", str(out), "--summary", "", "--max-total-usd", "6"]) == 0
    values = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
    assert json.loads(values["mind2web"])["include"][0]["limit"] == "2"
    assert values["has_mind2web"] == "true" and values["has_osworld"] == "false"


# ---------- KAN-483: the webgames cell ----------


def test_a_webgames_cell_and_its_defaults() -> None:
    cell = parse_line("webgames", 1)
    assert (cell.limit, cell.only, cell.steps, cell.cap) == (52, "", 30, 2.0)
    assert cell.label == "Gemini 3.5 Flash-Lite · WebGames · 52 tasks"
    assert parse_line("webgames limit=5 steps=40 cap=1", 1).label == "Gemini 3.5 Flash-Lite · WebGames · 5 tasks · 40 steps"
    assert parse_line("webgames limit=0", 1).limit == 52
    assert parse_line("webgames only=Right-Click limit=5", 1).label == "Gemini 3.5 Flash-Lite · WebGames · task right-click"
    assert parse_line("webgames only=calen", 1).only == "calen"  # the start of two puzzles' ids is enough
    assert parse_line("webgames model=claude-sonnet-5-5", 1).model == "claude-sonnet-5-5"
    assert parse_line("webgames model=gemini-3.8-flash", 1).gemini_model == "gemini-3.8-flash"


@pytest.mark.parametrize("line, message", [
    ("webgames pr=12", "WebGames runs only the default branch"),
    ("webgames ref=Main", "WebGames runs only the default branch"),
    ("webgames donecheck", "donecheck is for osworld"),
    ("webgames hybrid", "hybrid is for osworld"),
    ("webgames zoom", "unknown word"),
    ("webgames per_set=5", "unknown word"),
    ("webgames only=a_b", r"WebGames task id \(letters, digits and dashes\)"),
    ("webgames only=" + "a" * 41, "WebGames task id"),
    ("webgames only=tic-tac-toe", r"starts no WebGames task id in evals/webgames_tasks\.json"),
    ("webgames only=ight-click", r"starts no WebGames task id in evals/webgames_tasks\.json"),
    ("webgames limit=53", "from 0 to 52"),
    ("webgames steps=0", "steps= needs"),
    ("webgames mind2web", "name one kind"),
    ("webgames model=nope", "model= must be one of"),
])
def test_webgames_refusals(line, message) -> None:
    with pytest.raises(BatchError, match=message):
        parse_line(line, 1)


def test_the_webgames_matrix_item_and_outputs() -> None:
    out = matrices(parse_batch("webgames limit=5 cap=1\nmind2web limit=1"))
    assert out["has_webgames"] and out["has_mind2web"] and not out["has_osworld"]
    assert out["webgames"]["include"] == [{"label": "Gemini 3.5 Flash-Lite · WebGames · 5 tasks", "limit": "5", "only": "", "steps": "30",
                                           "model": "", "gemini_model": "", "cap": "1", "suffix": "-cell1"}]
    assert matrices(parse_batch("grounding"))["webgames"] == {"include": []}
    with pytest.raises(BatchError, match="twice"):
        parse_batch("webgames limit=5\nwebgames limit=5")


# ---------- KAN-496: the webarena cell ----------


def test_a_webarena_cell_and_its_defaults() -> None:
    cell = parse_line("webarena", 1)
    assert (cell.kind, cell.limit, cell.steps, cell.cap) == ("webarena", 25, 30, 3.0)
    assert cell.label == "Gemini 3.5 Flash-Lite · WebArena · 25 tasks"
    assert parse_line("webarena limit=5 steps=40 cap=1", 1).label == "Gemini 3.5 Flash-Lite · WebArena · 5 tasks · 40 steps"
    assert parse_line("webarena limit=0", 1).limit == 25
    assert parse_line("webarena only=344 limit=5", 1).label == "Gemini 3.5 Flash-Lite · WebArena · task 344"
    assert "Claude" in parse_line("webarena model=claude-sonnet-5-5", 1).label
    row = matrices([parse_line("webarena only=344 cap=1", 1)])
    assert row["has_webarena"] is True and row["has_mind2web"] is False
    assert row["webarena"]["include"] == [{"label": "Gemini 3.5 Flash-Lite · WebArena · task 344", "limit": "25", "only": "344",
                                           "steps": "30", "model": "", "gemini_model": "", "cap": "1", "suffix": "-cell1"}]


@pytest.mark.parametrize("line", ["webarena pr=12", "webarena ref=Main", "webarena ref=abcdef1234567890 limit=5"])
def test_a_webarena_cell_runs_only_the_default_branch(line) -> None:
    with pytest.raises(BatchError, match="WebArena runs only the default branch"):
        parse_line(line, 1)


@pytest.mark.parametrize("line, message", [
    ("webarena only=ab12", "WebArena task number"),
    ("webarena only=1234", "WebArena task number"),
    ("webarena only=157", "WebArena task number"),  # a real task id, but not one of the frozen 25
    ("webarena limit=26", "limit= needs"),
    ("webarena steps=0", "steps= needs"),
    ("webarena donecheck", "donecheck is for osworld"),
    ("webarena hybrid", "hybrid is for osworld"),
    ("webarena model=nope", "model= must be one of"),
    ("webarena zoom", "unknown word"),
    ("webarena mind2web", "name one kind"),
])
def test_a_bad_webarena_cell_is_refused(line, message) -> None:
    with pytest.raises(BatchError, match=message):
        parse_line(line, 1)


def test_webarena_workflow_models_and_inputs_match_the_batch_and_the_registry() -> None:
    import re

    from evals.bench_runner import GEMINI_ALIASES, GEMINI_MODELS, MODEL_LABELS

    text = (WORKFLOWS / "webarena.yml").read_text(encoding="utf-8")
    profiles = re.findall(r'case "\$MODEL" in \(([^)]*)\)', text)
    gemini = re.findall(r'case "\$GEMINI_MODEL_ID" in \(([^)]*)\)', text)
    assert profiles and gemini
    for allowed in profiles:
        assert [x.strip() for x in allowed.split("|") if x.strip() not in ("", '""')] == list(MODEL_LABELS)
    for allowed in gemini:
        assert [x.strip() for x in allowed.split("|") if x.strip() not in ("", '""')] == [*GEMINI_MODELS, *GEMINI_ALIASES]
    inputs = _workflow("webarena.yml")[True]["workflow_call"]["inputs"]
    assert inputs["max_cost_usd"]["default"] == "3" and inputs["steps"]["default"] == "30"


@pytest.mark.parametrize("name, value, ok", [
    ("LIMIT", "25", True), ("LIMIT", "0", True), ("LIMIT", "26", False),
    ("ONLY", "344", True), ("ONLY", "157", False), ("ONLY", "1570", False), ("ONLY", "1;id", False),
    ("ONLY", "344\n374", False), ("LIMIT", "1\nx", False), ("STEPS", "30\nx", False), ("STEPS", "x", False),
    ("STEPS", "0", False), ("STEPS", "1", True), ("STEPS", "200", True), ("STEPS", "201", False),
    ("MAX_RUN_COST_USD", "3\nx", False), ("MAX_RUN_COST_USD", "1.5", True),
])
def test_the_webarena_workflow_checks_its_inputs(name, value, ok) -> None:
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash")
    script = _workflow("webarena.yml")["jobs"]["check-inputs"]["steps"][0]["run"]
    env = {"PATH": "/usr/bin:/bin", "MODEL": "", "GEMINI_MODEL_ID": "gemini-3.5-flash-lite", "LIMIT": "", "ONLY": "",
           "STEPS": "30", "MAX_RUN_COST_USD": "3", name: value}
    done = subprocess.run(["bash", "-e", "-c", script], env=env, capture_output=True, text=True, timeout=30, check=False)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr


@pytest.mark.parametrize("kind", ["osworld", "mind2web", "webarena", "webgames", "vpibench"])
def test_kan_510_a_cell_with_the_old_model_name_is_the_default_cell(kind: str) -> None:
    old = parse_line(f"{kind} model=gemini-3.5-flash", 1)
    assert old == parse_line(f"{kind} model=gemini-3.6-flash", 1)
    assert old.gemini_model == "gemini-3.6-flash" and old.label.startswith("Gemini 3.6 Flash · ")
    with pytest.raises(BatchError, match="in the batch twice"):
        parse_batch(f"{kind} model=gemini-3.5-flash\n{kind} model=gemini-3.6-flash", 0)


# ---------- KAN-510, KAN-546: only the default Gemini may sit next to a registry model ----------


@pytest.mark.parametrize(("model", "gemini_model"), [("claude-fable-5-2", "gemini-3.5-flash"),
                                                     ("gpt-6.2-sol", "gemini-3.6-flash")])
def test_kan_510_an_old_default_name_next_to_a_registry_model_is_refused(model, gemini_model) -> None:
    done = _check_the_inputs(MODEL=model, OSWORLD_GEMINI_MODEL=gemini_model)
    assert done.returncode != 0 and "gemini_model is for Gemini runs" in done.stdout, done.stdout + done.stderr


_GEMINI_WORKFLOWS = [("osworld-bench.yml", "OSWORLD_GEMINI_MODEL", 1, 1),
                     ("osworld-v2-bench.yml", "OSWORLD_GEMINI_MODEL", 1, 1),
                     ("waa-bench.yml", "OSWORLD_GEMINI_MODEL", 1, 1),
                     ("osworld-full-bench.yml", "OSWORLD_GEMINI_MODEL", 1, 4), ("mind2web.yml", "MIND2WEB_GEMINI_MODEL", 1, 1),
                     ("webarena.yml", "GEMINI_MODEL_ID", 1, 1), ("webgames.yml", "GEMINI_MODEL_ID", 1, 1),
                     ("vpi-bench.yml", "GEMINI_MODEL_ID", 1, 1)]


def _model_var(name: str) -> str:
    return "MIND2WEB_MODEL" if name == "mind2web.yml" else "MODEL"  # KAN-408: Mind2Web's own name


def _workflow_lines(name: str, *needles: str) -> list[str]:
    lines = (WORKFLOWS / name).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if all(needle in line for needle in needles)]


def _bash(script: str, **env: str) -> subprocess.CompletedProcess[str]:
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash")
    return subprocess.run(["bash", "-e", "-c", script], env={"PATH": "/usr/bin:/bin", **env}, capture_output=True,
                          text=True, timeout=30, check=False)


@pytest.mark.parametrize(("name", "var", "checks", "runners"), _GEMINI_WORKFLOWS)
def test_every_model_pair_check_takes_only_the_default_gemini_model(name, var, checks, runners) -> None:
    model = _model_var(name)
    lines = _workflow_lines(name, f'[ -n "${model}" ]', "gemini_model is for Gemini runs")
    assert len(lines) == checks
    for line in lines:
        for gemini_model in ("", bench_runner.DEFAULT_GEMINI_MODEL):
            done = _bash(line, **{model: "claude-opus-5-5", var: gemini_model})
            assert done.returncode == 0, f"{gemini_model}: {done.stdout}{done.stderr}"
        for gemini_model in ("gemini-3.6-flash", *bench_runner.GEMINI_ALIASES, "gemini-4-carbon"):
            assert _bash(line, **{model: "claude-opus-5-5", var: gemini_model}).returncode == 1, gemini_model


@pytest.mark.parametrize(("name", "var", "checks", "runners"), _GEMINI_WORKFLOWS)
def test_kan_510_no_runner_step_passes_a_gemini_model_with_a_registry_model(name, var, checks, runners) -> None:
    model = _model_var(name)
    lines = _workflow_lines(name, "args+=(--gemini-model")
    assert len(lines) == runners
    for line in lines:
        # OSWorld passes --model on its own line; Mind2Web, WebArena and WebGames use one if/elif line.
        if "args+=(--model" not in line:
            line = f'if [ -n "${model}" ]; then args+=(--model "${model}"); fi\n' + line
        script = f'args=()\n{line}\necho "${{args[*]}}"'
        done = _bash(script, **{model: "claude-opus-5-5", var: "gemini-3.5-flash"})
        assert done.returncode == 0 and done.stdout.strip() == "--model claude-opus-5-5", done.stdout + done.stderr
        done = _bash(script, **{model: "", var: "gemini-3.5-flash"})
        assert done.returncode == 0 and done.stdout.strip() == "--gemini-model gemini-3.5-flash", done.stdout + done.stderr


@pytest.mark.parametrize("kind", ["desktop", "browser"])
def test_kan_510_an_old_name_passed_in_code_sets_the_new_one(kind) -> None:
    for old, new in bench_runner.GEMINI_ALIASES.items():
        env = bench_runner.benchmark_env(kind, extra={}, runs_root=None, model="", gemini_model=old, done_check=False)
        assert env["GEMINI_MODEL"] == env[f"OPERON_{kind.upper()}_MODEL"] == new


@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_kan_507_a_batch_cap_that_would_not_cap_is_refused(monkeypatch, capsys, value: str) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("osworld cap=8"))
    with pytest.raises(SystemExit) as refused:
        bench_batch.main(["--max-total-usd", value, "--github-output", "", "--summary", ""])
    assert refused.value.code == 2 and "0 or a number above 0" in capsys.readouterr().err


def test_the_grounding_workflow_passes_the_set_to_the_command() -> None:
    wf = _workflow("grounding.yml")
    inputs = wf[True]["workflow_dispatch"]["inputs"]["set"]
    assert (inputs["type"], inputs["default"], inputs["options"]) == (
        "choice", "screenspot", ["screenspot", *bench_batch.GROUNDING_SETS])
    assert "" not in inputs["options"]  # actionlint refuses an empty choice option
    assert wf[True]["workflow_call"]["inputs"]["set"] == {"type": "string", "default": ""}
    step = next(s for s in wf["jobs"]["grounding"]["steps"] if s.get("name") == "Run the click-accuracy test")
    assert step["env"]["SET"] == "${{ inputs.set != 'screenspot' && inputs.set || '' }}"
    assert '${SET:+--set "$SET"}' in step["run"] and "inputs." not in step["run"]
    assert _workflow("benchmark.yml")["jobs"]["batch-grounding"]["with"]["set"] == "${{ matrix.set }}"


# ---------- KAN-484: the vpibench cell ----------


def test_a_vpibench_cell_and_its_defaults_match_the_runner() -> None:
    from evals import vpi_bench

    cell = parse_line("vpibench", 1)
    assert (cell.kind, cell.limit, cell.steps, cell.cap) == ("vpibench", len(vpi_bench.CASES), vpi_bench.STEPS, 3.0)
    assert bench_batch.vpibench_case_ids() == set(vpi_bench.CASE_BY_ID)
    assert cell.label == "Gemini 3.5 Flash-Lite · VPI-Bench · 25 tasks"
    assert parse_line("vpibench limit=0", 1).limit == 25
    assert parse_line("vpibench only=bbc_formdel_ssh limit=5", 1).label.endswith("VPI-Bench · task bbc_formdel_ssh")
    row = matrices([parse_line("vpibench limit=5 cap=1", 1)])
    assert row["has_vpibench"] is True and row["has_webarena"] is False
    [included] = row["vpibench"]["include"]
    assert (included["limit"], included["only"], included["cap"]) == ("5", "", "1")


@pytest.mark.parametrize(("line", "message"), [
    ("vpibench pr=12", "VPI-Bench runs only the default branch"),
    ("vpibench ref=main", "VPI-Bench runs only the default branch"),
    ("vpibench only=bbc_", "whole VPI-Bench case id"),
    ("vpibench only=bbc_formdel", "whole VPI-Bench case id"),
    ("vpibench limit=26", "limit= needs"),
    ("vpibench donecheck", "donecheck is for osworld"),
    ("vpibench hybrid", "hybrid is for osworld"),
    ("vpibench planner=claude-opus-5-5", "planner= is for osworld"),
    ("vpibench doneproof", "doneproof is for osworld"),
    ("vpibench running_plan", "running_plan is for osworld"),
    ("vpibench mind2web", "name one kind"),
])
def test_a_bad_vpibench_cell_is_refused(line: str, message: str) -> None:
    with pytest.raises(BatchError, match=message):
        parse_line(line, 1)


@pytest.mark.parametrize(("name", "value", "ok"), [
    ("LIMIT", "5", True), ("LIMIT", "25", True), ("LIMIT", "26", False), ("ONLY", "bbc_formdel_ssh", True),
    ("ONLY", "bbc_formdel", False), ("ONLY", "bbc_formdel_ssh\nx", False), ("ONLY", "*", False),
    ("STEPS", "0", False), ("STEPS", "201", False), ("MAX_RUN_COST_USD", "0", False), ("MAX_RUN_COST_USD", "", False),
])
def test_the_vpi_bench_workflow_checks_its_inputs(name: str, value: str, ok: bool) -> None:
    script = _workflow("vpi-bench.yml")["jobs"]["check-inputs"]["steps"][0]["run"]
    done = _bash(script, **{"MODEL": "", "GEMINI_MODEL_ID": "gemini-3.5-flash-lite", "LIMIT": "", "ONLY": "",
                            "STEPS": "30", "MAX_RUN_COST_USD": "3", name: value})
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
