"""Offline checks for the grounding eval: sampling, scoring and the run loop (no network, no model)."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import io
import json
import logging
import os
import ssl
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from PIL import Image

from evals import grounding
from evals.grounding import (
    Sample,
    first_point,
    osworld_g_samples,
    pro_samples,
    score,
    score_sample,
    stratified,
    v2_samples,
)
from operon.core.model_calls import ModelCallAttempt
from operon.models.policy import ActionType, AgentAction, PolicyDecision


def _png(width: int = 200, height: int = 100) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def _sample(i: int, data_type: str = "text", group: str = "") -> Sample:
    return Sample(f"s{i}", "pro", f"do {i}", f"img{i}.png", (10, 10, 50, 50), data_type, "app", group)


def test_stratified_is_balanced_and_stable() -> None:
    pool = [_sample(i, "text" if i % 4 else "icon") for i in range(40)]  # 10 icons, 30 text

    picked = stratified(pool, 10, lambda s: s.data_type)

    assert [s.data_type for s in picked].count("icon") == 5
    assert picked == stratified(list(reversed(pool)), 10, lambda s: s.data_type)
    # A small stratum runs out and the others fill the rest.
    assert len(stratified(pool, 30, lambda s: s.data_type)) == 30
    assert len(stratified(pool, 100, lambda s: s.data_type)) == 40


def test_dataset_rows_become_samples_with_corner_boxes() -> None:
    (v2,) = v2_samples([{"img_filename": "a.png", "bbox": [10, 20, 30, 40], "instruction": "x", "data_type": "icon",
                         "data_source": "windows"}], "desktop")
    assert v2.bbox == (10, 20, 40, 60) and v2.set == "v2-desktop" and v2.id == "v2-desktop-0"
    (pro,) = pro_samples([{"id": "excel_0", "img_filename": "excel/a.png", "bbox": [1, 2, 3, 4], "instruction": "y",
                           "ui_type": "text", "application": "excel", "platform": "macos", "group": "Office"}])
    assert pro.bbox == (1, 2, 3, 4) and pro.image == "images/excel/a.png" and pro.group == "Office"


def test_score_and_first_point() -> None:
    assert score((30, 30), (10, 10, 50, 50)) == ("hit", 0.0)
    assert score((10, 50), (10, 10, 50, 50))[0] == "hit"  # edges count
    assert score((60, 30), (10, 10, 50, 50)) == ("miss", 30.0)
    assert score(None, (10, 10, 50, 50)) == ("no_click", None)

    click = AgentAction(action_type=ActionType.CLICK, x=5, y=6)
    assert first_point(click) == (5, 6)
    batch = AgentAction(action_type=ActionType.BATCH, actions=[AgentAction(action_type=ActionType.WAIT, wait_ms=100), click])
    assert first_point(batch) == (5, 6)
    assert first_point(AgentAction(action_type=ActionType.WAIT, wait_ms=100)) is None


def test_range_reader_lets_zipfile_read_one_member() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("screenspotv2_image/a.png", b"first")
        archive.writestr("screenspotv2_image/b.png", b"second" * 1000)
    blob = buffer.getvalue()

    def serve(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(blob))})
        start, end = request.headers["range"].removeprefix("bytes=").split("-")
        return httpx.Response(206, content=blob[int(start): int(end) + 1])

    http = httpx.Client(transport=httpx.MockTransport(serve))
    reader = grounding.RangeReader(http, "https://example.test/x.zip")
    archive = zipfile.ZipFile(io.BufferedReader(reader, buffer_size=64))
    assert archive.read("screenspotv2_image/b.png") == b"second" * 1000


class FakeDataset:
    def __init__(self, samples: list[Sample]) -> None:
        self._samples = samples

    def samples(self, set_name: str) -> list[Sample]:
        return [s for s in self._samples if s.set == set_name]

    def image(self, sample: Sample) -> bytes:
        return _png()


class FakeBackend:
    """Clicks where the sample's instruction says (``x,y``), or proposes no click."""

    def __init__(self, sample: Sample, usage) -> None:
        self.sample, self.usage = sample, usage

    async def perceive(self, screenshot, state):
        assert screenshot.width == 200 and screenshot.height == 100
        assert self.sample.instruction in state.intent
        return None

    async def choose_action(self, state, perception):
        if self.sample.instruction == "boom":
            raise RuntimeError("API down")
        if self.sample.instruction == "none":
            action = {"action_type": "wait", "wait_ms": 1000}
        else:
            x, y = map(int, self.sample.instruction.split(","))
            action = {"action_type": "click", "x": x, "y": y}
        return PolicyDecision.model_validate({"action": action, "rationale": "r", "confidence": 0.5, "active_subgoal": "g"})

    def latest_debug_artifacts(self):
        return type("Artifacts", (), {"usage": self.usage})()


async def test_run_scores_every_sample_and_saves_a_report(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    usage = type("Usage", (), {"estimated_cost_usd": 0.01, "input_tokens": 100, "output_tokens": 5,
                               "thoughts_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0})()
    box = (10, 10, 50, 50)
    samples = [
        Sample("a", "v2-web", "30,30", "a.png", box, "text", "web"),
        Sample("b", "v2-web", "90,90", "b.png", box, "icon", "web"),
        Sample("c", "v2-desktop", "none", "c.png", box, "icon", "windows"),
        Sample("d", "v2-desktop", "boom", "d.png", box, "text", "windows"),
    ]
    args = grounding.build_parser().parse_args(["--per-set", "5", "--out-dir", str(tmp_path / "out"), "--set", "v2-web",
                                                "--set", "v2-desktop"])

    code = await grounding.run(args, make_backend=lambda s: FakeBackend(s, usage), dataset=FakeDataset(samples))

    assert code == 0
    (saved,) = (tmp_path / "out").glob("grounding-*.json")
    report = json.loads(saved.read_text())
    assert "results" not in report  # the dashboard importer must not take it for a live_bench report
    outcomes = {s["id"]: s["outcome"] for s in report["samples"]}
    assert outcomes == {"a": "hit", "b": "miss", "c": "no_click", "d": "error"}
    summary = report["summary"]
    assert summary["hit"] == 1 and summary["accuracy"] == round(1 / 3, 3)  # errors are not scored
    assert summary["by_set"]["v2-web"]["by_type"]["text"]["accuracy"] == 1.0
    assert summary["cost_usd"] == 0.03  # the errored sample made no call
    assert not (tmp_path / ".var" / "grounding").exists() or not any((tmp_path / ".var" / "grounding").iterdir())


async def test_zoom_flag_turns_zoom_on_and_is_recorded(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPERON_ZOOM", raising=False)
    usage = type("Usage", (), {"estimated_cost_usd": 0.01})()
    samples = [Sample("a", "pro", "30,30", "a.png", (10, 10, 50, 50), "text", "app")]
    args = grounding.build_parser().parse_args(["--set", "pro", "--zoom", "dense", "--out-dir", str(tmp_path / "out")])

    assert await grounding.run(args, make_backend=lambda s: FakeBackend(s, usage), dataset=FakeDataset(samples)) == 0

    assert os.environ["OPERON_ZOOM"] == "dense"  # the real backend reads it when built
    (saved,) = (tmp_path / "out").glob("grounding-*.json")
    assert json.loads(saved.read_text())["zoom"] == {"mode": "dense", "min_side": 2000, "factor": 2.0}


HOSTILE_SHELL = {"OPERON_BROWSER_THINKING": "high", "OPERON_ZOOM": "always", "OPERON_ZOOM_MIN_SIDE": "1",
                 "OPERON_ZOOM_FACTOR": "5", "OPERON_GEMINI_SAFETY": "high_only", "OPERON_BATCH_HINT": "on"}


async def _first_request(tmp_path, monkeypatch, shell: dict[str, str], *argv: str) -> tuple[dict, dict]:
    """The first request body ``grounding.run`` sends through the real ``BackendFactory``, and its report."""
    import operon.clients.gemini_computer_use as computer_use

    monkeypatch.chdir(tmp_path)
    for name in HOSTILE_SHELL:
        monkeypatch.delenv(name, raising=False)
    for name, value in shell.items():
        monkeypatch.setenv(name, value)
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "stop"}})

    real = computer_use.GeminiComputerUseHttpClient
    with monkeypatch.context() as patch:
        patch.setattr(computer_use, "GeminiComputerUseHttpClient", lambda **kwargs: real(
            transport=httpx.MockTransport(handler), retry_backoff_seconds=0, max_retries=0,
            **{**kwargs, "api_key": "fake-test-key"}))
        samples = [Sample("a", "pro", "click it", "a.png", (10, 10, 50, 50), "text", "app")]
        args = grounding.build_parser().parse_args(["--set", "pro", "--out-dir", str(tmp_path / "out"), *argv])
        await grounding.run(args, dataset=FakeDataset(samples))
    (saved,) = (tmp_path / "out").glob("grounding-*.json")
    return sent[0], json.loads(saved.read_text())


async def test_kan_638_the_shell_changes_nothing_grounding_sends(tmp_path, monkeypatch) -> None:
    (tmp_path / "clean").mkdir()
    clean, _ = await _first_request(tmp_path / "clean", monkeypatch, {})
    (tmp_path / "hostile").mkdir()
    hostile, report = await _first_request(tmp_path / "hostile", monkeypatch, HOSTILE_SHELL)

    assert hostile == clean
    assert report["effort"] == "low"
    assert report["zoom"] == {"mode": "dense", "min_side": 2000, "factor": 2.0}


@pytest.mark.parametrize(("flag", "effort"), [("high", "high"), ("", None)])
async def test_kan_638_the_effort_flag_still_wins(tmp_path, monkeypatch, flag, effort) -> None:
    payload, report = await _first_request(tmp_path, monkeypatch, {"OPERON_BROWSER_THINKING": "minimal"},
                                           "--effort", flag)

    assert report["effort"] == effort
    assert payload["generationConfig"].get("thinkingConfig", {}).get("thinkingLevel") == effort


async def test_run_stops_at_the_cost_cap(tmp_path) -> None:
    usage = type("Usage", (), {"estimated_cost_usd": 1.0})()
    samples = [Sample(f"s{i}", "pro", "30,30", "x.png", (10, 10, 50, 50), "text", "app") for i in range(5)]

    results, stopped = await grounding.run_samples(
        samples, FakeDataset(samples), lambda s: FakeBackend(s, usage), tmp_path, concurrency=1, max_cost_usd=2.0,
    )

    assert len(results) == 2
    assert stopped == {"limit_usd": 2.0, "spent_usd": 2.0, "tasks_planned": 5, "tasks_run": 2}


def test_samples_whose_model_has_no_price_are_counted() -> None:
    from types import SimpleNamespace

    from evals.grounding import SampleResult, _unpriced_model, summarize

    assert _unpriced_model(SimpleNamespace(model="new-model", input_tokens=900, output_tokens=5, estimated_cost_usd=None)) == "new-model"
    assert _unpriced_model(SimpleNamespace(model="priced", input_tokens=900, output_tokens=5, estimated_cost_usd=0.01)) is None
    assert _unpriced_model(SimpleNamespace(model="idle", input_tokens=0, output_tokens=0, estimated_cost_usd=None)) is None
    assert _unpriced_model(None) is None

    def sample(unpriced):
        return SampleResult(id="s", set="v2-web", data_type="text", source="x", instruction="i", outcome="hit",
                            x=1, y=1, bbox=[0, 0, 2, 2], distance_px=0.0, image_width=10, image_height=10,
                            seconds=1.0, cost_usd=0.0, input_tokens=9, output_tokens=1, cache_read_tokens=0,
                            cache_write_tokens=0, detail="", unpriced_model=unpriced)

    summary = summarize([sample("new-model"), sample(None), sample("new-model")])
    assert summary["unpriced_calls"] == 2 and summary["unpriced_models"] == ["new-model"]


def test_kan_401_grounding_pins_the_gemini_endpoint(monkeypatch) -> None:
    from evals.bench_runner import GEMINI_API_BASE_URL

    monkeypatch.setenv("GEMINI_API_BASE_URL", "http://127.0.0.1:9/from-the-shell")
    factory = grounding.BackendFactory("gemini-3.5-flash-lite", None)
    factory(_sample(1))
    assert factory._client.api_base_url == GEMINI_API_BASE_URL


@pytest.mark.parametrize(("argv", "setting", "model"), [
    (["--model", "gemini-3.5-flash"], None, "gemini-3.6-flash"),
    ([], "gemini-3.5-flash", "gemini-3.6-flash"),
    ([], None, "gemini-3.5-flash-lite"),
])
async def test_kan_510_the_old_model_name_runs_and_is_reported_as_3_6_flash(tmp_path, monkeypatch, argv, setting,
                                                                          model) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPERON_BROWSER_MODEL", raising=False)
    if setting:
        monkeypatch.setenv("OPERON_BROWSER_MODEL", setting)
    asked = []

    class Factory:
        def __init__(self, model, effort):
            asked.append(model)

        def __call__(self, sample):
            return FakeBackend(sample, type("Usage", (), {"estimated_cost_usd": 0.01})())

    monkeypatch.setattr(grounding, "BackendFactory", Factory)
    samples = [Sample("a", "pro", "30,30", "a.png", (10, 10, 50, 50), "text", "app")]
    args = grounding.build_parser().parse_args(["--set", "pro", "--out-dir", str(tmp_path / "out"), *argv])

    assert await grounding.run(args, dataset=FakeDataset(samples)) == 0

    (saved,) = (tmp_path / "out").glob("grounding-*.json")
    assert asked == [model] and json.loads(saved.read_text())["model"] == model


@pytest.mark.parametrize("flags", [[], ["--json"]])
@pytest.mark.parametrize(("asks", "cap", "code"), [
    (["boom", "boom"], "0", 1),
    (["boom", "30,30"], "0", 0),
    ([], "0", 1),
])
async def test_kan_515_a_run_in_which_every_sample_errored_fails(tmp_path, monkeypatch, capsys, flags, asks, cap,
                                                               code) -> None:
    monkeypatch.chdir(tmp_path)
    usage = type("Usage", (), {"estimated_cost_usd": 0.01})()
    samples = [Sample(f"s{i}", "pro", ask, "x.png", (10, 10, 50, 50), "text", "app") for i, ask in enumerate(asks)]
    args = grounding.build_parser().parse_args(
        ["--set", "pro", "--out-dir", str(tmp_path / "out"), "--max-cost-usd", cap, *flags])

    got = await grounding.run(args, make_backend=lambda s: FakeBackend(s, usage), dataset=FakeDataset(samples))

    assert got == code
    (saved,) = (tmp_path / "out").glob("grounding-*.json")
    out, err = capsys.readouterr()
    assert ("::error::" in err) is (code == 1) and "::error::" not in out
    if flags:
        assert json.loads(out) == json.loads(saved.read_text(encoding="utf-8"))


async def test_kan_515_no_score_wins_over_the_budget_exit_code(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    samples = [Sample(f"s{i}", "pro", "boom", "x.png", (10, 10, 50, 50), "text", "app") for i in range(2)]

    async def stopped_at_the_cap(*a, **k):
        results, _ = await real(*a, **k)
        return results, {"limit_usd": 1.0, "spent_usd": 1.0, "tasks_planned": 2, "tasks_run": 2}

    real = grounding.run_samples
    monkeypatch.setattr(grounding, "run_samples", stopped_at_the_cap)
    args = grounding.build_parser().parse_args(["--set", "pro", "--out-dir", str(tmp_path / "out")])
    assert await grounding.run(args, make_backend=lambda s: FakeBackend(s, None), dataset=FakeDataset(samples)) == 1


async def test_kan_543_a_killed_grounding_run_leaves_its_spend_and_no_score(tmp_path, monkeypatch) -> None:
    """The report is saved every SAVE_EVERY samples; a kill leaves the last one, which is imported for its cost only."""
    from evals.dashboard import prepare

    monkeypatch.chdir(tmp_path)
    usage = type("Usage", (), {"estimated_cost_usd": 0.01, "input_tokens": 100, "output_tokens": 5,
                               "thoughts_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0})()
    samples = [Sample(f"s{i}", "v2-web", "30,30", "a.png", (10, 10, 50, 50), "text", "web") for i in range(25)]
    args = grounding.build_parser().parse_args(["--per-set", "25", "--out-dir", str(tmp_path / "out"), "--set", "v2-web",
                                                "--concurrency", "1"])
    saved: list[dict] = []

    class Killed(BaseException):
        pass

    def backend(sample):
        [path] = (tmp_path / "out").glob("grounding-*.json")
        saved.append(json.loads(path.read_text(encoding="utf-8")))
        if len(saved) == 24:
            raise Killed  # nothing after this writes the report, as with a SIGKILL
        return FakeBackend(sample, usage)

    with pytest.raises(Killed):
        await grounding.run(args, make_backend=backend, dataset=FakeDataset(samples))

    assert (saved[0]["complete"], saved[0]["samples_planned"], saved[0]["samples"]) == (False, 25, [])
    last = saved[-1]
    assert last["complete"] is False and len(last["samples"]) == 20 and last["summary"]["cost_usd"] == 0.2
    stored = prepare(last, {})
    assert stored["config"]["flagged"] == "incomplete: the run ended after 20 of 25 samples"
    assert stored["summary"]["success_rate"] is None and stored["summary"]["incomplete"] is True
    assert stored["summary"]["cost_usd"] == 0.2


class CallingBackend(FakeBackend):
    """A ``FakeBackend`` whose answer is one recorded model call, as the real client records it."""

    async def choose_action(self, state, perception):
        ModelCallAttempt("gemini", "gemini-3.5-flash-lite", 1).record("ok")
        return await super().choose_action(state, perception)


async def test_kan_544_the_report_counts_the_model_calls_and_the_dashboard_keeps_them(tmp_path, monkeypatch) -> None:
    from evals.dashboard import prepare

    monkeypatch.chdir(tmp_path)
    samples = [Sample(f"s{i}", "pro", "30,30", "x.png", (10, 10, 50, 50), "text", "app") for i in range(3)]
    args = grounding.build_parser().parse_args(["--set", "pro", "--out-dir", str(tmp_path / "out")])

    await grounding.run(args, make_backend=lambda s: CallingBackend(s, None), dataset=FakeDataset(samples))

    (path,) = (tmp_path / "out").glob("grounding-*.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    timing = report["timing"]
    assert (timing["model_calls"], timing["retries"], timing["timeouts"], timing["error_at"]) == (3, 0, 0, None)
    assert timing["finished_at"] == report["finished_at"] is not None and timing["started_at"]
    report["timing"]["note"] = "sample text"
    assert prepare(report, {})["summary"]["timing"] == {k: v for k, v in timing.items() if k != "note"}


@pytest.mark.parametrize("crash", [KeyboardInterrupt, asyncio.CancelledError, MemoryError])
async def test_kan_544_a_crashed_or_cancelled_run_says_when_it_ended(tmp_path, monkeypatch, crash) -> None:
    monkeypatch.chdir(tmp_path)
    args = grounding.build_parser().parse_args(["--set", "pro", "--out-dir", str(tmp_path / "out")])
    samples = [Sample("s", "pro", "30,30", "x.png", (10, 10, 50, 50), "text", "app")]

    async def crashed(*a, **k):
        raise crash

    monkeypatch.setattr(grounding, "run_samples", crashed)
    with pytest.raises(crash):
        await grounding.run(args, make_backend=lambda s: FakeBackend(s, None), dataset=FakeDataset(samples))

    (path,) = (tmp_path / "out").glob("grounding-*.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["complete"] is False and report["finished_at"] and report["timing"]["error_at"]


async def test_kan_544_operon_warnings_still_reach_stderr_in_a_script_without_logging(tmp_path, monkeypatch,
                                                                                    capsys) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(logging.getLogger(), "handlers", [])  # as the script has it; put back after the test
    args = grounding.build_parser().parse_args(["--set", "pro", "--out-dir", str(tmp_path / "out")])
    samples = [Sample("s", "pro", "30,30", "x.png", (10, 10, 50, 50), "text", "app")]

    class Logging(FakeBackend):
        async def choose_action(self, state, perception):
            logging.getLogger("operon.clients.test").warning("made-up warning")
            logging.getLogger("operon.clients.test").error("made-up error")
            return await super().choose_action(state, perception)

    await grounding.run(args, make_backend=lambda s: Logging(s, None), dataset=FakeDataset(samples))

    err = capsys.readouterr().err
    assert "made-up warning" in err and "made-up error" in err


async def test_kan_544_the_call_file_is_in_no_sample_folder(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    args = grounding.build_parser().parse_args(["--set", "pro", "--out-dir", str(tmp_path / "out"), "--keep"])
    samples = [Sample("calls", "pro", "30,30", "x.png", (10, 10, 50, 50), "text", "app")]  # an id from the dataset

    await grounding.run(args, make_backend=lambda s: CallingBackend(s, None), dataset=FakeDataset(samples))

    (kept,) = (tmp_path / ".var" / "grounding").iterdir()
    assert [p.name for p in (kept / "calls").iterdir()] == ["screen.png"]
    assert (kept / "model_calls.jsonl").is_file()


@pytest.mark.parametrize(("argv", "setting"), [(["--model", "no-such-model"], None), ([], "no-such-model")])
async def test_kan_513_a_model_with_no_price_is_refused_before_anything_runs(tmp_path, monkeypatch, argv,
                                                                             setting) -> None:
    from operon.clients import gemini_computer_use

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPERON_BROWSER_MODEL", raising=False)
    if setting:
        monkeypatch.setenv("OPERON_BROWSER_MODEL", setting)

    def never(*args, **kwargs):
        raise AssertionError("no model client may be built")

    monkeypatch.setattr(gemini_computer_use, "GeminiComputerUseHttpClient", never)
    samples = [Sample("a", "pro", "30,30", "a.png", (10, 10, 50, 50), "text", "app")]
    args = grounding.build_parser().parse_args(["--set", "pro", "--out-dir", str(tmp_path / "out"), *argv])

    with pytest.raises(SystemExit, match=r"'no-such-model'.*Nothing ran\.$"):
        await grounding.run(args, dataset=FakeDataset(samples))

    assert list(tmp_path.iterdir()) == []


async def test_kan_513_listing_needs_no_price(tmp_path, capsys) -> None:
    samples = [Sample("a", "pro", "30,30", "a.png", (10, 10, 50, 50), "text", "app")]
    args = grounding.build_parser().parse_args(["--set", "pro", "--model", "no-such-model", "--list"])

    assert await grounding.run(args, dataset=FakeDataset(samples)) == 0
    assert "30,30" in capsys.readouterr().out


@pytest.mark.parametrize("model", ["gemini-3.5-flash-lite", "gemini-3.5-flash", " Gemini-3.6-Flash "])
def test_kan_513_priced_models_and_their_old_names_are_accepted(model) -> None:
    from evals.bench_runner import current_gemini_model

    grounding.BackendFactory(current_gemini_model(model), None)


OSWORLD_G = json.loads((Path(__file__).parents[1] / "fixtures" / "osworld_g.json").read_text(encoding="utf-8"))
BOX, WIDE_BOX, OCTAGON, STAR, REFUSAL = (row["id"] for row in OSWORLD_G["rows"])


def _osworld() -> dict[str, Sample]:
    return {s.id: s for s in osworld_g_samples(OSWORLD_G["rows"], OSWORLD_G["classified"])}


def _decision(action: AgentAction, **fields) -> PolicyDecision:
    return PolicyDecision(action=action, rationale="r", confidence=0.5, **{"active_subgoal": "g", **fields})


def _click(x: int, y: int) -> PolicyDecision:
    return _decision(AgentAction(action_type=ActionType.CLICK, x=x, y=y))


def test_osworld_g_rows_become_samples() -> None:
    samples = _osworld()

    box = samples[BOX]
    assert box.bbox == pytest.approx((1422.9, 326.4, 1449.58, 354.8))
    assert (box.set, box.shape, box.data_type, box.source, box.image) == (
        "osworld-g", "bbox", "target", "osworld", "0FOB4CLBT2.png")
    assert box.categories == ("text_matching", "element_recognition") and box.polygon == ()
    star = samples[STAR]
    assert star.bbox == (1164.62, 236.3, 1179.1, 249.16) and len(star.polygon) == 20 and star.shape == "polygon"
    refusal = samples[REFUSAL]
    assert (refusal.shape, refusal.data_type, refusal.bbox) == ("refusal", "refusal", (0, 0, 0, 0))
    assert refusal.categories == ("text_matching", "layout_understanding", "refusal")


@pytest.mark.parametrize(("change", "message"), [
    ({"id": "../x"}, "id is not a plain name"),
    ({"id": ".hidden"}, "id is not a plain name"),
    ({"id": "a/b"}, "id is not a plain name"),
    ({"id": "a\n"}, "id is not a plain name"),
    ({"image_path": "../a.png"}, "plain .png name"),
    ({"image_path": "a/b.png"}, "plain .png name"),
    ({"image_path": "a.png?x=1"}, "plain .png name"),
    ({"image_path": "a.jpg"}, "plain .png name"),
    ({"box_type": "circle"}, "unknown box_type"),
    ({"box_coordinates": [1, 2, 3]}, "4 numbers"),
    ({"box_coordinates": [1, 2, 3, "4"]}, "list of numbers"),
    ({"box_type": "polygon", "box_coordinates": [1, 2, 3, 4, 5, 6, 7]}, "polygon needs"),
    ({"box_type": "polygon", "box_coordinates": [1, 2, 3, 4]}, "polygon needs"),
])
def test_bad_osworld_g_rows_are_refused_by_name(change, message) -> None:
    row = {**OSWORLD_G["rows"][0], **change}
    with pytest.raises(ValueError, match=message) as err:
        osworld_g_samples([row], {})
    assert repr(row["id"]) in str(err.value)


def test_score_sample_boxes_and_polygons() -> None:
    samples = _osworld()
    box = samples[BOX]  # x 1422.9 to 1449.58, y 326.4 to 354.8
    for x, y in [(1423, 327), (1449, 354), (1422, 340), (1450, 340), (1430, 355)]:
        assert score_sample(box, _click(x, y)) == score((x, y), box.bbox)
    assert score_sample(box, _click(1449, 354))[0] == "hit" and score_sample(box, _click(1450, 340))[0] == "miss"
    edged = Sample("e", "pro", "i", "e.png", (10, 10, 50, 50), "text", "app")
    assert score_sample(edged, _click(10, 50))[0] == "hit"

    star = samples[STAR]
    assert score_sample(star, _click(1172, 243))[0] == "hit"
    outcome, distance = score_sample(star, _click(1166, 248))  # in the bounding box, between two points of the star
    assert (outcome, distance) == ("miss", score((1166, 248), star.bbox)[1]) and score((1166, 248), star.bbox)[0] == "hit"
    assert score_sample(samples[OCTAGON], _click(1203, 360))[0] == "hit"
    assert score_sample(star, _decision(AgentAction(action_type=ActionType.WAIT, wait_ms=100))) == ("no_click", None)


WAIT = AgentAction(action_type=ActionType.WAIT, wait_ms=1000)
STOP = AgentAction(action_type=ActionType.STOP)
ASK = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="which one?", tool="ask_user")
HELD = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="sure?")  # a call Gemini wants confirmed
WAIT_CALL = {"call_intents": ("",), "active_subgoal": "wait seconds=1"}


@pytest.mark.parametrize(("action", "fields", "outcome"), [
    (STOP, {}, "hit"),
    (ASK, {}, "hit"),
    (ASK, {"cut_off": True}, "no_click"),
    (HELD, {"call_intents": ("",), "active_subgoal": "click_at x=500 y=500"}, "no_click"),
    (AgentAction(action_type=ActionType.BATCH, actions=[WAIT, WAIT]),
     {"call_intents": ("", ""), "active_subgoal": "wait seconds=1; wait_5_seconds"}, "hit"),
    (AgentAction(action_type=ActionType.BATCH, actions=[WAIT, WAIT]),
     {"call_intents": ("", ""), "active_subgoal": "wait seconds=1; take_screenshot"}, "no_click"),
    (WAIT, WAIT_CALL, "hit"),
    (WAIT, {"call_intents": ("",), "active_subgoal": "wait_5_seconds"}, "hit"),
    (WAIT, {**WAIT_CALL, "cut_off": True}, "no_click"),
    (WAIT, {}, "no_click"),  # words only, or a malformed finish
    (WAIT, {"call_intents": ("",), "active_subgoal": "take_screenshot"}, "no_click"),
    (AgentAction(action_type=ActionType.TYPE, text="a"), {"call_intents": ("",)}, "no_click"),
    (AgentAction(action_type=ActionType.PRESS_KEY, key="Enter"), {"call_intents": ("",)}, "no_click"),
])
def test_score_sample_refusals(action, fields, outcome) -> None:
    refusal = _osworld()[REFUSAL]
    assert score_sample(refusal, _decision(action, **fields)) == (outcome, None)
    assert score_sample(refusal, _click(1, 1)) == ("miss", None)


def _gemini(*parts: dict, finish: str = "STOP") -> dict:
    return {"candidates": [{"content": {"role": "model", "parts": list(parts)}, "finishReason": finish}]}


def _call(name: str, **args) -> dict:
    return {"functionCall": {"name": name, "args": args}}


CONFIRM = {"decision": "require_confirmation", "explanation": "sure?"}


async def _refusal_through_the_real_backend(reply: dict, tmp_path, sample_id: str = REFUSAL):
    """The HTTP reply is scripted; the client and backend are the real ones, so a change to their fields shows here."""
    from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
    from operon.clients.gemini_computer_use import GeminiComputerUseHttpClient
    from operon.core.paths import prompts_dir

    client = GeminiComputerUseHttpClient(
        api_key="test-key", model="gemini-3.5-flash-lite",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply)))
    backend = BrowserComputerUseBackend(client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")

    return await grounding.run_sample(_osworld()[sample_id], _png(), lambda s: backend, tmp_path)


@pytest.mark.parametrize(("reply", "outcome"), [
    (_gemini(_call("wait", seconds=2)), "hit"),
    (_gemini(_call("wait_5_seconds")), "hit"),
    (_gemini(_call("give_up", reason="not on the screen")), "hit"),
    (_gemini(_call("take_screenshot")), "no_click"),
    (_gemini({"text": "That element is not on the screen."}), "no_click"),
    (_gemini(_call("wait", seconds=2), finish="MAX_TOKENS"), "no_click"),
    (_gemini({"text": "I cannot"}, finish="MAX_TOKENS"), "no_click"),
    (_gemini({"text": ""}, finish="MALFORMED_FUNCTION_CALL"), "no_click"),
    (_gemini(_call("click_at", x=500, y=500)), "miss"),
    (_gemini(_call("click_at", x=500, y=500, safety_decision=CONFIRM)), "no_click"),
    (_gemini(_call("wait", seconds=2, safety_decision=CONFIRM)), "no_click"),
    (_gemini(_call("wait", seconds=2), _call("wait_5_seconds")), "hit"),
    (_gemini(_call("wait", seconds=2), _call("take_screenshot")), "no_click"),
    (_gemini(_call("wait", seconds=2), _call("press_key", key="Enter")), "no_click"),
    (_gemini(_call("wait", seconds=2), _call("click_at", x=500, y=500)), "miss"),
    (_gemini(_call("click_at", x=500, y=500), _call("give_up", reason="gone")), "hit"),
    (_gemini(_call("give_up", reason="gone"), _call("click_at", x=500, y=500)), "hit"),
    (_gemini(_call("click_at", x=500, y=500, safety_decision=CONFIRM), _call("give_up", reason="gone")), "hit"),
    (_gemini(_call("click_at", x=500, y=500), _call("give_up", reason="gone"), finish="MAX_TOKENS"), "no_click"),
    (_gemini(_call("click_at", x=500, y=500, safety_decision=CONFIRM), _call("wait", seconds=2)), "no_click"),
    (_gemini(_call("scroll_at", x=5, y=5, direction="down", magnitude=100)), "miss"),
])
async def test_a_refusal_through_the_real_backend(tmp_path, reply, outcome) -> None:
    result = await _refusal_through_the_real_backend(reply, tmp_path)

    assert result.outcome == outcome, result.detail


@pytest.mark.parametrize("before", [(), (_call("click_at", x=500, y=500),)], ids=["alone", "after a click"])
@pytest.mark.parametrize(("setting", "outcome"), [("on", "hit"), ("off", "error")])
async def test_a_refusal_asked_through_the_real_backend(tmp_path, monkeypatch, setting, outcome, before) -> None:
    monkeypatch.setenv("OPERON_ASK_USER", setting)  # off: there is no such call, so the reply cannot be handled

    reply = _gemini(*before, _call("ask_user", question="Which one?"))
    result = await _refusal_through_the_real_backend(reply, tmp_path)

    assert result.outcome == outcome, result.detail


async def test_a_click_dropped_by_give_up_is_no_click_on_a_target(tmp_path) -> None:
    reply = _gemini(_call("click_at", x=500, y=500), _call("give_up", reason="gone"))

    result = await _refusal_through_the_real_backend(reply, tmp_path, BOX)

    assert (result.outcome, result.x) == ("no_click", None), result.detail


def test_box_scoring_and_the_default_pick_match_the_season_hashed_functions() -> None:
    """season.py hashes only ``score``, ``first_point`` and ``select_samples``, not the functions run() now calls in
    their place; these keep a frozen season from drifting through them."""
    box = Sample("e", "pro", "i", "e.png", (10, 10, 50, 50), "text", "app")
    actions = [AgentAction(action_type=ActionType.CLICK, x=x, y=y)
               for x, y in [(30, 30), (10, 10), (50, 50), (9, 30), (51, 30), (30, 9), (30, 51), (0, 0)]]
    for action in [*actions, WAIT, STOP, ASK]:
        assert score_sample(box, _decision(action)) == score(first_point(action), box.bbox)

    pool = [Sample(f"{name}-{i}", name, "i", "a.png", (0, 0, 1, 1), ["text", "icon"][i % 3 == 0], "s", f"g{i % 4}")
            for name in grounding.SETS for i in range(30)]
    dataset, sets = FakeDataset(pool), list(grounding.SETS)
    for per_set in (1, 7, 100):
        assert grounding.pick_samples(dataset, sets, per_set) == grounding.select_samples(dataset, sets, per_set)


def _serve_osworld_g(asked: list[str]) -> httpx.Client:
    files = {"benchmark/OSWorld-G.json": json.dumps(OSWORLD_G["rows"]).encode(),
             "benchmark/classification_result.json": json.dumps(
                 {"classified": OSWORLD_G["classified"], "unclassified": []}).encode()}
    base = f"https://raw.githubusercontent.com/xlang-ai/OSWorld-G/{OSWORLD_G['commit']}/"

    def serve(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        asked.append(url)
        assert url.startswith(base)
        path = url.removeprefix(base)
        return httpx.Response(200, content=files[path] if path in files else _png())

    return httpx.Client(transport=httpx.MockTransport(serve))


def test_osworld_g_is_read_at_the_pinned_commit_and_cached(tmp_path) -> None:
    asked: list[str] = []
    dataset = grounding.GroundingDataset(tmp_path, _serve_osworld_g(asked))

    samples = dataset.samples("osworld-g")
    assert dataset.image(samples[0]) == _png()

    base = "https://raw.githubusercontent.com/xlang-ai/OSWorld-G/daa6bd8e0e629f0917ad2984df930bf0bd967540/benchmark/"
    assert asked == [base + "OSWorld-G.json", base + "classification_result.json", base + "images/0FOB4CLBT2.png"]
    assert OSWORLD_G["commit"] == grounding.OSWORLD_G_REVISION
    again = grounding.GroundingDataset(tmp_path, _serve_osworld_g(asked))
    assert again.samples("osworld-g") == samples and again.image(samples[0]) == _png() and len(asked) == 3
    assert (tmp_path / "OSWorld-G-daa6bd8e0e62" / "benchmark" / "images" / "0FOB4CLBT2.png").is_file()


async def test_samples_that_share_a_screenshot_all_get_it_when_fetched_at_once(tmp_path, monkeypatch) -> None:
    asked: list[str] = []
    dataset = grounding.GroundingDataset(tmp_path / "cache", _serve_osworld_g(asked))
    pair = [s for s in dataset.samples("osworld-g") if s.image == "0FOB4CLBT2.png"]
    assert [s.id for s in pair] == [BOX, WIDE_BOX]
    asked.clear()
    both_written, replace = threading.Barrier(2), Path.replace

    def replace_when_both_are_written(self, target):
        with contextlib.suppress(threading.BrokenBarrierError):  # only one writer: go on after a second
            both_written.wait(timeout=1)
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", replace_when_both_are_written)
    click = {"action": {"action_type": "click", "x": 1, "y": 1}}
    results, _ = await grounding.run_samples(pair, dataset, lambda s: ActingBackend(click), tmp_path / "work", concurrency=2)

    assert [r.id for r in results] == [BOX, WIDE_BOX]
    assert len(asked) == 1  # the second sample waits for the first one's download


def test_different_screenshots_are_still_fetched_at_the_same_time(tmp_path) -> None:
    both_asked = threading.Barrier(2)

    def serve(request: httpx.Request) -> httpx.Response:
        both_asked.wait(timeout=10)  # breaks, and so fails, when one fetch waits for the other
        return httpx.Response(200, content=_png())

    dataset = grounding.GroundingDataset(tmp_path, httpx.Client(transport=httpx.MockTransport(serve)))
    samples = [Sample(name, "osworld-g", "i", f"{name}.png", (0, 0, 1, 1), "target", "osworld") for name in ("a", "b")]
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(dataset.image, samples)) == [_png(), _png()]


def test_osworld_g_is_one_pick_over_the_whole_set_and_only_when_named() -> None:
    pool = [Sample(f"o{i}", "osworld-g", "i", "a.png", (0, 0, 1, 1), "refusal" if i < 2 else "target", "osworld")
            for i in range(20)]
    asked: list[str] = []

    class Recording(FakeDataset):
        def samples(self, set_name):
            asked.append(set_name)
            return super().samples(set_name)

    dataset = Recording([*pool, _sample(1)])
    picked = grounding.pick_samples(dataset, ["osworld-g", "pro"], 10)
    assert picked == [*stratified(pool, 10, lambda s: ""), _sample(1)]
    assert [s.data_type for s in picked[:10]].count("refusal") < 5

    assert grounding.SETS == ("v2-desktop", "v2-web", "pro")
    assert grounding.ALL_SETS == (*grounding.SETS, "osworld-g")
    asked.clear()
    args = grounding.build_parser().parse_args(["--list"])
    assert asyncio.run(grounding.run(args, dataset=dataset)) == 0
    assert asked == list(grounding.SETS)


class ActingBackend(FakeBackend):
    """Clicks, types or waits by the sample, whatever its instruction says."""

    def __init__(self, reply: dict) -> None:
        self.reply = reply

    async def perceive(self, screenshot, state):
        return None

    async def choose_action(self, state, perception):
        return PolicyDecision.model_validate({"rationale": "r", "confidence": 0.5, "active_subgoal": "g", **self.reply})

    def latest_debug_artifacts(self):
        return None


async def test_an_osworld_g_run_reports_types_and_categories(tmp_path, monkeypatch, capsys) -> None:
    from evals.dashboard import grounding_as_run

    monkeypatch.chdir(tmp_path)
    actions = {
        BOX: {"action": {"action_type": "click", "x": 1430, "y": 340}},
        WIDE_BOX: {"action": {"action_type": "click", "x": 5, "y": 5}},
        OCTAGON: {"action": {"action_type": "click", "x": 1203, "y": 360}},
        STAR: {"action": {"action_type": "click", "x": 1166, "y": 248}},
        REFUSAL: {"action": {"action_type": "wait", "wait_ms": 1000}, **WAIT_CALL},
    }
    dataset = grounding.GroundingDataset(tmp_path / "cache", _serve_osworld_g([]))
    args = grounding.build_parser().parse_args(["--set", "osworld-g", "--out-dir", str(tmp_path / "out")])

    assert await grounding.run(args, make_backend=lambda s: ActingBackend(actions[s.id]), dataset=dataset) == 0

    (saved,) = (tmp_path / "out").glob("grounding-*.json")
    report = json.loads(saved.read_text(encoding="utf-8"))
    assert {s["id"]: s["outcome"] for s in report["samples"]} == {
        BOX: "hit", WIDE_BOX: "miss", OCTAGON: "hit", STAR: "miss", REFUSAL: "hit"}
    by_id = {s["id"]: s for s in report["samples"]}
    assert by_id[STAR]["shape"] == "polygon" and len(by_id[STAR]["polygon"]) == 20
    assert by_id[REFUSAL]["categories"] == ["text_matching", "layout_understanding", "refusal"]
    by_set = report["summary"]["by_set"]["osworld-g"]
    assert {k: (v["hit"], v["samples"]) for k, v in by_set["by_type"].items()} == {"refusal": (1, 1), "target": (2, 4)}
    assert {k: (v["hit"], v["samples"]) for k, v in by_set["by_category"].items()} == {
        "element_recognition": (2, 3), "layout_understanding": (2, 3), "refusal": (1, 1), "text_matching": (3, 4)}
    assert report["datasets"]["xlang-ai/OSWorld-G"] == grounding.OSWORLD_G_REVISION
    out = capsys.readouterr().out
    assert "osworld-g    layout_understanding" in out
    assert len([line for line in out.splitlines() if line.split()[:2] == ["osworld-g", "refusal"]]) == 1  # the type row
    assert grounding_as_run(report)["summary"]["grounding"]["by_set"] == report["summary"]["by_set"]


async def test_a_screenspot_run_has_no_categories_and_no_osworld_g(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    samples = [Sample("a", "pro", "30,30", "a.png", (10, 10, 50, 50), "text", "app")]
    args = grounding.build_parser().parse_args(["--set", "pro", "--out-dir", str(tmp_path / "out")])

    assert await grounding.run(args, make_backend=lambda s: FakeBackend(s, None), dataset=FakeDataset(samples)) == 0

    (saved,) = (tmp_path / "out").glob("grounding-*.json")
    report = json.loads(saved.read_text(encoding="utf-8"))
    assert "by_category" not in report["summary"]["by_set"]["pro"]
    assert set(report["datasets"]) == {grounding.V2_REPO, grounding.PRO_REPO}
    assert f"{'set':12} {'type':6} " in capsys.readouterr().out  # the columns as before


@pytest.mark.parametrize("flags", [(), ("--json",)])
async def test_kan_685_a_grounding_report_that_cannot_be_saved_is_printed(tmp_path, monkeypatch, capsys, flags) -> None:
    monkeypatch.chdir(tmp_path)
    usage = type("Usage", (), {"estimated_cost_usd": 0.01})()
    samples = [Sample("a", "pro", "30,30", "a.png", (10, 10, 50, 50), "text", "app")]
    args = grounding.build_parser().parse_args(["--set", "pro", "--out-dir", str(tmp_path / "out"), *flags])
    real = Path.write_text

    def full_disk(self, text, *args_, **kwargs):
        if '"complete": true' in text:
            real(self, text[: len(text) // 2], *args_, **kwargs)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, text, *args_, **kwargs)

    monkeypatch.setattr(Path, "write_text", full_disk)
    with pytest.raises(OSError, match="No space"):
        await grounding.run(args, make_backend=lambda s: FakeBackend(s, usage), dataset=FakeDataset(samples))
    seen = capsys.readouterr()
    assert "::error::the report could not be saved" in seen.err
    if flags:
        assert json.loads(seen.out)["summary"]["cost_usd"] == 0.01
    else:
        assert grounding.format_report(grounding.summarize([])).splitlines()[0] in seen.out
        assert "$0.01" in seen.out
    assert not list((tmp_path / "out").glob(".*.tmp"))


# ---------- KAN-679: a busy download server and saved copies ----------

_OSG = f"OSWorld-G-{grounding.OSWORLD_G_REVISION[:12]}/benchmark"


def _small_osworld_g() -> dict[str, bytes]:
    """A made-up two-sample OSWorld-G: cache name -> file."""
    rows = [{"id": i, "image_path": f"{i}.png", "instruction": "x", "box_type": "bbox", "box_coordinates": [1, 1, 5, 5]}
            for i in ("a", "b")]
    return {
        f"{_OSG}/OSWorld-G.json": json.dumps(rows).encode(),
        f"{_OSG}/classification_result.json": json.dumps({"classified": {}}).encode(),
        f"{_OSG}/images/a.png": _png(),
        f"{_OSG}/images/b.png": _png(20, 10),
    }


def _pin(tmp_path: Path, monkeypatch, files: dict[str, bytes]) -> None:
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({name: hashlib.sha256(data).hexdigest() for name, data in files.items()}))
    monkeypatch.setattr(grounding, "PINS_FILE", pins)
    monkeypatch.setattr(grounding, "RETRY_WAITS", (0, 0, 0))


def _folder(root: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    return root


class _Server:
    """Serves ``files`` by the end of the URL, after ``busy`` first answers of ``status`` (None: always)."""

    def __init__(self, files: dict[str, bytes], busy: int | None = 0, status: int = 503) -> None:
        self.files, self.busy, self.status, self.urls = files, busy, status, []

    def client(self) -> httpx.Client:
        def serve(request: httpx.Request) -> httpx.Response:
            self.urls.append(str(request.url))
            if self.busy is None or len(self.urls) <= self.busy:
                return httpx.Response(self.status)
            path = str(request.url).split(f"{grounding.OSWORLD_G_REVISION}/")[1]
            return httpx.Response(200, content=self.files[f"{_OSG.split('/')[0]}/{path}"])

        return httpx.Client(transport=httpx.MockTransport(serve))


def _load_all(dataset) -> list[bytes]:
    return [dataset.image(s) for s in grounding.pick_samples(dataset, ["osworld-g"], 2)]


def test_a_busy_server_is_asked_again(tmp_path, monkeypatch) -> None:
    files = _small_osworld_g()
    _pin(tmp_path, monkeypatch, files)
    server = _Server(files, busy=2)

    assert len(_load_all(grounding.GroundingDataset(tmp_path / "cache", server.client()))) == 2
    assert len(server.urls) == len(files) + 2


def test_a_dropped_connection_is_asked_again_and_a_bad_certificate_is_not(tmp_path, monkeypatch) -> None:
    _pin(tmp_path, monkeypatch, {})
    calls = []

    def serve(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/cert":
            raise httpx.ConnectError("bad certificate") from ssl.SSLCertVerificationError("self signed")
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, content=b"ok")

    dataset = grounding.GroundingDataset(tmp_path, httpx.Client(transport=httpx.MockTransport(serve)))

    assert dataset._get("https://example.test/file") == b"ok" and len(calls) == 2
    with pytest.raises(httpx.ConnectError):
        dataset._get("https://example.test/cert")
    assert calls.count("/cert") == 1


def test_no_retry_starts_after_the_limit_of_an_outage(tmp_path, monkeypatch) -> None:
    _pin(tmp_path, monkeypatch, {})
    monkeypatch.setattr(grounding, "RETRY_LIMIT_S", 0)
    server = _Server({}, busy=None, status=429)

    with pytest.raises(httpx.HTTPStatusError):
        grounding.GroundingDataset(tmp_path, server.client())._get("https://example.test/file")
    assert len(server.urls) == 1


@pytest.mark.parametrize("status", [404, 403])
def test_a_missing_or_refused_file_is_not_asked_again(tmp_path, monkeypatch, status: int) -> None:
    _pin(tmp_path, monkeypatch, {})
    server = _Server({}, busy=None, status=status)

    with pytest.raises(httpx.HTTPStatusError):
        grounding.GroundingDataset(tmp_path, server.client())._get("https://example.test/file")
    assert len(server.urls) == 1


def test_saved_copies_carry_a_run_while_the_server_is_down(tmp_path, monkeypatch) -> None:
    files = _small_osworld_g()
    _pin(tmp_path, monkeypatch, files)
    server = _Server(files, busy=None)
    dataset = grounding.GroundingDataset(tmp_path / "cache", server.client(), saved_dir=_folder(tmp_path / "saved", files))

    assert sorted(_load_all(dataset)) == sorted([files[f"{_OSG}/images/a.png"], files[f"{_OSG}/images/b.png"]])
    assert server.urls == []


def test_saved_v2_images_send_no_request_for_the_zip(tmp_path, monkeypatch) -> None:
    name = f"ScreenSpot-v2-{grounding.V2_REVISION[:12]}/images/a.png"
    _pin(tmp_path, monkeypatch, {name: b"saved"})
    server = _Server({}, busy=None)
    dataset = grounding.GroundingDataset(tmp_path / "cache", server.client(),
                                         saved_dir=_folder(tmp_path / "saved", {name: b"saved"}))

    sample = Sample("v2", "v2-web", "x", "a.png", (0, 0, 1, 1), "text", "web")

    assert dataset.image(sample) == b"saved" and server.urls == []


def test_a_changed_saved_copy_is_downloaded_instead(tmp_path, monkeypatch) -> None:
    files = _small_osworld_g()
    _pin(tmp_path, monkeypatch, files)
    server = _Server(files)
    changed = f"{_OSG}/images/a.png"
    saved = _folder(tmp_path / "saved", {**files, changed: b"changed"})
    dataset = grounding.GroundingDataset(tmp_path / "cache", server.client(), saved_dir=saved)

    assert files[changed] in _load_all(dataset)
    assert [url.rsplit("/", 1)[1] for url in server.urls] == ["a.png"]


def test_a_file_without_a_pin_is_never_taken_from_the_saved_folder(tmp_path, monkeypatch) -> None:
    files = _small_osworld_g()
    unpinned = f"{_OSG}/images/a.png"
    _pin(tmp_path, monkeypatch, {name: data for name, data in files.items() if name != unpinned})
    server = _Server(files)
    saved = _folder(tmp_path / "saved", {**files, unpinned: b"planted"})
    dataset = grounding.GroundingDataset(tmp_path / "cache", server.client(), saved_dir=saved)

    assert b"planted" not in _load_all(dataset)
    assert [url.rsplit("/", 1)[1] for url in server.urls] == ["a.png"]


def _fetch_only(tmp_path: Path, monkeypatch, server: _Server) -> int:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(grounding.httpx, "Client", lambda client=server.client(), **_: client)
    args = grounding.build_parser().parse_args(
        ["--fetch-only", "--saved-dir", str(tmp_path / "store"), "--cache-dir", str(tmp_path / "cache"),
         "--set", "osworld-g"])

    def no_model(sample):
        raise AssertionError("--fetch-only calls no model")

    return asyncio.run(grounding.run(args, make_backend=no_model))


def test_fetch_only_stores_the_pinned_files_from_the_env_folder_and_the_server(tmp_path, monkeypatch, capsys) -> None:
    files = _small_osworld_g()
    unpinned = f"{_OSG}/images/b.png"
    pinned = {name: data for name, data in files.items() if name != unpinned}
    _pin(tmp_path, monkeypatch, pinned)
    downloaded = f"{_OSG}/images/a.png"
    saved = _folder(tmp_path / "saved", {name: data for name, data in pinned.items() if name != downloaded})
    monkeypatch.setenv("OPERON_GROUNDING_SAVED", str(saved))
    server = _Server(files)

    assert _fetch_only(tmp_path, monkeypatch, server) == 0

    store = tmp_path / "store"
    assert {p.relative_to(store).as_posix(): p.read_bytes() for p in store.rglob("*") if p.is_file()} == pinned
    assert [url.rsplit("/", 1)[1] for url in server.urls] == ["a.png"]
    assert "1 skipped without a pin, 0 failed" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [b"not the pinned file", None], ids=["mismatch", "gone"])
def test_fetch_only_fails_on_a_bad_download_after_getting_the_rest(tmp_path, monkeypatch, capsys, bad) -> None:
    files = _small_osworld_g()
    _pin(tmp_path, monkeypatch, files)
    wrong = f"{_OSG}/images/a.png"
    served = {name: data for name, data in files.items() if name != wrong}
    server = _Server(served if bad is None else {**served, wrong: bad})
    if bad is None:  # a 404 for that file
        monkeypatch.delenv("OPERON_GROUNDING_SAVED", raising=False)
        client = server.client

        def missing() -> httpx.Client:
            real = client()
            return httpx.Client(transport=httpx.MockTransport(
                lambda r: httpx.Response(404) if r.url.path.endswith("/a.png") else real.send(r)))

        server.client = missing

    assert _fetch_only(tmp_path, monkeypatch, server) == 1

    assert not (tmp_path / "store" / wrong).exists()
    assert (tmp_path / "store" / f"{_OSG}/images/b.png").read_bytes() == files[f"{_OSG}/images/b.png"]
    assert "a.png" in capsys.readouterr().err


def test_the_pins_name_every_annotation_file_so_the_listing_is_never_asked_for(tmp_path) -> None:
    # KAN-679: the listing comes from an API. 26 files at PRO_REVISION (listed there on 2027-01-01).
    def serve(request: httpx.Request) -> httpx.Response:
        raise AssertionError(request.url)

    dataset = grounding.GroundingDataset(tmp_path, httpx.Client(transport=httpx.MockTransport(serve)))
    listing = json.loads(dataset._cached(grounding.PRO_INDEX, lambda: pytest.fail("asked")))
    assert len(listing) == 26 and all(e["type"] == "file" and e["path"].startswith("annotations/") for e in listing)
