"""Offline checks for the grounding eval: sampling, scoring and the run loop (no network, no model)."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import zipfile

import httpx
import pytest
from PIL import Image

from evals import grounding
from evals.grounding import (
    Sample,
    first_point,
    pro_samples,
    score,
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
