"""KAN-527: the free speed trial of a small open model. No network, Docker or model here."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from evals import open_model_speed as speed

MODEL = "qwen3-vl-2b"
SMALL, NORMAL = list(speed.SIZES)


class Reply(io.BytesIO):
    status = 200

    def __init__(self, data: bytes, length: int | None = None) -> None:
        super().__init__(data)
        self.headers = {} if length is None else {"Content-Length": str(length)}


def test_download_refuses_a_wrong_checksum_and_retries_a_dropped_one(tmp_path: Path) -> None:
    data = b"weights"
    good = hashlib.sha256(data).hexdigest()
    target = tmp_path / "m.gguf"
    with pytest.raises(speed.CannotMeasure, match="refusing"):
        speed.download("u", target, len(data), "0" * 64, opener=lambda *a, **k: Reply(data))
    assert not target.exists()

    replies = [Reply(data[:3], length=len(data)), Reply(data, length=len(data))]
    speed.download("u", target, len(data), good, opener=lambda *a, **k: replies.pop(0), sleep=lambda s: None)
    assert target.read_bytes() == data and not replies

    def down(*args: Any, **kwargs: Any) -> Reply:
        raise OSError("reset")

    with pytest.raises(speed.CannotMeasure, match="reset"):
        speed.download("u", target, None, None, opener=down, sleep=lambda s: None)


class Docker:
    """A fake ``subprocess.run``: records the commands and answers inspect from ``state``."""

    def __init__(self, folder: Path | None = None) -> None:
        self.commands: list[list[str]] = []
        self.state = {"Running": True, "ExitCode": 0, "OOMKilled": False}
        self.folder = folder

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.commands.append(command)
        out = ""
        if command[1] == "inspect":
            out = json.dumps(self.state)
        elif command[1:3] == ["run", "-d"]:
            out = "abc123\n"
        elif "ls" in command:
            out = "llama-server\nllama-quantize\nconvert_hf_to_gguf.py\n"
        elif self.folder and command[1] == "run":
            written = command[-1] if "--outfile" in command else command[-3]
            (self.folder / Path(written).name).write_bytes(b"gguf")
        return subprocess.CompletedProcess(command, 0, out, "")


def test_docker_commands_pin_the_image_and_serve_on_loopback_only(tmp_path: Path) -> None:
    (tmp_path / "hf").mkdir()
    docker = Docker(tmp_path)
    speed.convert("gui-owl-1.5-2b", tmp_path, run=docker)
    assert all(speed.IMAGE in command for command in docker.commands)
    assert "@sha256:99b8384a4cea2d1e4b6621e8e79728e291878fb6d804a6e40576efed17987160" in speed.IMAGE
    assert any("--mmproj" in command for command in docker.commands)
    # The 4 GB weights and the F16 file are gone; the two files the server needs are left.
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "disk.json", "gui-owl-1.5-2b-Q4_K_M.gguf", "mmproj-gui-owl-1.5-2b-Q8_0.gguf"]
    off = speed.server_args(tmp_path, MODEL, cache=False)
    assert off[off.index("-p") + 1] == f"127.0.0.1:{speed.PORT}:8080"
    assert speed.IMAGE in off and "--no-cache-prompt" in off and "--jinja" in off
    assert "--no-cache-prompt" not in speed.server_args(tmp_path, MODEL, cache=True)


def _shot(tmp_path: Path) -> Path:
    path = tmp_path / "screen.png"
    Image.new("RGB", (1920, 1080), "white").save(path)
    return path


def test_the_request_is_the_one_operons_model_adapter_sends(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []

    def serve(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        call = {"id": "c1", "type": "function", "function": {"name": "click", "arguments": '{"x": 500, "y": 500}'}}
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [call]}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 20},
            "timings": {"prompt_ms": 1.0, "predicted_ms": 2.0, "predicted_per_second": 10.0}})

    step = speed.Step(MODEL, speed.SIZES[SMALL], tmp_path / "work", transport=httpx.MockTransport(serve))
    row = asyncio.run(step(_shot(tmp_path), "Open the Files application."))
    assert (row["outcome"], row["parsed"], row["action"], row["prompt_tokens"]) == ("ok", True, "click", 900)
    body = sent[0]
    assert {t["function"]["name"] for t in body["tools"]} >= {"click", "type", "done", "launch_app"}
    assert "Task: Open the Files application." in body["messages"][1]["content"]
    url = body["messages"][-1]["content"][0]["image_url"]["url"]
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
        assert image.size == (1280, 704)


CLICK = {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "click", "arguments": '{"x": 500, "y": 500}'}}]}}]}


def test_every_call_of_a_pass_works_over_one_kept_alive_connection(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive, as llama-server

        def do_POST(self) -> None:
            sent.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps(CLICK).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(speed, "PORT", server.server_address[1])
    shots = tmp_path / "shots"
    shots.mkdir()
    for name in speed.SHOTS:
        Image.new("RGB", (1920, 1080), "white").save(shots / f"{name}.png")
    try:
        result = speed.measure(MODEL, tmp_path, shots, "running", tmp_path / "out", run=Docker(),
                               ready=lambda url: True, memory=NoMemory)
    finally:
        server.shutdown()
        server.server_close()

    rows = result["warmups"] + result["calls"]
    assert [row["outcome"] for row in rows] == ["ok"] * (2 + 18 + 16)
    # The last run: one task, the adapter's own history, three screenshots from step 3 on.
    run = sent[-4:]
    pictures = [sum(part["type"] == "image_url" for m in body["messages"] if isinstance(m["content"], list)
                    for part in m["content"]) for body in run]
    assert pictures == [1, 2, 3, 3]
    assert all(speed.RUN_TASK in body["messages"][1]["content"] for body in run)
    assert [m["content"] for m in run[-1]["messages"] if m["role"] == "tool"] == ["OK"] * 3


def test_a_too_long_prompt_is_an_error_with_the_servers_words(tmp_path: Path) -> None:
    def serve(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "request exceeds the available context size"}})

    step = speed.Step(MODEL, None, tmp_path / "work", transport=httpx.MockTransport(serve))
    row = asyncio.run(step(_shot(tmp_path), "Do it."))
    assert row["outcome"] == "error"
    assert "HTTP 400" in row["note"] and "exceeds the available context size" in row["note"]


def test_a_slow_server_is_a_timeout_result(tmp_path: Path) -> None:
    def serve(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    step = speed.Step(MODEL, None, tmp_path / "work", transport=httpx.MockTransport(serve))
    assert asyncio.run(step(_shot(tmp_path), "Do it."))["outcome"] == "timeout"


def test_memory_sampler_keeps_the_peak_and_the_low_point(tmp_path: Path) -> None:
    scope = tmp_path / "docker-abc.scope"
    scope.mkdir()
    (tmp_path / "vmstat").write_text("oom_kill 1\n")

    def write(peak: int, free: int) -> None:
        (scope / "memory.peak").write_text(f"{peak}\n")
        (tmp_path / "meminfo").write_text(f"MemAvailable: {free} kB\nSwapTotal: 100 kB\nSwapFree: 40 kB\n")

    write(3_000_000_000, 2_000_000)
    memory = speed.Memory("abc", proc=tmp_path, cgroup=tmp_path)
    memory.sample()
    write(2_000_000_000, 5_000_000)
    (tmp_path / "vmstat").write_text("oom_kill 2\n")
    memory.sample()
    assert memory.result() == {"peak_container_gb": 3.0, "min_available_gb": 2.05, "max_swap_gb": 0.0,
                               "machine_oom_kills": 1}


class NoMemory:
    def __init__(self, container_id: str) -> None:
        pass

    def __enter__(self) -> NoMemory:
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def result(self) -> dict[str, Any]:
        return {"peak_container_gb": 2.5, "min_available_gb": 6.0, "max_swap_gb": 0.0, "machine_oom_kills": 0}


def _shots(tmp_path: Path) -> Path:
    folder = tmp_path / "shots"
    folder.mkdir()
    for name in speed.SHOTS:
        (folder / f"{name}.png").write_bytes(b"png")
    return folder


def _measure(tmp_path: Path, row: dict[str, Any], docker: Docker, condition: str = "running",
             ready: bool = True, later: dict[str, Any] | None = None) -> dict[str, Any]:
    async def step(shot: Path, task: str, number: int = 1) -> dict[str, Any]:
        return dict(later if later and number > 1 else row)

    return speed.measure(MODEL, tmp_path, tmp_path / "shots", condition, tmp_path / "out", run=docker,
                         ready=lambda url: ready, memory=NoMemory, step_for=lambda *a: step,
                         clock=lambda: 0.0, sleep=lambda s: None)


def _ok(seconds: float) -> dict[str, Any]:
    return {"seconds": seconds, "outcome": "ok", "parsed": True, "action": "click", "tokens_per_second": 10.0}


def test_measure_makes_first_steps_then_whole_runs_and_keeps_the_warm_up_apart(tmp_path: Path) -> None:
    _shots(tmp_path)
    result = _measure(tmp_path, _ok(5.0), Docker())
    assert len(result["warmups"]) == 2
    assert [c["step"] for c in result["calls"] if c["cache"] == "off"] == [1] * 18
    runs = [c for c in result["calls"] if c["cache"] == "on"]
    assert [(c["size"], c["step"], c["shot"]) for c in runs] == [
        (size, number, shot) for _ in range(2) for size in (SMALL, NORMAL)
        for number, shot in enumerate(("desktop", "gedit", "chrome", "desktop"), 1)]
    assert not result["oom"]


def test_out_of_memory_is_a_result_and_a_crash_is_not(tmp_path: Path) -> None:
    _shots(tmp_path)
    docker = Docker()
    docker.state = {"Running": False, "ExitCode": 137, "OOMKilled": True}
    result = _measure(tmp_path, _ok(5.0), docker, ready=False)
    assert result["oom"] and not result["calls"]
    text, code = speed.report(MODEL, tmp_path, tmp_path / "out")
    assert "stop here: it ran out of memory" in text and code == 1  # the stopped half is missing

    docker.state = {"Running": False, "ExitCode": 1, "OOMKilled": False}
    with pytest.raises(speed.CannotMeasure, match="exited"):
        _measure(tmp_path, _ok(5.0), docker, ready=False)
    docker.state = {"Running": True, "ExitCode": 0, "OOMKilled": False}
    with pytest.raises(speed.CannotMeasure, match="no call got an answer"):
        _measure(tmp_path, {"seconds": 1.0, "outcome": "error", "note": "HTTP 500"}, docker)


FITS = "fits and is fast enough to try the five tasks"


@pytest.mark.parametrize(("first", "later", "words", "exit_code"), [
    (_ok(60.0), _ok(60.0), FITS, 0),
    (_ok(60.1), _ok(5.0), "stop here: at the best size (about 1280x720) the median first step is 60.1 s", 0),
    (_ok(5.0), _ok(60.1), "stop here: at the best size (about 1280x720) the median later step is 60.1 s", 0),
    ({"seconds": 300.0, "outcome": "timeout", "note": "slow"}, None, "the median first step is 300.0 s", 0),
    (_ok(5.0), {"seconds": 1.0, "outcome": "error", "note": "HTTP 400: too long"},
     "could not measure with the desktop running: no later step time", 1),
])
def test_report_table_and_verdict_at_the_sixty_second_edge(
        tmp_path: Path, first: dict[str, Any], later: dict[str, Any] | None, words: str, exit_code: int) -> None:
    _shots(tmp_path)
    (tmp_path / "disk.json").write_text(json.dumps({"files": {"a": 1_100_000_000, "b": 400_000_000}}))
    for condition in speed.CONDITIONS:
        _measure(tmp_path, first, Docker(), condition, later=later)
    text, code = speed.report(MODEL, tmp_path, tmp_path / "out")
    assert code == exit_code and words in text.splitlines()[0]
    assert "| running | about 1280x720 | first step, cache off |" in text
    assert "| stopped | profile's normal | steps 3 and 4 of a run, cache on |" in text
    assert "1.50 GB" in text and "2.5 GB" in text
    if later and later["outcome"] == "error":
        assert "- Error: HTTP 400: too long" in text and "(2 errors)" in text
    assert json.loads((tmp_path / "out" / f"report-{MODEL}.json").read_text())["verdict"] in text


def test_a_spent_budget_leaves_later_steps_unmeasured_not_passed(tmp_path: Path) -> None:
    _shots(tmp_path)

    async def step(shot: Path, task: str, number: int = 1) -> dict[str, Any]:
        return _ok(5.0)

    ticks = iter(range(0, 10_000, 1))
    for condition in speed.CONDITIONS:
        speed.measure(MODEL, tmp_path, tmp_path / "shots", condition, tmp_path / "out", run=Docker(),
                      ready=lambda url: True, memory=NoMemory, step_for=lambda *a: step,
                      clock=lambda: next(ticks), sleep=lambda s: None, budget_s=3)
    text, code = speed.report(MODEL, tmp_path, tmp_path / "out")
    assert code == 1 and "could not measure" in text.splitlines()[0]


def test_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    args = ["--model", MODEL, "--dir", str(tmp_path), "--out", str(tmp_path / "out")]
    assert speed.main(["report", *args]) == 1
    assert "could not measure" in summary.read_text(encoding="utf-8")
    assert speed.main(["measure", *args, "--shots", str(tmp_path), "--condition", "running"]) == 1
    _shots(tmp_path)
    for condition in speed.CONDITIONS:
        _measure(tmp_path, _ok(90.0), Docker(), condition)
    assert speed.main(["report", *args]) == 0  # "too slow" is a measurement that worked
