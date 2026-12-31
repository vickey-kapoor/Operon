"""Online-Mind2Web runner end to end (KAN-263, $0): the real ``operon run`` on headless Chromium, then the REAL official grader.

``evals.mind2web run`` starts ``python -m operon.cli run`` as the benchmark does. The model is a local fake of the Gemini
``generateContent`` endpoint (``GEMINI_API_BASE_URL``): a click, then "done". The page is the local fixture site. Then
``grade --fetch`` downloads the pinned official grader (sha256 checked) and runs it in its own venv with its pinned
requirements; its OpenAI client talks to a local fake chat-completions server (``--grader-base-url``) that refuses the
settings the real grader model refuses (KAN-508). No real model is called.
``OPERON_E2E_GRADER_SAVED_DIR``, when set (CI), is a folder of saved copies of the grader files, used before the
download and filled after it (KAN-542).
Needs network for the grader download and its pip install (CI has it), ``uv``, and Playwright's Chromium.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from evals import mind2web as m
from tests.fixtures import openai_rules

# One reply that satisfies all three grader calls: key points, an image score, and the final verdict.
JUDGE_REPLY = ('**Key Points**:\n1. Open the page\n**Reasoning**: The page is shown.\n**Score**: 5\n'
               'Thoughts: the agent did it.\nStatus: "success"')


class FakeServer:
    """A local HTTP server answering every POST with ``reply(path, body)``; keeps what it was asked. ``refusal(body)``
    gives the ``error`` of a 400 for a request the real API would refuse, or None."""

    def __init__(self, reply, bearer: str | None = None, refusal=lambda body: None) -> None:
        self.requests: list[tuple[str, dict]] = []
        self.refused = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def send(self, status: int, payload: dict) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if bearer is not None and self.headers.get("Authorization") != f"Bearer {bearer}":
                    # Fable on #521: like OpenAI, refuse a request that does not carry the real key.
                    outer.refused += 1
                    self.send(401, {"error": {"message": "Incorrect API key provided", "code": "invalid_api_key"}})
                    return
                error = refusal(body)
                if error:
                    outer.refused += 1
                    self.send(400, {"error": error})
                    return
                outer.requests.append((self.path, body))
                self.send(200, reply(self.path, body, len(outer.requests)))

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def gemini_reply(path: str, body: dict, n: int) -> dict:
    """First turn: click the middle of the page. Every later turn: the model says it is done."""
    if n == 1:
        part = {"functionCall": {"name": "click_at", "args": {"x": 500, "y": 500}}}
    else:
        part = {"text": "The task is complete."}
    return {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10, "totalTokenCount": 110}}


def openai_reply(path: str, body: dict, n: int) -> dict:
    content, finish_reason = openai_rules.answer(body, JUDGE_REPLY)
    return {"id": "chatcmpl-fake", "object": "chat.completion", "created": 0, "model": body.get("model", "x"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200,
                      "prompt_tokens_details": {"cached_tokens": 300, "cache_write_tokens": 100}}}


def cut_off_reply(path: str, body: dict, n: int) -> dict:
    reply = openai_reply(path, body, n)
    reply["choices"][0]["finish_reason"] = "length"
    return reply


def test_a_scripted_run_is_graded_by_the_official_grader(tmp_path: Path, site, monkeypatch) -> None:
    # CI installs uv; a missing one fails, never skips, so the required check cannot pass without running (KAN-286).
    assert shutil.which("uv") is not None, "uv is needed to build the grader's own environment"

    task = {"task_id": "e2e00000aaaa", "confirmed_task": "Click the page and finish.", "website": site.url("/t/buttons"),
            "level": "easy", "reference_length": 2}
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    out = tmp_path / "out"
    # A real run keeps the browser off local addresses (KAN-356); this task's site is on 127.0.0.1.
    real_env = m.operon_env
    monkeypatch.setattr(m, "operon_env", lambda *a, **kw: {**real_env(*a, **kw), "OPERON_BROWSER_ALLOW_PRIVATE": "true"})

    gemini, judge = FakeServer(gemini_reply), FakeServer(openai_reply, bearer="fake-grader-credential", refusal=openai_rules.refusal)
    cut_off = FakeServer(cut_off_reply, bearer="fake-grader-credential", refusal=openai_rules.refusal)
    try:
        monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
        assert m.main(["run", "--tasks-file", str(tasks), "--only", "e2e0", "--steps", "6", "--out-dir", str(out),
                       "--max-cost-usd", "0", "--gemini-base-url", gemini.url]) == 0
        report_path = next(out.rglob("mind2web-*.json"))  # inside the run's own folder
        report = json.loads(report_path.read_text(encoding="utf-8"))
        row = report["results"][0]
        assert row["status"] == "ran" and row["run_status"] == "succeeded" and row["steps"] >= 2, row
        trajectory = report_path.parent / "trajectories" / task["task_id"]
        result = json.loads((trajectory / "result.json").read_text(encoding="utf-8"))
        assert result["schema_version"] == m.SCHEMA_VERSION and result["action_history"]
        assert any(step["action"].startswith("click (") for step in result["action_history"]), result
        assert all((trajectory / "trajectory" / step["screenshot"]).is_file() for step in result["action_history"])

        # The real official grader, fetched at its pinned commit, in its own venv with the same hash-checked
        # requirements the workflow installs (Fable on #521).
        grader = tmp_path / "grader"
        saved = os.environ.get("OPERON_E2E_GRADER_SAVED_DIR", "")
        m.prepare_grader(grader, True, Path(saved) if saved else None)
        venv = tmp_path / "gvenv"
        subprocess.run(["uv", "venv", "--python", "3.12", str(venv)], check=True, capture_output=True)
        python = venv / ("Scripts/python.exe" if (venv / "Scripts").exists() else "bin/python")
        requirements = Path(__file__).resolve().parents[2] / "evals" / "mind2web_grader_requirements.txt"
        subprocess.run(["uv", "pip", "install", "--python", str(python), "--require-hashes", "-r", str(requirements)],
                       check=True, capture_output=True)
        monkeypatch.setenv("OPENAI_API_KEY", "fake-grader-credential")
        # The workflow's first job, then the grading, both with the default grader model as the workflow runs them.
        assert m.main(["check-grader", "--grader-dir", str(grader), "--grader-python", str(python),
                       "--grader-base-url", judge.url + "/v1"]) == 0
        judge.requests.clear()
        grade = ["grade", "--report", str(report_path), "--trajectories", str(report_path.parent / "trajectories"),
                 "--grader-dir", str(grader), "--grader-python", str(python), "--tasks-file", str(tasks), "--fetch",
                 *(["--saved-dir", saved] if saved else [])]
        # Answers cut off by the token limit leave the task without a label, never failed by the grader (KAN-508).
        assert m.main([*grade, "--grader-base-url", cut_off.url + "/v1"]) == 0
        row = json.loads(report_path.read_text(encoding="utf-8"))["results"][0]
        assert row["ungraded"] is True and "no label" in row["grade_note"] and cut_off.requests, row
        assert m.main([*grade, "--grader-base-url", judge.url + "/v1"]) == 0
    finally:
        cut_off.stop()
        gemini.stop()
        judge.stop()

    graded = json.loads(report_path.read_text(encoding="utf-8"))
    assert graded["graded"] is True and graded["grader"]["commit"] == m.GRADER_COMMIT
    assert graded["summary"]["tasks"] == 1 and graded["summary"]["passed"] == 1 and graded["summary"]["success_rate"] == 1.0
    assert graded["results"][0]["passed"] is True and graded["grader"]["model"] == "gpt-6-luna"
    assert "max_completion_tokens 25000" in graded["grader"]["call_change"]
    assert judge.refused == 0  # every grader call carried the real key and only settings the model accepts
    assert len(judge.requests) >= 3  # key points, at least one image, the verdict
    assert any(p.endswith("/chat/completions") for p, _ in judge.requests)
    calls = len(judge.requests)  # KAN-543: every reply's usage, as the pinned client parses it, at the list price
    assert graded["grader_usage"] == {"calls": calls, "input_tokens": 1000 * calls, "output_tokens": 200 * calls,
                                      "cache_read_tokens": 300 * calls, "cache_write_tokens": 100 * calls}
    assert graded["grader_cost_usd"] == pytest.approx(calls * (600 * 0.10 + 300 * 0.01 + 100 * 0.125 + 200 * 0.50) / 1e6)
