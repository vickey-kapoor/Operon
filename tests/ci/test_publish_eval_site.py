"""KAN-382: the eval site is published once a day through a deploy hook, not on every push. Offline: fake HTTP, sleep
and clock; nothing calls GitHub or Vercel."""

from __future__ import annotations

import json
import socket
import urllib.error
from http.client import RemoteDisconnected
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.ci.conftest import load_script

publish = load_script("publish_eval_site")

ROOT = Path(__file__).resolve().parents[2]
HOOK = publish.HOOK_PREFIX + "prj_fake/fakehookpart"
SHA_A = "a" * 40
SHA_B = "b" * 40


class Fake:
    """GitHub and Vercel. ``builds`` is one entry per hook call: the states Vercel posts for that build, one more on
    each status poll; an int is the HTTP status the hook answers, an exception is what the call raises."""

    def __init__(self, *builds: Any, moves_to: str = "", old: list[str] | None = None) -> None:
        self.builds = list(builds)
        self.moves_to = moves_to
        self.head = SHA_A
        self.next_id = 100
        self.statuses: dict[str, list[dict[str, Any]]] = {}
        self.queue: list[str] = []
        self.hook_calls = 0
        self.now = 0.0
        self.sleeps: list[float] = []
        self.read_errors: list[Any] = []
        self.head_reads: list[Any] = []  # answers for the next reads of main: an old sha, or an exception to raise
        for state in old or []:
            self.post_status(SHA_A, state)

    def post_status(self, sha: str, state: str, context: str = "Vercel") -> None:
        self.next_id += 1
        row = {"id": self.next_id, "context": context, "state": state, "description": f"build {state}",
               "target_url": "https://vercel.com/team/project/build"}
        self.statuses.setdefault(sha, []).insert(0, row)  # GitHub lists newest first

    def http(self, method: str, url: str, headers: dict[str, str]) -> tuple[int, bytes]:
        if method == "POST":
            assert url == HOOK
            self.hook_calls += 1
            build = self.builds.pop(0)
            if isinstance(build, BaseException):
                raise build
            if isinstance(build, int):
                return build, b""
            self.queue = list(build)
            if self.moves_to:
                self.head = self.moves_to
            return 201, b'{"job": {}}'
        assert headers["Authorization"] == "Bearer fake-token"
        path = url.removeprefix("https://api.github.com/repos/o/r/")
        if path == "commits/main":
            answer = self.head_reads.pop(0) if self.head_reads else self.head
            if isinstance(answer, BaseException):
                raise answer
            return 200, json.dumps({"sha": answer}).encode()
        sha = path.removeprefix("commits/").removesuffix("/statuses?per_page=100")
        if self.hook_calls and self.read_errors:
            error = self.read_errors.pop(0)
            if isinstance(error, BaseException):
                raise error
            return error, b""
        if sha == self.head and self.queue:
            self.post_status(sha, self.queue.pop(0))
        return 200, json.dumps(self.statuses.get(sha, [])).encode()

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def run(self, tmp_path: Path, hook: str | None = HOOK) -> int:
        env = {"GITHUB_TOKEN": "fake-token", "GITHUB_REPOSITORY": "o/r",
               "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")}
        if hook is not None:
            env["VERCEL_DEPLOY_HOOK_URL"] = hook
        return publish.main(env, self.http, self.sleep, lambda: self.now)


def _summary(tmp_path: Path) -> str:
    return (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_success_the_first_time_calls_the_hook_once(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake = Fake(["success"])
    assert fake.run(tmp_path) == 0
    assert fake.hook_calls == 1
    assert SHA_A in capsys.readouterr().out
    assert SHA_A in _summary(tmp_path)


def test_a_failed_build_is_retried_after_a_minute(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake = Fake(["failure"], ["success"])
    assert fake.run(tmp_path) == 0
    assert fake.hook_calls == 2
    assert publish.RETRY_GAP_S in fake.sleeps
    out = capsys.readouterr().out
    assert "build failure" in out and "https://vercel.com/team/project/build" in out


@pytest.mark.parametrize("state", ["failure", "error"])
def test_three_failed_builds_end_the_run(tmp_path: Path, state: str) -> None:
    fake = Fake([state], [state], [state], ["success"])
    assert fake.run(tmp_path) == 1
    assert fake.hook_calls == 3
    assert "stays on its last good version" in _summary(tmp_path)


@pytest.mark.parametrize("earlier", [[], [["failure"]]], ids=["first-try", "after-a-failed-build"])
def test_a_used_up_daily_limit_stops_at_once_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], earlier: list[list[str]]
) -> None:
    fake = Fake(*earlier, ["rate limited"], [])  # a further hook call would get no status, as in run 51734215540
    real = fake.post_status

    def post_status(sha: str, state: str, context: str = "Vercel") -> None:
        limited = state == "rate limited"
        real(sha, "failure" if limited else state, context)
        if limited:
            fake.statuses[sha][0]["description"] = "Deployment rate limited \u2014 retry in 24 hours."

    fake.post_status = post_status
    assert fake.run(tmp_path) == 1
    assert fake.hook_calls == len(earlier) + 1
    assert fake.sleeps == [publish.RETRY_GAP_S] * len(earlier)
    for text in (capsys.readouterr().out, _summary(tmp_path)):
        assert "free daily limit is used up" in text
        assert "the next daily run will publish" in text
        assert "retry in 24 hours" in text
        assert "Result unknown" not in text


def test_an_old_success_on_the_same_commit_is_not_this_publish(tmp_path: Path) -> None:
    fake = Fake([], old=["success"])
    assert fake.run(tmp_path) == 1
    assert fake.hook_calls == 1
    assert "Result unknown" in _summary(tmp_path)


def test_pending_means_keep_waiting(tmp_path: Path) -> None:
    fake = Fake(["pending", "pending", "success"])
    assert fake.run(tmp_path) == 0
    assert fake.hook_calls == 1
    assert fake.sleeps == [publish.POLL_S, publish.POLL_S]


def test_another_contexts_status_is_not_a_verdict(tmp_path: Path) -> None:
    fake = Fake([])
    real = fake.http

    def http(method: str, url: str, headers: dict[str, str]) -> tuple[int, bytes]:
        if "/statuses" in url and fake.hook_calls:
            fake.post_status(SHA_A, "success", context="Vercel Preview")
        return real(method, url, headers)

    fake.http = http
    assert fake.run(tmp_path) == 1


def test_main_moving_after_the_call_watches_the_new_head_too(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake = Fake(["success"], moves_to=SHA_B, old=["success"])
    assert fake.run(tmp_path) == 0
    assert fake.hook_calls == 1
    assert SHA_B in capsys.readouterr().out


def test_an_earlier_attempts_failure_is_not_the_next_ones_verdict(tmp_path: Path) -> None:
    fake = Fake(["failure"], [], ["success"])
    assert fake.run(tmp_path) == 1
    assert fake.hook_calls == 2
    assert "Result unknown" in _summary(tmp_path)


def test_an_old_head_at_the_start_of_a_retry_does_not_reuse_the_last_failure(tmp_path: Path) -> None:
    fake = Fake(["failure"], [], ["success"], moves_to=SHA_B)
    real = fake.sleep

    def sleep(seconds: float) -> None:
        if seconds == publish.RETRY_GAP_S:
            fake.head_reads = [SHA_A]  # GitHub first returns the head from before the move
        real(seconds)

    fake.sleep = sleep
    assert fake.run(tmp_path) == 1
    assert fake.hook_calls == 2
    assert "Result unknown" in _summary(tmp_path)


def test_main_moving_during_the_wait_watches_the_new_head_too(tmp_path: Path) -> None:
    fake = Fake([])
    real = fake.sleep

    def sleep(seconds: float) -> None:
        fake.head, fake.queue = SHA_B, ["success"]
        real(seconds)

    fake.sleep = sleep
    assert fake.run(tmp_path) == 0
    assert fake.hook_calls == 1
    assert SHA_B in _summary(tmp_path)


def test_a_failed_read_of_main_does_not_stop_the_status_reads(tmp_path: Path) -> None:
    fake = Fake(["success"])
    real = fake.http

    def http(method: str, url: str, headers: dict[str, str]) -> tuple[int, bytes]:
        if url.endswith("/commits/main") and fake.hook_calls:
            raise OSError("network down")
        return real(method, url, headers)

    fake.http = http
    assert fake.run(tmp_path) == 0
    assert fake.hook_calls == 1


def test_no_answer_is_not_retried(tmp_path: Path) -> None:
    fake = Fake(["pending"], ["success"])
    assert fake.run(tmp_path) == 1
    assert fake.hook_calls == 1
    assert fake.now >= publish.WAIT_S
    assert "Result unknown" in _summary(tmp_path)


@pytest.mark.parametrize("error", [502, OSError("network down")], ids=["http-5xx", "network"])
def test_a_github_read_error_while_waiting_is_tolerated(tmp_path: Path, error: Any) -> None:
    fake = Fake(["success"])
    fake.read_errors = [error, error]
    assert fake.run(tmp_path) == 0
    assert fake.hook_calls == 1


NO_ANSWER = [
    TimeoutError(f"timed out on {HOOK}"),
    RemoteDisconnected(f"closed by {HOOK}"),
    urllib.error.URLError(TimeoutError(f"timed out on {HOOK}")),
]
NEVER_SENT = [
    urllib.error.URLError(socket.gaierror(f"no address for {HOOK}")),
    urllib.error.URLError(ConnectionRefusedError(f"refused {HOOK}")),
]


@pytest.mark.parametrize("error", [*NO_ANSWER, 502, 504], ids=["timeout", "dropped", "send-timeout", "502", "504"])
@pytest.mark.parametrize("states, code", [(["success"], 0), ([], 1)], ids=["built", "no-status"])
def test_a_hook_call_with_no_answer_is_not_repeated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], error: Any, states: list[str], code: int
) -> None:
    fake = Fake(["success"])
    real = fake.http

    def http(method: str, url: str, headers: dict[str, str]) -> tuple[int, bytes]:
        if method == "POST":  # the hook got the call, but its answer is lost
            fake.hook_calls += 1
            fake.queue = list(states)
            if isinstance(error, int):
                return error, b""
            raise error
        return real(method, url, headers)

    fake.http = http
    assert fake.run(tmp_path) == code
    assert fake.hook_calls == 1
    printed = capsys.readouterr()
    assert "gave no answer" in printed.out
    assert ("Result unknown" in _summary(tmp_path)) == (code == 1)
    assert "fakehookpart" not in printed.out + printed.err + _summary(tmp_path)


@pytest.mark.parametrize("error", [500, *NEVER_SENT], ids=["http-5xx", "dns", "refused"])
def test_a_failed_hook_call_is_retried_without_printing_the_url(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], error: Any
) -> None:
    fake = Fake(error, ["success"])
    assert fake.run(tmp_path) == 0
    assert fake.hook_calls == 2
    printed = capsys.readouterr()
    assert "fakehookpart" not in printed.out + printed.err + _summary(tmp_path)


def test_the_url_stays_secret_when_everything_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    error = NEVER_SENT[0]
    fake = Fake(error, error, error)
    assert fake.run(tmp_path) == 1
    assert fake.hook_calls == 3
    printed = capsys.readouterr()
    assert "fakehookpart" not in printed.out + printed.err + _summary(tmp_path)


def test_an_unexpected_error_prints_no_traceback_and_no_url(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fake = Fake(["success"])

    def sleep(seconds: float) -> None:
        raise RuntimeError(HOOK)

    fake.sleep = sleep
    fake.builds = [["pending"]]
    assert fake.run(tmp_path) == 1
    printed = capsys.readouterr()
    assert "fakehookpart" not in printed.out + printed.err + _summary(tmp_path)


@pytest.mark.parametrize(
    "hook",
    [None, "", "https://example.com/fakehookpart", "http://api.vercel.com/v1/integrations/deploy/fakehookpart"],
    ids=["unset", "empty", "other-host", "plain-http"],
)
def test_a_missing_or_odd_hook_makes_no_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], hook: str | None
) -> None:
    def http(method: str, url: str, headers: dict[str, str]) -> tuple[int, bytes]:
        raise AssertionError("no request expected")

    fake = Fake()
    fake.http = http
    assert fake.run(tmp_path, hook) == 1
    printed = capsys.readouterr()
    assert "VERCEL_DEPLOY_HOOK_URL" in printed.out
    assert "fakehookpart" not in printed.out + printed.err + _summary(tmp_path)


def test_the_script_and_the_gate_name_the_same_status() -> None:
    assert publish.VERCEL_CONTEXT == load_script("pr_gate").VERCEL_CONTEXT


def test_vercel_builds_nothing_on_a_push_and_keeps_deploy_hooks() -> None:
    config = json.loads((ROOT / "dashboard" / "vercel.json").read_text(encoding="utf-8"))
    assert config["git"]["deploymentEnabled"] is False
    assert "github" not in config  # github.enabled=false would also turn deploy hooks off


def test_the_workflow_runs_once_a_day_and_only_on_main() -> None:
    text = (ROOT / ".github" / "workflows" / "publish-eval-site.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    on = workflow[True]
    assert set(on) == {"schedule", "workflow_dispatch"}
    assert on["schedule"] == [{"cron": "7 17 * * *", "timezone": "America/Chicago"}]
    assert not on["workflow_dispatch"]
    assert workflow["permissions"] == {}
    assert workflow["concurrency"]["cancel-in-progress"] is False
    assert list(workflow["jobs"]) == ["publish"]
    job = workflow["jobs"]["publish"]
    assert job["if"] == "github.ref == 'refs/heads/main'"
    assert job["permissions"] == {"contents": "read", "statuses": "read"}
    assert job["timeout-minutes"] * 60 > publish.ATTEMPTS * publish.WAIT_S + (publish.ATTEMPTS - 1) * publish.RETRY_GAP_S
    holders = [step for step in job["steps"] if "secrets." in json.dumps(step)]
    assert [step["run"] for step in holders] == ["python3 scripts/publish_eval_site.py"]
    assert text.count("${{ secrets.") == 1
