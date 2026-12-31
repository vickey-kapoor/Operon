"""Publish the eval site (dashboard/) once, through a Vercel deploy hook, and wait for Vercel's verdict (KAN-382).

Run by .github/workflows/publish-eval-site.yml. Vercel reports the build as a ``Vercel`` commit status on the commit it
built. A failed build or hook call is retried (3 attempts in all); a build with no final status is not, because it may
still be running and another hook call would cancel it or use up another build. For the same reason a hook call that got
no HTTP answer (timeout, dropped connection), or a gateway's 502 or 504, is not repeated: Vercel may have started the
build, so its status is waited for instead. A call that surely never arrived (DNS, connection refused) or got any other
error answer counts as failed. A build Vercel refuses as "rate limited" is not retried either: the free daily limit can
last 24 hours and each call may count, so the run stops and the next daily one publishes (KAN-530). Stdlib only. The hook URL is a secret and is never printed.

Env: ``VERCEL_DEPLOY_HOOK_URL``, ``GITHUB_TOKEN``, ``GITHUB_REPOSITORY``; ``GITHUB_STEP_SUMMARY`` is optional.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

API = "https://api.github.com"
HOOK_PREFIX = "https://api.vercel.com/v1/integrations/deploy/"
VERCEL_CONTEXT = "Vercel"  # must match scripts/pr_gate.py (a test checks)
RATE_LIMITED = "rate limited"  # in the status description: "Deployment rate limited — retry in 24 hours."
ATTEMPTS = 3
RETRY_GAP_S = 60.0
POLL_S = 15.0
WAIT_S = 600.0
HTTP_TIMEOUT_S = 30.0

# (method, url, headers) -> (HTTP status, body). Raises when there is no HTTP answer.
Http = Callable[[str, str, dict[str, str]], tuple[int, bytes]]


def http_request(method: str, url: str, headers: dict[str, str]) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=b"" if method == "POST" else None, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, b""


class PublishError(Exception):
    """A request that failed. The message never holds the hook URL."""


class Publisher:
    def __init__(
        self,
        env: Mapping[str, str],
        http: Http,
        sleep: Callable[[float], None],
        clock: Callable[[], float],
    ) -> None:
        self.hook = env.get("VERCEL_DEPLOY_HOOK_URL", "").strip()
        self.token = env.get("GITHUB_TOKEN", "")
        self.repo = env.get("GITHUB_REPOSITORY", "")
        self.summary_path = env.get("GITHUB_STEP_SUMMARY", "")
        self.http = http
        self.sleep = sleep
        self.clock = clock
        self.seen = 0  # highest Vercel status id read so far, in any attempt

    def say(self, message: str, *, summary: bool = False) -> None:
        if self.hook:
            message = message.replace(self.hook, "***")
        print(message, flush=True)
        if summary and self.summary_path:
            with open(self.summary_path, "a", encoding="utf-8") as handle:
                handle.write(message + "\n")

    def github(self, path: str) -> Any:
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self.token}",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        try:
            status, body = self.http("GET", f"{API}/repos/{self.repo}/{path}", headers)
            if status != 200:
                raise PublishError(f"GitHub answered HTTP {status}")
            return json.loads(body)
        except PublishError:
            raise
        except Exception as exc:
            raise PublishError(f"GitHub could not be read ({type(exc).__name__})") from None

    def main_head(self) -> str:
        try:
            return str(self.github("commits/main")["sha"])
        except (KeyError, TypeError):
            raise PublishError("GitHub gave no commit for main") from None

    def vercel_statuses(self, sha: str) -> list[dict[str, Any]]:
        statuses = self.github(f"commits/{sha}/statuses?per_page=100")
        found = [s for s in statuses if s.get("context") == VERCEL_CONTEXT]
        self.seen = max([self.seen, *(int(s["id"]) for s in found)])
        return found

    def call_hook(self) -> None:
        try:
            status, _ = self.http("POST", self.hook, {})
        except Exception as exc:
            # The exception's text may quote the URL, so only its type is kept.
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else None
            if isinstance(reason, (socket.gaierror, ConnectionRefusedError)):
                raise PublishError(f"the deploy hook call failed ({type(reason).__name__})") from None
            kind = type(reason if isinstance(reason, BaseException) else exc).__name__
            self.say(
                f"The deploy hook gave no answer ({kind}). Vercel may have started the build, so the hook is not "
                "called again; waiting for its status."
            )
            return
        if status in (502, 504):
            self.say(
                f"The deploy hook gave no answer (a gateway's HTTP {status}). Vercel may have started the build, so "
                "the hook is not called again; waiting for its status."
            )
            return
        if not 200 <= status < 300:
            raise PublishError(f"the deploy hook answered HTTP {status}")

    def wait_for_verdict(self, sha: str, baseline: int) -> tuple[str, dict[str, Any]] | None:
        """The commit and its newest Vercel status above ``baseline`` once that is final; None after ``WAIT_S``.

        Main can move between reading its head and Vercel starting, and GitHub can first return an old head, so the head
        is read on every poll and every head seen is watched. Status ids only increase, so one baseline serves them all.
        """
        shas = [sha]
        deadline = self.clock() + WAIT_S
        while True:
            try:
                head = self.main_head()
                if head not in shas:
                    shas.append(head)
            except PublishError as exc:
                self.say(f"{exc}; still waiting")
            try:
                new = [(int(s["id"]), one, s) for one in shas for s in self.vercel_statuses(one) if int(s["id"]) > baseline]
                if new:
                    _, built, newest = max(new, key=lambda item: item[0])
                    if newest.get("state") in ("success", "failure", "error"):
                        return built, newest
            except PublishError as exc:
                self.say(f"{exc}; still waiting")
            if self.clock() >= deadline:
                return None
            self.sleep(POLL_S)

    def run(self) -> int:
        if not self.hook.startswith(HOOK_PREFIX):
            self.say(
                "VERCEL_DEPLOY_HOOK_URL is missing or is not a Vercel deploy hook. Set it as a repository secret "
                "(the how is at the top of .github/workflows/publish-eval-site.yml). Nothing was published.",
                summary=True,
            )
            return 1
        for attempt in range(1, ATTEMPTS + 1):
            if attempt > 1:
                self.sleep(RETRY_GAP_S)
            self.say(f"Attempt {attempt} of {ATTEMPTS}")
            try:
                sha = self.main_head()
                self.vercel_statuses(sha)
                baseline = self.seen  # fixed for this attempt: an earlier attempt's status is never its verdict
                self.call_hook()
            except PublishError as exc:
                self.say(f"Attempt {attempt} failed: {exc}")
                continue
            verdict = self.wait_for_verdict(sha, baseline)
            if verdict is None:
                self.say(
                    f"Result unknown: no final Vercel status on {sha} after {WAIT_S / 60:.0f} minutes. The build may "
                    "still be running, so the hook is not called again. Check the project's deployments in Vercel.",
                    summary=True,
                )
                return 1
            built, status = verdict
            if status["state"] == "success":
                self.say(f"Published the eval site at commit {built}.", summary=True)
                return 0
            if RATE_LIMITED in str(status.get("description")).lower():
                self.say(
                    "Vercel's free daily limit is used up, so nothing was published and the hook is not called again. "
                    "The eval site stays on its last good version; the next daily run will publish. "
                    f"Vercel said: {status.get('description')}",
                    summary=True,
                )
                return 1
            self.say(
                f"Attempt {attempt} failed: Vercel reported {status['state']} for {built}: "
                f"{status.get('description')} ({status.get('target_url')})"
            )
        self.say(
            f"The publish failed {ATTEMPTS} times. The eval site stays on its last good version.", summary=True
        )
        return 1


def main(
    env: Mapping[str, str] | None = None,
    http: Http = http_request,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    publisher = Publisher(os.environ if env is None else env, http, sleep, clock)
    try:
        return publisher.run()
    except Exception as exc:
        # No traceback: it could quote the hook URL.
        publisher.say(f"The publish stopped on an unexpected {type(exc).__name__}. Result unknown.", summary=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
