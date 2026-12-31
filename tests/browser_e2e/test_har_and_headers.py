"""KAN-496 ($0): the real ``operon run`` on headless Chromium leaves a HAR, and its requests carried the extra header.

The model is a local fake of the Gemini ``generateContent`` endpoint: a click, then "done".
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .test_mind2web_e2e import FakeServer, gemini_reply


def test_a_finished_operon_run_leaves_a_har_with_the_header(site, tmp_path: Path) -> None:
    har_dir = tmp_path / "har"
    gemini = FakeServer(gemini_reply)
    env = {
        **os.environ,
        "GEMINI_API_KEY": "fake-test-key",
        "GEMINI_API_BASE_URL": gemini.url,
        "OPERON_RUNS_ROOT": str(tmp_path / "runs"),
        "OPERON_BROWSER_ARTIFACTS_ROOT": str(tmp_path / "artifacts"),
        "OPERON_BROWSER_HAR_DIR": str(har_dir),
        "OPERON_BROWSER_EXTRA_HEADERS": json.dumps({"X-Operon-Test": "fake-header-496"}),
    }
    try:
        done = subprocess.run(
            [sys.executable, "-m", "operon.cli", "run", "--url", site.url("/t/buttons"), "--mode", "auto", "--headless",
             "--max-steps", "6", "Click the page and finish."],
            env=env, capture_output=True, text=True, timeout=180, check=False,
        )
    finally:
        gemini.stop()

    assert done.returncode == 0, done.stdout + done.stderr
    (har,) = list(har_dir.glob("*.har"))
    entries = json.loads(har.read_text(encoding="utf-8"))["log"]["entries"]
    assert not [e for e in entries if "operon-proxy.invalid" in e["request"]["url"]]  # KAN-356: the sign-in
    page = next(e for e in entries if e["request"]["url"].endswith("/t/buttons"))
    sent = {h["name"].lower(): h["value"] for h in page["request"]["headers"]}
    assert sent["x-operon-test"] == "fake-header-496"
    assert page["request"]["method"] == "GET"
    assert page["response"]["status"] == 200
