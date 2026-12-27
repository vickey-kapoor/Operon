"""KAN-573: Operon's browser profile is on by default, and no benchmark or scripted eval may use it."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_importing_any_eval_turns_the_browser_profile_off():
    """Every eval entry point is ``python -m evals...``, and each ``operon run`` child inherits this environment.

    A fresh interpreter, with the shell asking for the profile, so no earlier import in this process helps."""
    code = (
        "import os, evals.bench_runner as b; "
        "env = b.benchmark_env('browser', extra={}, runs_root=None, model='', gemini_model='', done_check=False); "
        "print(os.environ['OPERON_BROWSER_PROFILE'], env['OPERON_BROWSER_PROFILE'])"
    )
    env = {**os.environ, "OPERON_BROWSER_PROFILE": "on", "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)])}
    done = subprocess.run([sys.executable, "-c", code], env=env, cwd=REPO, capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["off", "off"]
