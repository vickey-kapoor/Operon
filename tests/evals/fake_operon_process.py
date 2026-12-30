"""A stand-in for the Python that runs ``operon run``, as a real process (KAN-507): it saves a run whose one call
cost ``cost`` dollars, starts a process of its own and, unless ``ends``, waits to be stopped."""

from __future__ import annotations

import sys
import time
from pathlib import Path


def fake_operon_python(folder: Path, cost: float = 0.0, *, ends: bool = False) -> str:
    """The stand-in's path. ``<folder>/child.pid`` gets the id of the process it started."""
    script = folder / "fake_operon_python"
    script.write_text(f"""#!{sys.executable}
import json, os, subprocess, sys, time
# Before the cost: a runner that reads it may stop this process at once, and the test then reads child.pid.
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({str(folder / "child.pid")!r}, "w") as handle:
    handle.write(str(child.pid))
run_id = "%08x" % os.getpid()
step = os.path.join(os.environ["OPERON_RUNS_ROOT"], run_id, "step_1")
os.makedirs(step, exist_ok=True)
with open(os.path.join(os.path.dirname(step), "state.json"), "w") as handle:
    json.dump({{"status": "running"}}, handle)
with open(os.path.join(step, "model_usage.json"), "w") as handle:
    json.dump({{"estimated_cost_usd": {cost}}}, handle)
print("Run " + run_id + " started", flush=True)
time.sleep({0 if ends else 60})
""", encoding="utf-8")
    script.chmod(0o755)
    return str(script)


def gone(pid: int, seconds: float = 10.0) -> bool:
    """Whether the process ended (a zombie has) within ``seconds``. Linux only."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except (OSError, IndexError):
            return True
        time.sleep(0.02)
    return False
