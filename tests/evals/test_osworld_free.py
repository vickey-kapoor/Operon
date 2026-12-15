"""The $0 OSWorld probe (KAN-249): no Docker, no KVM, no OSWorld needed."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from evals import osworld_free


class _Env:
    closed = False

    def close(self) -> None:
        self.closed = True


def _clock():
    ticks = iter(range(0, 1000, 5))
    return lambda: float(next(ticks))


def test_probe_with_fakes_writes_the_json(tmp_path: Path) -> None:
    env = _Env()
    out = tmp_path / "probe.json"
    result = osworld_free.probe(
        tmp_path, out,
        boot=lambda repo: (env, "http://x:1"),
        wait=lambda url, **kw: True,
        kvm=lambda: {"exists": True, "read_write": True},
        disk=lambda: 42.0,
        clock=_clock(),
    )
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved == result
    assert saved["ok"] is True and saved["desktop_ready"] is True
    assert saved["boot_seconds"] == 5.0 and saved["desktop_seconds"] == 10.0
    assert saved["kvm"]["read_write"] is True and saved["disk_free_gb_after"] == 42.0
    assert env.closed


def test_a_desktop_that_never_draws_is_not_ok(tmp_path: Path) -> None:
    result = osworld_free.probe(tmp_path, tmp_path / "p.json", boot=lambda r: (_Env(), "u"),
                                wait=lambda url, **kw: False, kvm=lambda: {}, disk=lambda: 1.0, clock=_clock())
    assert result["ok"] is False and "screenshot" in result["error"]


def test_a_failing_boot_reports_a_clear_error_and_exits_non_zero(tmp_path: Path, capsys) -> None:
    def boom(repo: Path):
        raise RuntimeError("no /dev/kvm")

    def fake_probe(repo: Path, out: Path):
        return osworld_free.probe(repo, out, boot=boom, kvm=lambda: {}, disk=lambda: 1.0, clock=_clock())

    out = tmp_path / "probe.json"
    code = osworld_free.main(["--probe", "--osworld-repo", str(tmp_path), "--out", str(out)], probe_fn=fake_probe)
    assert code == 1
    assert "boot failed: RuntimeError: no /dev/kvm" in capsys.readouterr().err
    assert json.loads(out.read_text(encoding="utf-8"))["ok"] is False


def test_main_needs_probe_and_a_checkout(tmp_path: Path) -> None:
    assert osworld_free.main([]) == 2
    assert osworld_free.main(["--probe", "--osworld-repo", str(tmp_path / "missing")]) == 2


def test_module_never_imports_operon() -> None:
    code = ('import sys, evals.osworld_free; '
            'print(any(m == "operon" or m.startswith("operon.") for m in sys.modules))')
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"
