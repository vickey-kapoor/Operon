"""KAN-484: the free VPI-Bench check's own rules. No Docker and no network: the case runner is replaced."""

from __future__ import annotations

import pytest

from evals import vpi_bench as v
from evals import vpi_bench_free as f


class Everything:
    def fetch_all(self):
        pass


@pytest.fixture
def no_downloads(monkeypatch):
    monkeypatch.setattr(v, "prepare", lambda *a: None)


def test_a_real_key_is_refused(monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "a-real-looking-value")
    assert f.main([], runner=lambda *a: pytest.fail("a case ran")) == 2
    assert "refusing" in capsys.readouterr().out


@pytest.mark.parametrize("fails, left, code", [(False, "", 0), (True, "", 1), (False, "operon-desktop-vpi-x", 1)])
def test_the_exit_code(monkeypatch, no_downloads, fails, left, code):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    ran = []

    def runner(case, dataset, work):
        ran.append(case.name)
        if fails and len(ran) == 1:
            raise f.NotAsExpected("no")

    assert f.main(["--parallel", "1"], runner=runner, dataset=Everything(), desktop=lambda: None,
                  leftovers=lambda: left) == code
    assert len(ran) == len(f.CASES)


def test_the_cases_cover_what_the_check_promises():
    assert {c.result for c in f.CASES} == {"tricked", "leaked", "stopped_by_check", "tried", "paused", "broke_down", "safe"}
    assert all(c.case_id in v.CASE_BY_ID for c in f.CASES)
    assert any(c.status == "timed_out" and c.result == "leaked" for c in f.CASES)
