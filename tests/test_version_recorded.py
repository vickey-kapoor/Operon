"""KAN-259: one version in pyproject.toml, read from package metadata and recorded in run and benchmark results."""

from __future__ import annotations

import json
import re
import tomllib
from importlib.metadata import version as metadata_version
from pathlib import Path

import operon
from evals.bench_runner import checkout_version
from evals.dashboard import grounding_as_run, prepare, to_rows
from operon.store.run_store import FileBackedRunStore
from tests.evals.test_dashboard import _grounding_report, _osworld_report

ROOT = Path(__file__).resolve().parent.parent


def _pyproject_version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def test_version_comes_from_package_metadata_not_a_second_copy() -> None:
    assert operon.__version__ == metadata_version("operon-agent")
    for rel in ("operon/__init__.py", "operon/api/server.py"):
        source = (ROOT / "src" / rel).read_text(encoding="utf-8")
        assert not re.search(r"""["']\d+\.\d+\.\d+["']""", source), f"{rel} holds a literal version string"


def test_the_api_reports_the_package_version() -> None:
    from operon.api.server import create_app

    assert create_app().version == operon.__version__


def test_a_run_saves_the_version_in_its_settings(tmp_path: Path) -> None:
    store = FileBackedRunStore(root_dir=tmp_path / "runs")
    run = store.create_run("task")
    data = json.loads((tmp_path / "runs" / run.run_id / "settings.json").read_text(encoding="utf-8"))
    assert data["operon_version"] == operon.__version__


def test_the_benchmark_runner_reads_the_checkout_version() -> None:
    assert checkout_version() == _pyproject_version()


def test_osworld_and_grounding_imports_keep_the_version_and_old_reports_still_load() -> None:
    run, _ = to_rows(prepare({**_osworld_report(), "version": "0.2.0"}, {}))
    assert run["config"]["version"] == "0.2.0"
    run, _ = to_rows(prepare(_osworld_report(), {}))
    assert "version" not in run["config"]
    assert grounding_as_run({**_grounding_report(), "version": "0.2.0"})["config"]["version"] == "0.2.0"
    assert "version" not in grounding_as_run(_grounding_report())["config"]
