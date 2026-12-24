"""KAN-496: a run's HAR and the extra request headers, both off unless set. Fake Playwright, no browser."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from operon.core import secret_text
from operon.core.settings import Settings, startup_problems
from operon.executor.browser_native import NativeBrowserExecutor

LOGIN = "admin:fake-pass-496"


@pytest.fixture()
def executor(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "true")
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("OPERON_DESKTOP_ARTIFACTS_ROOT", str(tmp_path / "desktop"))
    return NativeBrowserExecutor(artifact_dir=tmp_path / "artifacts", headless=True, record_video=False)


def test_both_are_off_by_default(executor, monkeypatch):
    monkeypatch.delenv("OPERON_BROWSER_HAR_DIR", raising=False)
    monkeypatch.delenv("OPERON_BROWSER_EXTRA_HEADERS", raising=False)
    kwargs, _ = executor._context_kwargs("run-1")
    assert not {"record_har_path", "record_har_content", "extra_http_headers"} & set(kwargs)


def test_the_context_records_the_har_and_sends_the_headers(executor, tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_BROWSER_HAR_DIR", str(tmp_path / "har"))
    monkeypatch.setenv("OPERON_BROWSER_EXTRA_HEADERS", json.dumps({"X-Login": LOGIN}))
    kwargs, _ = executor._context_kwargs("run-1")
    assert Path(kwargs["record_har_path"]) == (tmp_path / "har").resolve() / "run-1.har"
    assert kwargs["record_har_content"] == "embed"  # "omit" leaves out posted text
    assert kwargs["extra_http_headers"] == {"X-Login": LOGIN}
    assert (tmp_path / "har").is_dir()


@pytest.mark.parametrize("shared", ["runs", "artifacts", "desktop"])
def test_a_har_folder_among_the_run_files_is_refused(executor, tmp_path, monkeypatch, shared, caplog):
    monkeypatch.setenv("OPERON_BROWSER_HAR_DIR", str(tmp_path / shared / "har"))
    kwargs, _ = executor._context_kwargs("run-1")
    assert "record_har_path" not in kwargs
    assert "OPERON_BROWSER_HAR_DIR" in caplog.text


@pytest.mark.parametrize("raw", [
    "not json", '["a"]', '{"X-A": 1}', '{"X-A": "a\\nb"}', '{"X-\\rA": "b"}', '{"": "b"}',
])
def test_a_bad_header_setting_stops_startup_without_showing_it(raw):
    settings = Settings.from_env({"OPERON_BROWSER_EXTRA_HEADERS": raw.replace("b", "hidden-value-b")})
    errors, _ = startup_problems(settings)
    assert any("OPERON_BROWSER_EXTRA_HEADERS" in error for error in errors)
    assert not any("hidden-value" in error for error in errors)
    assert settings.browser_extra_headers == {}


def test_header_values_are_hidden_in_saved_settings_and_masked(monkeypatch):
    raw = json.dumps({"X-Login": LOGIN, "X-Short": "1"})
    monkeypatch.setenv("OPERON_BROWSER_EXTRA_HEADERS", raw)
    saved = Settings.from_env({"OPERON_BROWSER_EXTRA_HEADERS": raw}).effective()
    assert saved["OPERON_BROWSER_EXTRA_HEADERS"] == "<set>"
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    masked = secret_text.default_masker().mask(f"sent {LOGIN} in step 1")
    assert LOGIN not in masked
    assert "step 1" in masked  # a short value is not a needle


@pytest.mark.asyncio
async def test_shutdown_waits_for_a_close_already_running(executor):
    """``operon run`` sees the run done before its own close ends; the shutdown must not overtake it."""
    release = asyncio.Event()
    closed: list[str] = []

    async def slow_close(session, *, observable: bool = False) -> None:
        await release.wait()
        closed.append("context")

    executor._sessions["run-1"] = MagicMock()
    with patch.object(executor, "_close_session", new=slow_close), \
         patch.object(executor, "close_persistent_browser", new=AsyncMock()):
        ending = asyncio.create_task(executor.aclose_run("run-1"))
        await asyncio.sleep(0)
        shutdown = asyncio.create_task(executor.aclose())
        for _ in range(5):
            await asyncio.sleep(0)
        assert not shutdown.done()
        release.set()
        await asyncio.gather(ending, shutdown)
    assert closed == ["context"]
