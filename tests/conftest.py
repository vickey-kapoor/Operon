"""Shared pytest configuration and auto-skip guards."""

import importlib.util
import logging
import os
import sys
import uuid

import pytest

from tests import ci_selection

# Prevent any AgentLoop from calling reset_desktop() (Win+D) or other
# real desktop side-effects during the test suite.
os.environ.setdefault("OPERON_TEST_SAFE_MODE", "true")
# KAN-396: a developer's shell must not turn on an extra paid model call in tests (not setdefault).
os.environ["OPERON_SUBTASK_PLANNER"] = "off"
os.environ["OPERON_DONE_CHECK"] = "off"
os.environ["OPERON_INTENT_CHECK"] = "off"
os.environ["OPERON_LESSONS"] = "off"
# KAN-634: nor make a give-up in a test wait 15 minutes for a person.
os.environ["OPERON_WAIT_BEFORE_GIVING_UP"] = "off"
# KAN-644: no .env (the checkout's, a parent folder's, the per-user file) reaches a test or a process it
# starts: create_app() loads .env over the environment, which undid every setting here, the fake key included.
# A test of the loading itself asks for the load_env_files fixture.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
# KAN-158: a bug (AttributeError, NameError, ...) caught by one of the agent loop's
# recovery sites re-raises in tests instead of passing as an ordinary recovery.
os.environ.setdefault("OPERON_STRICT_ERRORS", "true")
# KAN-573: the browser profile is on by default, and lives under the runtime root: tests that launch a
# browser must not share one in the checkout's .var. A test of the profile sets the flag itself.
os.environ.setdefault("OPERON_BROWSER_PROFILE", "off")
# Starlette's TestClient and httpx test transports send Host: testserver / test.
os.environ.setdefault("OPERON_ALLOWED_HOSTS", "testserver,test")
# Offline tests call the API without a key; importing the server must not write
# .var/api-key. Auth tests turn this off to check the default.
os.environ.setdefault("OPERON_ALLOW_UNAUTHENTICATED", "true")
# Never read the developer's real ~/.operon key file.
# Under pytest-xdist each worker gets its own folder, so workers never write the same key file.
os.environ["OPERON_CONFIG_DIR"] = os.path.join(
    os.path.dirname(__file__),
    "..",
    ".var",
    "test-user-config" + ("-" + os.environ["PYTEST_XDIST_WORKER"] if os.environ.get("PYTEST_XDIST_WORKER") else ""),
)

# KAN-186: never touch a developer's real credential store (Windows Credential Manager, Keychain, ...).
os.environ["PYTHON_KEYRING_BACKEND"] = "keyring.backends.null.Keyring"
import keyring
import keyring.backends.null

keyring.set_keyring(keyring.backends.null.Keyring())


class _MemoryKeyring(keyring.backend.KeyringBackend):
    """A dict-backed keyring for tests that need a working store."""

    priority = 1

    def __init__(self) -> None:
        self.data: dict[tuple[str, str], str] = {}

    def get_password(self, service, username):
        return self.data.get((service, username))

    def set_password(self, service, username, password):
        self.data[(service, username)] = password

    def delete_password(self, service, username):
        from keyring.errors import PasswordDeleteError

        if (service, username) not in self.data:
            raise PasswordDeleteError("not found")
        del self.data[(service, username)]


# Named here so their settings are known before a test first imports or starts the server (KAN-495).
logging.getLogger("operon")
_SERVER_LOGGERS = [logging.getLogger(name) for name in ("uvicorn", "uvicorn.access", "uvicorn.asgi", "uvicorn.error")]


@pytest.fixture(autouse=True)
def _process_settings_put_back():
    """KAN-495: put back the environment and the log settings, and give every test its own secret masker.

    ``monkeypatch`` alone is not enough: code under test sets variables itself, and a test that then deletes one
    through ``monkeypatch`` gets it back at the end. So this must be undone after ``monkeypatch``: every fixture
    here that uses ``monkeypatch`` for all tests asks for this one first.
    """
    from operon.core import secret_text

    environment = dict(os.environ)
    known = [logger for logger in logging.root.manager.loggerDict.values() if isinstance(logger, logging.Logger)]
    # Not operon.trace: Operon sets it up once per process, perhaps first inside a test.
    levels = [(logger, logger.level) for logger in (logging.root, *known) if logger.name != "operon.trace"]
    # Starting a server gives these a handler that prints to that test's captured output.
    outputs = [(logger, list(logger.handlers), logger.propagate) for logger in _SERVER_LOGGERS]
    disabled = logging.root.manager.disable
    secret_text._MASKER = secret_text.Masker()
    yield
    secret_text._MASKER = secret_text.Masker()
    logging.disable(disabled)
    for logger, level in levels:
        if logger.level != level:
            logger.setLevel(level)
    for logger, handlers, propagate in outputs:
        logger.handlers, logger.propagate = handlers, propagate
    for name in (os.environ.keys() | environment.keys()) - {"PYTEST_CURRENT_TEST"}:  # pytest's own, per phase
        if name not in environment:
            del os.environ[name]
        elif os.environ.get(name) != environment[name]:
            os.environ[name] = environment[name]


@pytest.fixture(autouse=True)
def _no_phone_notices(_process_settings_put_back, monkeypatch):
    """KAN-555: a machine's own topic must never get a test's notices. A test that wants one sets its own."""
    monkeypatch.delenv("OPERON_PHONE_NOTIFY_URL", raising=False)


@pytest.fixture(autouse=True)
def _no_machine_cost_cap(_process_settings_put_back, monkeypatch):
    """KAN-533: a shell's run cost cap must not reach a test. A test that wants one sets its own."""
    monkeypatch.delenv("MAX_RUN_COST_USD", raising=False)


@pytest.fixture
def load_env_files(monkeypatch):
    """KAN-644: for a test of .env loading itself, run it from a folder it made."""
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)


@pytest.fixture(autouse=True)
def _own_schedules(_process_settings_put_back, monkeypatch, tmp_path_factory):
    """KAN-556: no test reads, or starts a task from, the checkout's own .var/schedules.json."""
    if importlib.util.find_spec("operon.store.schedules") is None:
        return  # the red-test check runs this file over the base branch's code
    from operon.store import schedules

    path = tmp_path_factory.getbasetemp() / f"schedules-{uuid.uuid4().hex}.json"
    monkeypatch.setattr(schedules, "default_path", lambda: path)


@pytest.fixture(autouse=True)
def _fresh_key_state():
    from operon.core import paths

    paths.reset_key_state()
    yield
    paths.reset_key_state()


@pytest.fixture
def memory_keyring():
    previous = keyring.get_keyring()
    backend = _MemoryKeyring()
    keyring.set_keyring(backend)
    yield backend
    keyring.set_keyring(previous)


# Pre-import modules that test stubs (test_phase4_integration.py) replace via
# sys.modules.setdefault — ensures the real implementations are loaded first so
# stub injection is a no-op and doesn't break tests that depend on real behaviour.
import operon.agent.perception.screen_diff  # noqa: F401, E402


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register opt-in flags for tests that hit a live local server."""
    parser.addoption(
        "--live",
        action="store_true",
        default=False,
        help="Run tests that talk to a live local Operon server and may touch the real desktop/browser.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Document custom markers used by the suite."""
    config.addinivalue_line(
        "markers",
        "live_server: test requires --live or OPERON_RUN_LIVE_SERVER_TESTS=true and may exercise a real local server",
    )


@pytest.fixture(autouse=True)
def _reset_runtime():
    """Give the next test an empty runtime.

    Everything a test leaves on it (loops, the browser manager, the run on screen, a run's queued notes, operator settings)
    would leak into whichever test comes next. Many tests share the run id "run-1" (KAN-476).
    """
    from operon.core.runtime import reset_runtime

    yield
    reset_runtime()


@pytest.fixture(autouse=True)
def _sync_bg_writer():
    """Force bg_writer to write synchronously during tests.

    Ensures tests that assert Path(...).exists() immediately after a service
    call see the file without having to await a background thread.
    """
    from operon.store.background_writer import bg_writer
    bg_writer._sync = True
    yield
    bg_writer._sync = False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip other-OS tests (windows_only / linux_only); on pull request CI, deselect tests/ci_selection.py's list."""
    left = ci_selection.left_out_on_this_run()
    deselected = [item for item in items if ci_selection.is_left_out(item.nodeid, left)]
    if deselected:
        items[:] = [item for item in items if item not in deselected]
        config.hook.pytest_deselected(items=deselected)
    for item in items:
        if item.get_closest_marker("windows_only") and os.name != "nt":
            item.add_marker(pytest.mark.skip(reason="Windows-only test"))
        if item.get_closest_marker("linux_only") and sys.platform != "linux":
            item.add_marker(pytest.mark.skip(reason="Linux-only test"))
