"""FastAPI application bootstrap for the Operon browser and desktop agent."""

import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from operon import __version__
from operon.core.code_version import code_version
from operon.core.paths import dotenv_file, runs_dir
from operon.core.run_logging import mask_console_handlers
from operon.core.runtime import current_runtime
from operon.core.secret_text import error_for_api, mask_for_api
from operon.core.settings import Settings, check_startup_settings, get_settings

logger = logging.getLogger(__name__)


_SWEEP_EVERY_S = 24 * 60 * 60.0


async def _sweep_daily(settings: Settings) -> None:
    """The retention sweep once a day while the server runs, off the event loop (KAN-552)."""
    from operon.store.cleanup import retention_sweep

    while True:
        await asyncio.sleep(_SWEEP_EVERY_S)
        await asyncio.to_thread(retention_sweep, settings, ended_only=True)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Run startup checks: config validation (fail-fast) + bounded runs/ retention sweep."""
    # KAN-626: again here, for a server that set up its own console handlers after the app was built.
    mask_console_handlers()
    # 1. Settings validation (KAN-157) — fail fast on typos like
    # OPERON_BROWSER_BACKEND=conputer_use or BROWSER_WIDTH=wide; settings that fall
    # back to their default are logged as warnings.
    settings = check_startup_settings()
    current_runtime().shutting_down = False  # a new start in a process that already shut one down
    # KAN-566: run stores are built on the first request, so read the running code's commit now.
    await asyncio.to_thread(code_version)

    # 2. Retention sweep — runs/ would otherwise grow forever. OPERON_RUNS_RETAIN_DAYS (14) for run
    # folders, OPERON_SCREENSHOTS_RETAIN_DAYS (7) for screenshots and recordings; -1 disables each.
    from operon.store.cleanup import retention_sweep

    retention_sweep(settings)

    # 2b. Runs the last process left in flight are flagged interrupted (KAN-80). Never
    # resumed here: the screen may have changed, and a desktop run would take the mouse.
    if settings.checkpoints:
        try:
            from operon.store.checkpoints import mark_interrupted_runs

            mark_interrupted_runs(runs_dir(), min_age_s=120.0)  # owner files decide; age only for older runs
        except Exception as exc:
            logger.warning("interrupted-run scan skipped: %s", exc)

    # 3. A run environment other than the live desktop (KAN-80) boots its machine now,
    # off the event loop, so the first desktop task doesn't wait for it.
    from operon.environments import DEFAULT_ENVIRONMENT, environment_name

    if environment_name() != DEFAULT_ENVIRONMENT and _starts_at_boot():
        from operon.api.runtime.loops import desktop_provider

        try:
            await asyncio.to_thread(desktop_provider)
        except Exception as exc:
            # The API still serves browser tasks; desktop tasks report this error.
            logger.error("environment %r did not start: %s", environment_name(), exc)

    # KAN-557: the phone's own port, only with OPERON_REMOTE on. It runs before the main port is bound, so it stays
    # closed on the port the launcher named (runtime.api_port); plain uvicorn names none.
    remote = None
    if settings.remote:
        from operon.api.remote.server import start_remote_server

        remote = await start_remote_server(settings)

    background = [asyncio.create_task(_sweep_daily(settings))]
    if not settings.test_safe_mode:  # KAN-556: start scheduled tasks while the server runs
        from operon.api.scheduler import Scheduler

        background.append(asyncio.create_task(Scheduler().run_forever()))
    yield
    if remote is not None:
        await remote.stop()
    for task in background:
        task.cancel()
    for task in background:
        with suppress(asyncio.CancelledError):
            await task

    # Shutdown: release executor-held OS resources so they don't outlive the
    # server — the browser executor's persistent Chromium + Playwright, and the
    # desktop executor's still-active screen recorders + launched child apps.
    # Each executor exposes a uniform aclose(); we only touch loops that were
    # actually built (iter_built_executors never triggers lazy construction).
    # Then the desktop environment provider stops its machine (KAN-80).
    from operon.api.runtime.loops import close_built_runtime

    await close_built_runtime()


def _starts_at_boot() -> bool:
    """Whether the run environment is started at API boot. A billed one (an Azure VM)
    is not: it starts on the first desktop run (``desktop_provider()`` starts it then),
    so a server that only serves browser tasks never bills for a machine."""
    from operon.environments import environment_name, get_provider

    try:
        billed = get_provider().billed
    except ValueError:  # an unknown name is reported by the start below, as before
        return True
    if billed:
        logger.info("environment %r is billed: it starts on the first desktop run, not at boot", environment_name())
        return False
    return True


async def _validation_error(_request: Request, exc: Exception) -> JSONResponse:
    """The 422 answer without what was sent (KAN-430): FastAPI's own repeats ``input`` and ``ctx``, which
    can hold a typed password or hint. ``loc`` can name a key the client chose, so it is masked too."""
    assert isinstance(exc, RequestValidationError)
    detail = [
        {
            "type": error["type"],
            "loc": [mask_for_api(part) if isinstance(part, str) else part for part in error["loc"]],
            "msg": error_for_api(error["msg"]),
        }
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": detail})


async def _desktop_busy(_request: Request, exc: Exception) -> JSONResponse:
    """409 for a desktop task while another has the desktop (KAN-645): ``detail`` stays text, as every reader
    expects, and ``run_id`` names the other run so the page can link to it."""
    from operon.api.frontdoor import (
        DesktopBusy,  # at call time: importing this module stays light
    )

    assert isinstance(exc, DesktopBusy)
    content = {"detail": str(exc)}
    if exc.run_id:
        content["run_id"] = exc.run_id
    return JSONResponse(status_code=exc.status, content=content)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    from operon.core.paths import real_environment
    from operon.core.run_logging import ensure_console_tag

    ensure_console_tag()  # KAN-257: console lines carry the run tag under plain `python -m uvicorn` too
    real = real_environment()  # the first snapshot of this process when `operon serve` already loaded
    load_dotenv(dotenv_file(), override=True)
    from operon.core.paths import load_stored_keys, load_user_env

    load_user_env()  # the optional per-user key file (~/.operon/operon.env); never overrides .env or the environment
    load_stored_keys(real)  # KAN-186: credential store beats .env; the real environment beats both

    from operon.api.auth import (
        TrustedHostMiddleware,
        api_key_file,
        configured_api_keys,
        configured_cors_origins,
        require_api_key,
    )
    from operon.api.frontdoor import DesktopBusy
    from operon.api.routes import router
    from operon.api.routes.runroom import router as runroom_router
    from operon.api.ws_stream import router as ws_router

    app = FastAPI(
        title="Operon",
        version=__version__,
        description="Operate any interface with a vision-driven computer-use engine.",
        lifespan=_lifespan,
    )
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(DesktopBusy, _desktop_busy)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(configured_cors_origins()),
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # Outermost: a request for a host name other than loopback (or one listed in
    # OPERON_ALLOWED_HOSTS) is refused before routing, which blocks DNS rebinding.
    app.add_middleware(TrustedHostMiddleware)
    # API-key auth: enforced on every HTTP route except /health. The key is API_KEYS,
    # or one generated now into .var/api-key; OPERON_ALLOW_UNAUTHENTICATED turns it off.
    if not configured_api_keys():
        logger.warning(
            "API authentication is DISABLED (OPERON_ALLOW_UNAUTHENTICATED is set). Any client "
            "that can reach this server can drive the agent."
        )
    elif not get_settings().api_keys:
        logger.info("API_KEYS not set: clients must send the key in %s as X-API-Key", api_key_file())
    app.include_router(router, dependencies=[Depends(require_api_key)])
    # The Run room page carries no secret: it reads the key from its URL fragment (KAN-389).
    app.include_router(runroom_router)
    app.include_router(ws_router)

    return app


app = create_app()
