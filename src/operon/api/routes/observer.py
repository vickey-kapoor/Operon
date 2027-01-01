"""Observer and artifact routes."""

from __future__ import annotations

import asyncio
import mimetypes

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import FileResponse, Response

from operon.agent.policy.trust_gate import make_trust_gate
from operon.api.dependencies import (
    desktop_loop_holds_run,
    get_agent_loop,
    validate_run_id,
)
from operon.api.observer import (
    artifact_is_secret,
    artifact_path_for_request,
    build_run_bundle,
    cleaned_artifact,
    list_runs,
    load_run_snapshot,
    reconcile_orphaned_browser_run,
    saved_as_running,
)
from operon.api.run_export import EXPORT_WITHHELD, needs_cleaning
from operon.api.run_usage import usage_dashboard
from operon.api.runtime import loops as _loops
from operon.api.ws_stream import _held_record
from operon.core.runtime import current_runtime
from operon.core.secret_text import mask_for_api
from operon.core.settings import get_settings
from operon.core.vault import SecretError
from operon.models.common import RunStatus
from operon.store.background_writer import bg_writer

router = APIRouter()


def _executor_of_run(run_id: str):
    """The executor that holds ``run_id``'s browser: a parallel run's own, else the shared one."""
    own = _loops.loop_for_run(run_id)
    return (own if own is not None else get_agent_loop()).executor


async def _reconcile(run_id: str, current_url: str | None) -> None:
    """Mark a browser run whose page is gone as interrupted, unless this process knows it stopped running.

    KAN-686: that run's last save may still be queued or have been lost, so the file can show it as running.
    A lost save is saved again here. No await before the look in memory: nothing may change between the
    caller's page read and it."""
    if current_url is None:
        record = current_runtime().stopped_saved_runs.get(run_id)
        if record is not None:
            store = _loops.desktop_read_view().run_store
        else:
            own = _loops.loop_for_run(run_id)
            loop = own if own is not None else get_agent_loop()
            record = _held_record(run_id, loop)
            if record is not None and record.status is not RunStatus.RUNNING:
                store = loop.run_store
            else:
                record = None
        if record is not None:
            await bg_writer.flush()  # a queued save lands
            if saved_as_running(run_id):
                # The save was lost. No await between that read and this save. If the disk still refuses it,
                # the page shows "running" and the next look tries again.
                await store.save_state(record)
                await bg_writer.flush()
            return
    reconcile_orphaned_browser_run(run_id, has_live_session=current_url is not None)


@router.get("/observer/api/runs")
async def observer_runs(limit: int = Query(default=20, ge=1, le=100)) -> dict:
    """Return recent local runs for the observer sidebar."""
    # KAN-192: the directory scan blocks the live view if it runs on the event loop.
    recent_runs = await asyncio.to_thread(list_runs, limit=limit)
    for run in recent_runs:
        if run["status"] != RunStatus.RUNNING.value or desktop_loop_holds_run(run["run_id"]):
            # A live desktop run has no browser page, which is not a sign it died.
            continue
        executor = _executor_of_run(run["run_id"])
        if hasattr(executor, "current_url_for_run"):
            current_url = await executor.current_url_for_run(run["run_id"])
            await _reconcile(run["run_id"], current_url)
    # KAN-192: the second listing (per-run usage) is the same slow scan.
    return {"runs": await asyncio.to_thread(list_runs, limit=limit)}


@router.get("/observer/api/run/{run_id}")
async def observer_run(run_id: str) -> dict:
    """Return the current observer snapshot for one run."""
    validate_run_id(run_id)
    current_url = None
    executor = _executor_of_run(run_id)
    if hasattr(executor, "current_url_for_run"):
        current_url = await executor.current_url_for_run(run_id)
    if not desktop_loop_holds_run(run_id):
        # A live desktop run has no browser page, which is not a sign it died.
        await _reconcile(run_id, current_url)
    try:
        # KAN-192: a full replay blocks the live view if it runs on the event loop.
        snapshot = await asyncio.to_thread(load_run_snapshot, run_id)
    except (FileNotFoundError, OSError):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found") from None
    snapshot["run"]["current_url"] = mask_for_api(current_url)
    return snapshot


@router.get("/observer/api/usage")
async def observer_usage(limit: int = Query(default=500, ge=1, le=2000)) -> dict:
    """Return aggregated model usage and cost estimates across recent runs."""
    # KAN-192: usage across up to 2000 runs blocks the live view on the event loop.
    return await asyncio.to_thread(usage_dashboard, limit=limit)


@router.get("/observer/api/settings")
async def observer_settings() -> dict:
    """Settings that change how runs behave, as this server sees them (env plus ``.env``).
    The benchmarks record ``trust_gate`` so a gate-on run is never compared with gate-off ones,
    and ``tools`` (RFC 0002) so a run with tools is never compared with one without. The live benchmark
    refuses browser tasks when ``browser_profile`` is on (KAN-573), every task when ``lessons`` is on (KAN-572),
    any run when ``stuck_model`` is on (KAN-574), ``wait_before_giving_up`` (KAN-634), or ``trust_categories``
    (KAN-551), any run unless ``fresh_look`` is "watch" (KAN-537), and browser tasks on a local site when
    ``browser_allow_private`` is off (KAN-356)."""
    from operon.agent.tools import enabled_tools

    gate = make_trust_gate()
    return {
        "trust_gate": "on" if gate.enabled else "off",
        "trust_categories": "on" if gate.enabled and gate.categories else "off",
        "tools": ",".join(enabled_tools()) or "off",
        "browser_profile": "on" if get_settings().browser_profile else "off",
        "browser_allow_private": "on" if get_settings().browser_allow_private else "off",
        "lessons": "on" if get_settings().lessons else "off",
        "fresh_look": get_settings().fresh_look,
        "stuck_model": "on" if get_settings().stuck_model else "off",
        "wait_before_giving_up": "on" if get_settings().wait_before_giving_up else "off",
    }


@router.get("/observer/api/artifact")
async def observer_artifact(path: str = Query(..., min_length=1)) -> Response:
    """Serve a local artifact from the runs directory."""
    try:
        artifact_path = artifact_path_for_request(path)
    except FileNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found") from None
    except ValueError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid artifact path") from None
    if await asyncio.to_thread(artifact_is_secret, artifact_path):
        # KAN-409: a file the export drops for a secret step is "not found", so it does not confirm it exists.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found")
    if not needs_cleaning(artifact_path):
        return FileResponse(artifact_path)
    # KAN-422: text and JSON are served masked, as the cleaned export holds them; the cleaned bytes are returned,
    # nothing is written into the run folder. A file that cannot be cleaned or judged is not found.
    cleaned = await asyncio.to_thread(cleaned_artifact, artifact_path)
    if cleaned is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found")
    media_type = mimetypes.guess_type(artifact_path.name)[0] or "application/octet-stream"
    return Response(content=cleaned, media_type=media_type)


@router.get("/observer/api/export/{run_id}")
async def observer_export_run(run_id: str, raw: bool = Query(default=False)) -> Response:
    """Download a zip bundle of run artifacts. Cleaned by default (KAN-103); ``?raw=true`` skips cleaning."""
    validate_run_id(run_id)
    try:
        # KAN-192: zipping a run blocks the live view if it runs on the event loop.
        bundle = await asyncio.to_thread(build_run_bundle, run_id, raw=raw is True)
    except FileNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found") from None
    except SecretError:
        # KAN-414: a stored secret that cannot be read means the cleaned export cannot be made safe, so no zip
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=EXPORT_WITHHELD,
        ) from None
    headers = {"Content-Disposition": f'attachment; filename="{run_id}.zip"'}
    return Response(content=bundle, media_type="application/zip", headers=headers)


@router.get("/observer/api/live-browser/{run_id}")
async def observer_live_browser(run_id: str) -> Response:
    """Return a fresh PNG frame from an active browser-native run."""
    validate_run_id(run_id)
    executor = _executor_of_run(run_id)
    if not hasattr(executor, "live_frame_png"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Live browser view not available") from None
    png_bytes = await executor.live_frame_png(run_id)
    if png_bytes is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Active browser session not found") from None
    return Response(content=png_bytes, media_type="image/png")
