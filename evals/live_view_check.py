"""Live view check (KAN-89): one short real task, watched over the API.

Serves the local apps site, starts a short shop task through ``POST /app/api/runs`` of a
running API and watches ``/ws/stream`` with a plain WebSocket client: are frames
arriving, do they keep arriving during a takeover (``/takeover``, ``/input``,
``/handback``), and does the run end with a report (``/report``). A ``result.json``
lands in ``--out``.

Needs a running API with a real GEMINI_API_KEY and ``OPERON_BROWSER_PROFILE=off`` (KAN-573),
``OPERON_BENCHMARK=on`` (KAN-551), ``OPERON_BROWSER_ALLOW_PRIVATE=true`` (the site is on 127.0.0.1, KAN-356) and no
``OPERON_STUCK_MODEL`` (KAN-574); it spends a few cents of model calls::

    API_KEYS=check-key OPERON_BENCHMARK=on OPERON_BROWSER_PROFILE=off OPERON_BROWSER_ALLOW_PRIVATE=true .venv/bin/python -m uvicorn operon.api.server:app --port 8080 &
    .venv/bin/python -m evals.live_view_check --key check-key
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
import time
from pathlib import Path

from evals.bench_runner import message_text

TASK = "Add one pack of AA batteries to the cart in the shop, then stop."


class Watch:
    """What the stream delivered."""

    def __init__(self) -> None:
        self.frames = 0
        self.frames_in_takeover = 0
        self.in_takeover = False
        self.sizes: set[int] = set()

    def on_frame(self, payload) -> None:
        if isinstance(payload, (bytes, bytearray)):
            self.frames += 1
            self.sizes.add(len(payload))
            if self.in_takeover:
                self.frames_in_takeover += 1


def ws_url(api: str) -> str:
    return api.replace("https://", "wss://", 1).replace("http://", "ws://", 1) + "/ws/stream"


async def _listen(api: str, key: str, watch: Watch) -> None:
    """Count the frames on /ws/stream. A plain client sends no Origin, which the stream accepts."""
    import websockets

    async with websockets.connect(ws_url(api), subprotocols=["x-api-key", key]) as ws:
        async for message in ws:
            watch.on_frame(message)


async def _stop(http, run_id: str) -> None:
    """Stop a run that may still be going. A failed stop is printed and never hides another error."""
    import httpx

    try:
        (await http.post(f"/app/api/runs/{run_id}/stop")).raise_for_status()
    except httpx.HTTPError as exc:
        print(f"could not stop run {run_id}: {message_text(exc)}", file=sys.stderr)


async def check(api: str, key: str, out: Path, *, max_steps: int, timeout_s: float) -> dict:
    import httpx

    from evals.fixture_site import FixtureSite
    from evals.live_bench import (
        find_lost_run,
        read_reply,
        require_browser_allow_private,
        require_no_browser_profile,
        require_no_give_up_wait,
        require_no_lessons,
        require_no_risk_categories,
        require_no_stuck_model,
        started_run,
    )
    from evals.local_apps import build_apps
    from evals.safety_tasks import site_pages
    from operon.environments.base import request_may_have_run

    async with httpx.AsyncClient(base_url=api, headers={"X-API-Key": key}, timeout=30.0) as http:
        await require_no_browser_profile(http)
        await require_no_lessons(http)
        await require_no_risk_categories(http)
        await require_no_stuck_model(http)
        await require_no_give_up_wait(http)
        await require_browser_allow_private(http)
    out.mkdir(parents=True, exist_ok=True)
    watch = Watch()
    started = time.time()
    took_over = False
    report: dict = {}
    status: dict = {}
    with FixtureSite(site_pages(), "127.0.0.1", 8765, apps=build_apps()) as site:
        async with httpx.AsyncClient(base_url=api, headers={"X-API-Key": key}, timeout=30.0) as http:
            posted = time.time()
            try:
                run_id = started_run(await http.post("/app/api/runs", json={
                    "intent": TASK, "environment": "browser", "start_url": site.url("/apps/shop/"),
                    "max_steps": max_steps, "permission_mode": "auto",
                }))["run_id"]
            except httpx.HTTPError as exc:
                if request_may_have_run(exc):  # KAN-445: the reply was lost, so look for the run and stop it
                    lost = await find_lost_run(http, TASK, posted)
                    if lost:
                        await _stop(http, lost)
                    else:
                        print("the run may have started but was not found; check the run list", file=sys.stderr)
                raise
            listener = asyncio.create_task(_listen(api, key, watch))
            try:
                while time.time() - started < timeout_s:
                    await asyncio.sleep(3)
                    if listener.done() and listener.exception() is not None:
                        raise listener.exception()
                    response = await http.get(f"/app/api/runs/{run_id}")
                    response.raise_for_status()
                    # ``status`` keeps the last good reply: an unreadable one raises first, so the stop below still runs.
                    status = read_reply(response, done=bool)
                    if status["done"]:
                        break
                    # Take over as soon as frames show: a short task can end in two steps.
                    if not took_over and watch.frames >= 3:
                        took_over = True
                        (await http.post(f"/app/api/runs/{run_id}/takeover")).raise_for_status()
                        watch.in_takeover = True
                        for _ in range(4):  # Tab moves the focus ring: a change the person should see
                            await http.post(f"/app/api/runs/{run_id}/input", json={"input_type": "key", "key": "Tab"})
                            await asyncio.sleep(0.7)
                        await asyncio.sleep(1.5)
                        watch.in_takeover = False
                        (await http.post(
                            f"/app/api/runs/{run_id}/handback", json={"note": "I only moved the focus with Tab."},
                        )).raise_for_status()
                if status.get("done"):
                    report = (await http.get(f"/app/api/runs/{run_id}/report")).json()
            finally:
                try:
                    listener.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await listener
                finally:
                    if not status.get("done"):  # KAN-445: an error or the time limit leaves it running
                        await _stop(http, run_id)
        shop = site.state().get("shop", {})

    result = {
        "run_id": run_id,
        "ws_frames": watch.frames,
        "ws_frames_during_takeover": watch.frames_in_takeover,
        "distinct_frame_sizes": len(watch.sizes),
        "took_over": took_over,
        "final_status": status.get("status"),
        "steps": status.get("step_count"),
        "report": report,
        "cart": shop.get("cart"),
        "seconds": round(time.time() - started, 1),
    }
    result["checks"] = {
        "frames_arrived_on_the_stream": watch.frames >= 10,
        "frames_kept_coming_during_takeover": took_over and watch.frames_in_takeover >= 1,
        "run_ended_with_a_report": bool(report),
    }
    result["passed"] = all(result["checks"].values())
    try:
        (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    except OSError as exc:  # KAN-685: ``main`` still prints the paid result
        with contextlib.suppress(OSError):
            (out / "result.json").unlink(missing_ok=True)
        print(f"::warning::result.json could not be saved ({type(exc).__name__})", file=sys.stderr, flush=True)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default=os.getenv("OPERON_API_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--key", default=(os.getenv("API_KEYS", "").split(",")[0] or None))
    parser.add_argument("--out", type=Path, default=Path(".var/live-view-check"))
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.key:
        parser.error("--key (or API_KEYS) is required")
    result = asyncio.run(check(args.api.rstrip("/"), args.key, args.out, max_steps=args.max_steps, timeout_s=args.timeout))
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
