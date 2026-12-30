"""The Run room page (KAN-389): one local page to start a run and watch it.

The page carries no secret, so these routes sit outside the API-key dependency. The page reads
the key from its URL fragment (``operon open`` puts it there), keeps it in the browser, and sends
it on every call to ``/app/api`` and ``/observer/api``, which stay behind the key. Only a fixed
list of asset files is served, so no path from the URL ever reaches the file system.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Response, status

from operon.api.dependencies import validate_run_id

router = APIRouter()

ASSET_DIR = Path(__file__).resolve().parent.parent / "runroom"
# Each name maps to a fixed file and type, so the name from the URL is only a lookup key: it never
# becomes part of a path.
_ASSETS: dict[str, tuple[Path, str]] = {
    "index.html": (ASSET_DIR / "index.html", "text/html; charset=utf-8"),
    "runroom.css": (ASSET_DIR / "runroom.css", "text/css; charset=utf-8"),
    "runroom.js": (ASSET_DIR / "runroom.js", "text/javascript; charset=utf-8"),
}

# The page's own fonts, so it asks no other site for them. Their licence files ship beside them.
_FONTS: dict[str, tuple[Path, str]] = {
    f"{name}.woff2": (ASSET_DIR / "fonts" / f"{name}.woff2", "font/woff2")
    for name in ("inter-latin", "inter-latin-ext", "space-grotesk-latin", "space-grotesk-latin-ext")
}

# Same-origin only. The live view is a same-origin WebSocket and blob images; nothing is inline.
_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob: data:; connect-src 'self'; style-src 'self'; "
        "script-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


def _asset(name: str) -> Response:
    asset = _ASSETS.get(name) or _FONTS.get(name)
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    path, media_type = asset
    try:
        body = path.read_bytes()
    except OSError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found") from None
    return Response(content=body, media_type=media_type, headers=_HEADERS)


@router.get("/app", include_in_schema=False)
async def run_room() -> Response:
    return _asset("index.html")


@router.get("/app/runs/{run_id}", include_in_schema=False)
async def run_room_run(run_id: str) -> Response:
    validate_run_id(run_id)  # a bad id is a 404; the page itself reads the id from its address
    return _asset("index.html")


@router.get("/app/runs/{run_id}/compare", include_in_schema=False)
async def run_room_compare(run_id: str) -> Response:
    validate_run_id(run_id)
    return _asset("index.html")


@router.get("/app/runs/{run_id}/compare/{other_id}", include_in_schema=False)
async def run_room_compare_with(run_id: str, other_id: str) -> Response:
    validate_run_id(run_id)
    validate_run_id(other_id)
    return _asset("index.html")


@router.get("/app/static/{name}", include_in_schema=False)
async def run_room_static(name: str) -> Response:
    if name == "index.html":  # the page has its own addresses
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    return _asset(name)
