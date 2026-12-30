"""The Run room page (KAN-389): served without a key, carries no key, the API behind it still needs one."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from operon.api.routes import runroom
from operon.api.server import create_app
from operon.models import task_model

_KEY = "runroom-test-key-0123456789abcdef"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("API_KEYS", _KEY)
    monkeypatch.delenv("OPERON_ALLOW_UNAUTHENTICATED", raising=False)
    return TestClient(create_app())


def _assert_page_headers(resp) -> None:
    csp = resp.headers["content-security-policy"]
    for part in ("default-src 'self'", "script-src 'self'", "style-src 'self'", "frame-ancestors 'none'",
                 "base-uri 'none'", "form-action 'self'"):
        assert part in csp
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert resp.headers["cache-control"] == "no-store"


def test_the_page_is_served_without_a_key(client: TestClient) -> None:
    for path in ("/app", "/app/runs/run-123"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/html")
        assert 'placeholder="Describe a task"' in resp.text
        assert 'id="steps"' in resp.text and 'id="composer"' in resp.text
        assert "Operon can make mistakes. Watch it and step in if needed." in resp.text
        _assert_page_headers(resp)


def test_a_bad_run_id_is_refused(client: TestClient) -> None:
    assert client.get("/app/runs/..%2Fetc").status_code == 404
    assert client.get("/app/runs/" + "a" * 300).status_code == 404
    assert client.get("/app/runs/has space").status_code == 404


def test_only_the_listed_assets_are_served(client: TestClient) -> None:
    for name, kind in (("runroom.css", "text/css"), ("runroom.js", "text/javascript")):
        resp = client.get(f"/app/static/{name}")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith(kind)
        _assert_page_headers(resp)
    for bad in ("nope.js", "..%2Fserver.py", "%2e%2e/server.py", "index.html", "runroom.js/x"):
        assert client.get(f"/app/static/{bad}").status_code == 404


def test_no_served_file_holds_the_api_key(client: TestClient) -> None:
    for path in ("/app", "/app/runs/run-1", "/app/static/runroom.css", "/app/static/runroom.js"):
        assert _KEY not in client.get(path).text
    for name in runroom._ASSETS:
        assert _KEY not in (runroom.ASSET_DIR / name).read_text(encoding="utf-8")


def test_the_run_api_still_needs_the_key(client: TestClient) -> None:
    assert client.get("/app/api/runs").status_code == 401
    assert client.post("/app/api/runs", json={"intent": "x"}).status_code == 401
    assert client.get("/app/api/runs", headers={"X-API-Key": _KEY}).status_code == 200


def test_the_assets_ship_as_package_data() -> None:
    import tomllib

    root = Path(__file__).resolve().parents[2]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    globs = config["tool"]["setuptools"]["package-data"]["operon"]
    for name in runroom._ASSETS:
        assert (runroom.ASSET_DIR / name).is_file()
        relative = (runroom.ASSET_DIR / name).relative_to(root / "src" / "operon").as_posix()
        assert any(Path(relative).match(pattern) for pattern in globs), relative


def test_the_defaults_say_what_an_unnamed_task_gets_and_need_the_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KAN-581: the page shows the server's real permission mode and desktop, never a guess."""
    assert client.get("/app/api/defaults").status_code == 401
    monkeypatch.delenv("OPERON_PERMISSION_MODE", raising=False)
    monkeypatch.delenv("OPERON_ENVIRONMENT", raising=False)
    for name in ("OPERON_BROWSER_MODEL", "OPERON_DESKTOP_MODEL", "OPERON_BROWSER_BACKEND", "OPERON_DESKTOP_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    headers = {"X-API-Key": _KEY}
    answer = client.get("/app/api/defaults", headers=headers).json()
    assert [len(rows) for rows in answer.pop("abilities").values()] == [26, 26]  # KAN-639
    assert answer == {
        "permission_mode": "risky", "desktop": "live",
        "models": {"browser": "gemini-3.5-flash-lite", "desktop": "gemini-3.5-flash-lite"},
        "model_choice": {"browser": task_model.options("browser"), "desktop": task_model.options("desktop")},
    }
    monkeypatch.setenv("OPERON_PERMISSION_MODE", "auto")
    assert client.get("/app/api/defaults", headers=headers).json()["permission_mode"] == "auto"


def test_the_pages_fonts_are_served_from_here_and_ship_with_their_licences(client: TestClient) -> None:
    """KAN-581: no other site is asked for a font."""
    import tomllib

    css = client.get("/app/static/runroom.css").text
    root = Path(__file__).resolve().parents[2]
    globs = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"][
        "package-data"]["operon"]
    names = re.findall(r'url\("/app/static/([^"]+)"\)', css)
    assert len(names) == 4 and len(set(names)) == 4
    for name in names:
        resp = client.get(f"/app/static/{name}")
        assert resp.status_code == 200 and resp.headers["content-type"] == "font/woff2"
        assert resp.content[:4] == b"wOF2"
        _assert_page_headers(resp)
    fonts = runroom.ASSET_DIR / "fonts"
    shipped = names + ["inter-LICENSE.txt", "space-grotesk-LICENSE.txt"]
    for name in shipped:
        assert (fonts / name).is_file(), name
        relative = (fonts / name).relative_to(root / "src" / "operon").as_posix()
        assert any(Path(relative).match(pattern) for pattern in globs), relative
    for licence in shipped[4:]:
        assert "SIL Open Font License" in (fonts / licence).read_text(encoding="utf-8")


def test_the_page_builds_no_html_from_text() -> None:
    script = (runroom.ASSET_DIR / "runroom.js").read_text(encoding="utf-8")
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert banned not in script
    for name in ("index.html", "runroom.css", "runroom.js"):
        text = (runroom.ASSET_DIR / name).read_text(encoding="utf-8")
        assert "http://" not in text and "https://" not in text and "//cdn" not in text


def test_a_task_can_be_scheduled_from_the_page(client: TestClient) -> None:
    """KAN-556: the form has the date, the weekly box and the list, and Schedule saves instead of starting."""
    html = client.get("/app").text
    for needle in ('id="schedule-on"', 'type="datetime-local"', 'id="schedule-weekly"', 'id="scheduled-list"'):
        assert needle in html
    js = client.get("/app/static/runroom.js").text
    assert 'addEventListener("submit", submitTask)' in js
    schedule = js[js.index("function scheduleTask"):js.index("// ---- files or a folder")]
    assert "Files and folders cannot be scheduled" in schedule and '"/app/api/runs"' not in schedule


def test_the_intent_check_pause_has_its_own_words() -> None:
    script = (runroom.ASSET_DIR / "runroom.js").read_text(encoding="utf-8")
    assert re.search(r"CATEGORY_WORDS\s*=\s*\{[^}]*\bintent:", script)


def test_the_control_button_and_banner_are_in_the_page(client: TestClient) -> None:
    """KAN-392: the live view header carries Control, the banner says who drives, and no markup is inline."""
    html = client.get("/app").text
    for needle in ('id="control-btn"', 'id="control-banner"', 'id="control-hint"', 'tabindex="-1"'):
        assert needle in html
    js = client.get("/app/static/runroom.js").text
    assert "/takeover" in js and "/handback" in js and "/input" in js
    assert "style=" not in html and "onclick" not in html


def test_control_drives_on_live_view_hands_back_with_a_note_and_types_altgr(client: TestClient) -> None:
    """KAN-392 look-alike fixes, as far as the script text shows them (the browser e2e runs the behaviour)."""
    js = client.get("/app/static/runroom.js").text
    assert 'environment !== "desktop"' not in js
    assert "lastRun.live_view" in js
    assert 'body = { note: text }' in js
    assert "AltGraph" in js
    # Codex on #538: Hand back waits for queued /input, otherwise those clicks and keys are dropped.
    hand = js[js.index("function toggleControl"):js.index("function sendInput")]
    assert "control.queue" in hand and "flushPointer()" in hand
    # Codex on #538: a later draft stays, a double-click is one dblclick, and Ctrl+Escape leaves the live view.
    assert "input.value.trim() === text" in hand and "currentRunId === runId" in hand
    assert 'waiting ? "dblclick" : "click"' in js and "ev.detail >= 2" in js
    assert 'ev.key === "Escape" && ev.ctrlKey' in js and "Ctrl+Escape" in js
    # Codex on #538: a delayed click stays on its run, a second click is kept, and a key waits for the click.
    assert "control.clickRunId = currentRunId" in js and "currentRunId === runId" in js
    keys = js[js.index('keys.addEventListener("keydown"'):js.index('img.addEventListener("wheel"')]
    assert "flushPointer()" in keys


def test_the_live_view_has_an_editable_capture_field_that_types_committed_ime_text(client: TestClient) -> None:
    """KAN-392: an image cannot take composition, so keys and IME text go through an editable field in the live box."""
    html = client.get("/app").text
    box = html[html.index('id="live-box"'):]
    assert 'id="live-keys"' in box[:box.index('id="live-note"')]
    assert "<textarea" in html and 'tabindex="-1"' in html
    css = client.get("/app/static/runroom.css").text
    live_keys = css[css.index(".live-keys {"):].split("}")[0]
    assert "opacity: 0" in live_keys and "pointer-events: none" in live_keys and "resize: none" in live_keys
    js = client.get("/app/static/runroom.js").text
    assert 'img.addEventListener("keydown"' not in js[js.index("function initControl"):]
    comp = js[js.index('keys.addEventListener("compositionend"'):js.index('img.addEventListener("wheel"')]
    assert 'input_type: "type"' in comp and "flushPointer()" in comp and "ev.data" in comp
    assert 'keys.addEventListener("input"' not in js
