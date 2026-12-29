"""KAN-553 on real Chromium: the password and card field check, and a run that leaves neither value in a file."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from operon.core import secret_text
from operon.executor.browser_structure import focused_field_is_secret

from .harness import TERMINAL, call, run_script, say
from .site import VIEWPORT

# Built from pieces so no scan reads it as a key.
WORD = "plum" + "Harbor" + "-77x"
CARD = "4111 1111" + " 1111 1111"

FIELDS = {
    "pw": '<input id="f" type="password">',
    "current": '<input id="f" type="text" autocomplete="current-password">',
    "cc": '<input id="f" autocomplete="section-a cc-number">',
    "cvc name": '<input id="f" name="cardCvc">',
    "placeholder": '<input id="f" placeholder="Card number">',
    "label": '<label for="f">Security code</label><input id="f">',
}
PLAIN = {
    "text": '<input id="f" name="city">',
    "button": '<button id="f">Card number</button>',
    "discard": '<input id="f" name="discard_note">',
}


@pytest.fixture
def _fresh_masker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())


@pytest.mark.asyncio
async def test_the_focused_field_check(chromium) -> None:
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()

        async def focused(html: str) -> bool:
            await page.set_content(html)
            await page.focus("#f")
            return await focused_field_is_secret(page)

        for name, html in FIELDS.items():
            assert await focused(html) is True, name
        for name, html in PLAIN.items():
            assert await focused(html) is False, name

        # Inside a shadow root, and inside a cross-origin frame (where card forms live).
        await page.set_content("<div id='host'></div>")
        await page.evaluate(
            "() => { const r = document.getElementById('host').attachShadow({mode: 'open'});"
            " r.innerHTML = '<input type=password>'; r.querySelector('input').focus(); }"
        )
        assert await focused_field_is_secret(page) is True
        await page.route("https://pay.test/**", lambda route: route.fulfill(
            content_type="text/html", body="<input id='f' autocomplete='cc-number'>"))
        await page.set_content("<input id='other'><iframe src='https://pay.test/form'></iframe>")
        await page.frame_locator("iframe").locator("#f").focus()
        assert await focused_field_is_secret(page) is True
        await page.focus("#other")
        assert await focused_field_is_secret(page) is False
        await browser.close()


PAGE = (
    "<style>input{position:absolute;left:40px;width:300px;height:30px}</style>"
    "<input type=password style='top:40px'><input autocomplete=cc-number style='top:140px'>"
)


class _Form(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(PAGE.encode())

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def form_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Form)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_a_run_saves_neither_the_password_nor_the_card(_fresh_masker, chromium, tmp_path, form_url) -> None:
    # The viewport is VIEWPORT; the model's coordinates are on a 0-1000 grid.
    def grid(x: int, y: int) -> dict:
        return {"x": x * 1000 // VIEWPORT[0], "y": y * 1000 // VIEWPORT[1]}

    script = [
        call("type_text_at", text=WORD, press_enter=False, **grid(100, 55)),
        call("type_text_at", text=CARD, press_enter=False, **grid(100, 155)),
        say("done"),
    ]
    result = await run_script(tmp_path, "Fill in both fields", script, start_url=form_url)

    assert result.status in TERMINAL
    assert [row["executed_action"]["success"] for row in result.trace()][:2] == [True, True]
    saved = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for root in (result.run_dir, tmp_path / "memory")
        for path in root.rglob("*")
        if path.is_file() and path.suffix != ".png"
    )
    assert "[secret]" in saved
    for value in (WORD, CARD, CARD.replace(" ", "")):
        assert value not in saved
    for step in (result.run_dir / "step_1", result.run_dir / "step_2"):
        assert (step / "private_screen").is_file()
        assert not list(step.glob("*.png"))
    assert not (result.run_dir / "step_3" / "before.png").exists()
