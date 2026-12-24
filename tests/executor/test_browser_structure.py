"""BrowserStructureBackend on real headless Chromium with set_content pages (KAN-271)."""

from __future__ import annotations

import asyncio
import os

import pytest

from operon.agent.structure.backend import RawControl
from operon.agent.structure.registry import backend_of
from operon.agent.structure.runner import StructureRunner
from operon.core import vault
from operon.executor.browser_native import NativeBrowserExecutor
from operon.executor.browser_structure import (
    MAX_CONTROLS,
    NAME_LIMIT,
    BrowserStructureBackend,
)

HTML = """<!doctype html><title>Form page</title><body>
<a href="#next" id=lnk onclick="document.title='clicked'">Go next</a>
<button id=b1 onclick="document.title='first'">Save</button>
<button id=b2 onclick="document.title='second'">Save</button>
<label for=nm>Your name</label><input id=nm type=text>
<input id=pw type=password aria-label="Secret" value="hunter2">
<label><input id=cb type=checkbox> Agree</label>
<select id=sel aria-label="Size"><option>Small</option><option value=lg>Large</option></select>
<button style="display:none">Hidden one</button>
<button aria-hidden="true">Aria hidden</button>
<div role="combobox" aria-label="Fancy">pick</div>
</body>"""


@pytest.fixture
async def backend():
    pw_mod = pytest.importorskip("playwright.async_api")
    async with pw_mod.async_playwright() as pw:
        try:
            browser = await pw.chromium.launch()
        except Exception as exc:
            # CI's Chromium job sets this, so a missing browser there fails instead of hiding these tests.
            unavailable = pytest.fail if os.environ.get("OPERON_E2E_REQUIRE_BROWSER") else pytest.skip
            unavailable(f"Chromium unavailable: {exc}")
        page = await browser.new_page()
        await page.set_content(HTML)

        class _Ex:
            async def _current_page(self):
                return be.page

            async def settle_now(self, delay):
                return None

            dialog = False

            def _dialog_pending(self):
                return self.dialog

        ex = _Ex()
        be = BrowserStructureBackend(ex)
        be.ex = ex
        be.page = page
        yield be
        await browser.close()


def _find(snapshot, role, name, n=0):
    return [c for c in snapshot.controls if c.role == role and c.name == name][n]


async def test_read_lists_roles_names_and_skips_hidden(backend):
    snap = await backend.read()
    assert "|Form page|" in snap.window and not snap.truncated
    assert _find(snap, "link", "Go next")
    assert _find(snap, "textbox", "Your name")
    assert _find(snap, "checkbox", "Agree")
    size = _find(snap, "combobox", "Size")
    assert size.options == ("Small", "Large") and size.value == "Small"
    assert _find(snap, "combobox", "Fancy - pick")
    names = {c.name for c in snap.controls}
    assert "Hidden one" not in names and "Aria hidden" not in names
    assert all(c.bounds and c.bounds[2] > 0 for c in snap.controls)


async def test_password_value_is_never_returned(backend):
    snap = await backend.read()
    pw = _find(snap, "textbox", "Secret")
    assert pw.value is None and "password" in pw.states
    assert all("hunter2" not in repr(c) for c in snap.controls)


async def test_handles_are_stable_and_distinct_for_duplicates(backend):
    first = await backend.read()
    second = await backend.read()
    assert [c.handle for c in first.controls] == [c.handle for c in second.controls]
    a, b = _find(first, "button", "Save", 0), _find(first, "button", "Save", 1)
    assert a.handle != b.handle


async def test_click_changes_the_page(backend):
    snap = await backend.read()
    result = await backend.act(_find(snap, "button", "Save", 1), "click", None)
    assert result.ok, result.note
    assert await backend.page.title() == "second"
    assert "|second|" in (await backend.read()).window


async def test_type_fills_and_select_picks(backend):
    snap = await backend.read()
    assert (await backend.act(_find(snap, "textbox", "Your name"), "type", "Ada")).ok
    assert (await backend.act(_find(snap, "combobox", "Size"), "select", "Large")).ok
    assert (await backend.act(_find(snap, "checkbox", "Agree"), "click", None)).ok
    after = await backend.read()
    assert _find(after, "textbox", "Your name").value == "Ada"
    assert _find(after, "combobox", "Size").value == "Large"
    assert "checked" in _find(after, "checkbox", "Agree").states


async def test_aria_combobox_select_fails_with_a_note(backend):
    snap = await backend.read()
    result = await backend.act(_find(snap, "combobox", "Fancy - pick"), "select", "x")
    assert not result.ok and "native select" in result.note


async def test_act_on_a_removed_element_fails(backend):
    snap = await backend.read()
    target = _find(snap, "link", "Go next")
    await backend.page.evaluate("document.getElementById('lnk').remove()")
    result = await backend.act(target, "click", None)
    assert result.ok is False and "gone" in result.note


async def test_truncates_at_the_cap_and_keeps_viewport_controls_first(backend):
    buttons = "".join(f'<button>B{i}</button><br>' for i in range(MAX_CONTROLS + 20))
    await backend.page.set_content(f"<title>big</title><body>{buttons}</body>")
    snap = await backend.read()
    assert len(snap.controls) == MAX_CONTROLS and snap.truncated
    assert snap.controls[0].name == "B0"


def test_executor_exposes_the_backend_only_when_structure_is_on(monkeypatch, tmp_path):
    ex = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    monkeypatch.delenv("OPERON_STRUCTURE", raising=False)
    assert backend_of(ex) is None
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    be = backend_of(ex)
    assert isinstance(be, BrowserStructureBackend)
    assert backend_of(ex) is be


async def test_a_select_only_takes_an_option_label_never_its_hidden_value(backend):
    await backend.page.set_content(
        '<title>s</title><select aria-label="Action"><option value="1">Keep</option>'
        '<option value="2">Delete account</option></select>'
    )
    snap = await backend.read()
    action = _find(snap, "combobox", "Action")
    by_value = await backend.act(action, "select", "2")
    assert not by_value.ok and "no option with that label" in by_value.note
    assert (await backend.read()).controls[0].value == "Keep"
    assert (await backend.act(action, "select", "Delete account")).ok


async def test_a_long_name_is_kept_whole_for_the_gates(backend):
    label = ("x" * 120) + " Delete account"
    await backend.page.set_content(f"<title>l</title><button>{label}</button>")
    snap = await backend.read()
    assert snap.controls[0].name == label


async def test_a_removed_duplicate_does_not_hand_its_handle_to_the_next_one(backend):
    await backend.page.set_content(
        "<title>d</title><button id=a>Delete</button><button id=b>Delete</button>"
    )
    snap = await backend.read()
    first, second = snap.controls
    await backend.page.evaluate("document.getElementById('a').remove()")
    after = await backend.read()
    assert [c.handle for c in after.controls] == [second.handle]
    assert (await backend.act(first, "click", None)).note == "control is gone from the page"


async def test_a_dialog_the_click_raises_stops_the_sequence(backend):
    await backend.page.set_content(
        "<title>q</title><button onclick=\"document.title='ran'\">Go</button>"
    )
    snap = await backend.read()
    backend.ex.dialog = True  # the executor cancelled a confirm() this click raised
    result = await backend.act(snap.controls[0], "click", None)
    assert result.ok is False and "page asked a question" in result.note


async def test_a_reload_with_the_same_url_and_title_invalidates_old_handles(backend):
    # Serve both navigations locally even on browsers that block data URLs.
    page_url = "https://example.test/reload"
    await backend.page.route(
        page_url, lambda route: route.fulfill(content_type="text/html", body="<title>r</title><button>Delete</button>")
    )
    await backend.page.goto(page_url)
    before = await backend.read()
    await backend.page.goto(page_url)  # a fresh load of the same page: same address, same title
    after = await backend.read()
    assert before.window != after.window
    assert before.controls[0].handle != after.controls[0].handle
    assert (await backend.act(before.controls[0], "click", None)).note == "control is gone from the page"


async def test_type_into_a_button_is_refused_and_clicks_nothing(backend):
    await backend.page.set_content("<title>t</title><button onclick=\"document.title='paid'\">Pay now</button>")
    snap = await backend.read()
    result = await backend.act(snap.controls[0], "type", "")
    assert result.ok is False and "not an editable field" in result.note
    assert await backend.page.title() == "t"


async def test_type_fills_a_contenteditable_box(backend):
    await backend.page.set_content('<title>c</title><div role="textbox" contenteditable aria-label="Note"></div>')
    snap = await backend.read()
    assert (await backend.act(snap.controls[0], "type", "hello")).ok
    assert await backend.page.inner_text("div") == "hello"


async def test_visible_text_is_not_hidden_by_a_tooltip_or_a_label(backend):
    await backend.page.set_content(
        '<title>n</title><button title="Manage profile">Delete account</button>'
        '<button aria-label="Manage profile">Delete account</button><button aria-label="Close"><svg></svg></button>'
    )
    names = [c.name for c in (await backend.read()).controls]
    assert names[0] == "Delete account"
    assert names[1] == "Manage profile - Delete account"
    assert names[2] == "Close"


async def test_a_referenced_label_does_not_hide_the_visible_words(backend):
    await backend.page.set_content(
        '<title>n</title><span id="h">Manage profile</span><button aria-labelledby="h">Delete account</button>'
    )
    snap = await backend.read()
    assert [c.name for c in snap.controls] == ["Manage profile - Delete account"]
    await backend.page.set_content(
        '<title>n</title><label for="b">Manage profile</label><button id="b">Delete account</button>'
    )
    names = [c.name for c in (await backend.read()).controls]
    assert names == ["Manage profile - Delete account"]


async def test_an_input_button_value_is_not_hidden_by_a_label(backend):
    await backend.page.set_content(
        '<title>n</title><input type="submit" aria-label="Manage profile" value="Delete account">'
        '<input type="text" aria-label="Notes" value="secret words">'
    )
    names = [c.name for c in (await backend.read()).controls]
    assert names == ["Manage profile - Delete account", "Notes"]


SHADOW_HTML = """<!doctype html><title>Shadow</title><body>
<script>
window.log = [];
for (const [id, top] of [['free', 10], ['covered', 120]]) {
  const host = document.createElement('div');
  host.style.cssText = 'position:absolute;left:10px;top:' + top + 'px';
  document.body.appendChild(host);
  const root = host.attachShadow({mode: 'open'});
  root.innerHTML = '<button style="width:80px;height:30px">Shadow ' + id + '</button>';
  root.firstChild.onclick = () => log.push(id);
}
</script>
<div style="position:fixed;left:0;top:110px;width:300px;height:60px;background:#ccc"></div>
</body>"""


async def test_a_shadow_root_button_is_listed_and_clickable_unless_an_overlay_covers_it(backend):
    # KAN-342: the covered check must see through a shadow host, not drop every shadow control.
    await backend.page.set_content(SHADOW_HTML)
    snap = await backend.read()
    assert [c.name for c in snap.controls] == ["Shadow free"]
    assert (await backend.act(snap.controls[0], "click", None)).ok
    assert await backend.page.evaluate("window.log") == ["free"]


async def test_a_settle_that_fails_after_the_click_keeps_the_ok_result(backend):
    # KAN-400: the click ran; only the wait after it failed, so the control is not reported as failed.
    async def boom(delay):
        raise RuntimeError("settle exploded")

    backend._executor.settle_now = boom
    snap = await backend.read()
    result = await backend.act(_find(snap, "button", "Save", 0), "click", None)
    assert result.ok, result.note
    assert "wait after it failed" in result.note and "settle exploded" in result.note
    assert await backend.page.title() == "first"


async def _open_page_with_a_held_script(backend, held: asyncio.Event, target: str = "_self"):
    """A page whose link opens /next, which stays half-loaded until ``held`` is set."""

    async def serve(route):
        path = route.request.url.removeprefix("http://operon.test")
        if path == "/slow.js":
            await held.wait()
            await route.fulfill(content_type="text/javascript", body="document.title = 'loaded'")
        elif path == "/next":
            await route.fulfill(content_type="text/html", body="<title>half</title><script src=/slow.js></script><button>Buy</button>")
        else:
            await route.fulfill(content_type="text/html", body=f"<title>start</title><a href=/next target={target}>Go</a>")

    await backend.page.context.route("http://operon.test/**", serve)
    await backend.page.goto("http://operon.test/")
    return _find(await backend.read(), "link", "Go")


async def test_a_click_that_opens_a_page_waits_for_it_to_load(backend):
    # KAN-418: the next look must not see the old or half-loaded page.
    held = asyncio.Event()
    link = await _open_page_with_a_held_script(backend, held)
    asyncio.get_running_loop().call_later(1.0, held.set)
    result = await backend.act(link, "click", None)
    assert result.ok and result.note == "clicked"
    snap = await backend.read()
    assert "|loaded|" in snap.window and _find(snap, "button", "Buy")


async def test_a_click_that_opens_a_new_tab_waits_for_that_tab(backend):
    held = asyncio.Event()
    link = await _open_page_with_a_held_script(backend, held, target="_blank")
    # The executor's popup listener moves the run to the new tab the same way.
    backend.page.on("popup", lambda popup: setattr(backend, "page", popup))
    backend.ex.settle_now = asyncio.sleep  # the real pause, in which the new tab reaches the run
    asyncio.get_running_loop().call_later(1.5, held.set)
    result = await backend.act(link, "click", None)
    assert result.ok and result.note == "clicked"
    snap = await backend.read()
    assert "|loaded|" in snap.window and _find(snap, "button", "Buy")


async def test_a_page_slower_than_the_load_limit_is_not_a_failed_click(backend, monkeypatch):
    monkeypatch.setattr("operon.executor.browser_structure._LOAD_TIMEOUT_MS", 200)
    held = asyncio.Event()
    link = await _open_page_with_a_held_script(backend, held)
    try:
        result = await backend.act(link, "click", None)
        assert not held.is_set()  # the click came back while the page was still loading
        assert result.ok and result.note == "clicked"
    finally:
        held.set()


class _FakeElement:
    async def scroll_into_view_if_needed(self, timeout):
        return None

    async def click(self, timeout):
        return None


class _FakePage:
    """Counts load waits; needs no Chromium, so this check also runs where no browser is installed."""

    def __init__(self):
        self.load_waits = []

    async def evaluate_handle(self, script, handle):
        return self

    def as_element(self):
        return _FakeElement()

    async def wait_for_load_state(self, timeout):
        self.load_waits.append(timeout)


async def test_a_click_waits_for_its_page_and_the_new_tab_inside_one_limit():
    # KAN-418, without a browser: both waits are bounded by the same 5 s.
    clicked_page, new_tab = _FakePage(), _FakePage()

    class _Ex:
        page = clicked_page

        async def _current_page(self):
            return self.page

        async def settle_now(self, delay):
            self.page = new_tab  # the new tab reaches the run during the pause

        def _dialog_pending(self):
            return False

    link = RawControl(handle="1", role="link", name="Go")
    result = await BrowserStructureBackend(_Ex()).act(link, "click", None)
    assert result.ok and result.note == "clicked"
    assert len(clicked_page.load_waits) == 1 and len(new_tab.load_waits) == 1
    assert 0 < new_tab.load_waits[0] <= clicked_page.load_waits[0] <= 5000


@pytest.mark.parametrize("wait_fails", [False, True], ids=["settled", "wait-failed"])
async def test_a_question_during_the_settle_after_a_type_is_a_stop(wait_fails):
    # KAN-446, without a browser: a page timer or change handler can ask after the keys went in.
    class _Field(_FakeElement):
        async def evaluate(self, script):
            return True

        async def focus(self):
            return None

        async def fill(self, value, timeout):
            return None

    class _Page(_FakePage):
        def as_element(self):
            return _Field()

    class _Ex:
        asked = False

        async def _current_page(self):
            return _Page()

        async def settle_now(self, delay):
            self.asked = True
            if wait_fails:
                raise RuntimeError("settle exploded")

        def _dialog_pending(self):
            return self.asked

    field = RawControl(handle="1", role="textbox", name="Name")
    result = await BrowserStructureBackend(_Ex()).act(field, "type", "Ada")
    assert not result.ok and result.note.startswith("typed, then the page asked a question")


# ── KAN-439: a click or typing that may have reached the page is uncertain ──

_HANG = "const t = Date.now(); while (Date.now() - t < 3000) {}"


async def test_a_click_the_page_never_answers_may_have_acted_and_a_covered_one_did_not(backend, monkeypatch):
    monkeypatch.setattr("operon.executor.browser_structure._ACT_TIMEOUT_MS", 1000)
    await backend.page.set_content(f'<title>t</title><button onclick="{_HANG}">Buy</button><button>Under</button>')
    snap = await backend.read()
    find = backend.page.evaluate_handle

    async def find_then_cover(script, arg):
        # The overlay appears after the control was found, so Playwright's click is what meets it.
        element = await find(script, arg)
        await backend.page.evaluate(
            "() => { const d = document.createElement('div'); d.style.cssText = 'position:fixed;inset:0';"
            " document.body.appendChild(d); }"
        )
        return element

    monkeypatch.setattr(backend.page, "evaluate_handle", find_then_cover)
    covered = await backend.act(_find(snap, "button", "Under"), "click", None)
    assert covered.note.startswith("click failed: ") and "Timeout" in covered.note, covered.note
    assert not covered.ok and not covered.uncertain, covered.note
    monkeypatch.setattr(backend.page, "evaluate_handle", find)
    await backend.page.evaluate("document.querySelector('div').remove()")
    hung = await backend.act(_find(snap, "button", "Buy"), "click", None)
    assert not hung.ok and hung.uncertain and hung.note.startswith("click failed: "), hung.note


async def test_typing_the_page_never_answers_may_have_acted_and_a_readonly_field_did_not(backend, monkeypatch):
    monkeypatch.setattr("operon.executor.browser_structure._ACT_TIMEOUT_MS", 1000)
    await backend.page.set_content(
        f'<title>t</title><input aria-label="Slow" oninput="{_HANG}"><input aria-label="Fixed" readonly>'
    )
    snap = await backend.read()
    readonly = await backend.act(_find(snap, "textbox", "Fixed"), "type", "hello")
    assert not readonly.ok and not readonly.uncertain, readonly.note
    hung = await backend.act(_find(snap, "textbox", "Slow"), "type", "hello")
    assert not hung.ok and hung.uncertain and hung.note.startswith("type failed: "), hung.note


_STARTED = "Call log:\n    - fill(\"waiting for element to be visible\")\n  - attempting fill action\n"
_WAITING = _STARTED + "    - waiting for element to be visible, enabled and editable\n"
_REFUSED = _STARTED + "    2 \u00d7 waiting for element to be visible, enabled and editable\n      - element is not editable\n"


_ACT_ERRORS = [
    ("click", "Timeout 5000ms exceeded.\nCall log:\n  - attempting click action\n    - performing click action\n", True),
    ("click", "Timeout 5000ms exceeded.\nCall log:\n    - <div></div> intercepts pointer events\n    - waiting 500ms\n", False),
    ("click", "Element is not attached to the DOM\nCall log:\n    - waiting for element to be visible\n", False),
    ("click", "Target page, context or browser has been closed", False),
    ("click", "Connection closed while reading from the driver", True),
    ("type", "Timeout 5000ms exceeded.\n" + _WAITING, True),
    ("select", "Timeout 5000ms exceeded.\nCall log:\n    2 \u00d7 waiting for element to be visible and enabled\n", True),
    ("type", "Timeout 5000ms exceeded.\n" + _REFUSED, False),
    ("type", "Element is not an <input>\n" + _WAITING, False),
    ("type", "Target page, context or browser has been closed", False),
]


async def test_the_error_of_an_acting_call_says_whether_it_may_have_acted():
    # Without a browser, on messages recorded from the locked Playwright.
    for op, message, uncertain in _ACT_ERRORS:
        result = await _act_that_raises(op, message)
        assert not result.ok and result.uncertain is uncertain, (op, message)
        assert result.note == f"{op} failed: {message.splitlines()[0][:120]}"


async def _act_that_raises(op: str, message: str):
    class _Element(_FakeElement):
        async def _boom(self, *args, **kwargs):
            raise RuntimeError(message)

        click = fill = select_option = _boom

        async def evaluate(self, script, arg=None):
            if "selectedOptions" in script or "findIndex" in script:
                return 0
            return "select" if "tagName.toLowerCase()" in script and op == "select" else True

        async def focus(self):
            return None

    class _Page(_FakePage):
        def as_element(self):
            return _Element()

    class _Ex:
        async def _current_page(self):
            return _Page()

        def _dialog_pending(self):
            return False

    control = RawControl(handle="1", role="button", name="Go")
    return await BrowserStructureBackend(_Ex()).act(control, op, None if op == "click" else "hello")


async def test_a_long_stored_secret_in_a_field_leaves_no_fragment(backend, monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    secret = "Zq7" + "x" * 237
    vault.set_secret("long", secret)
    await backend.page.fill("#nm", secret)

    out = await StructureRunner(lambda: backend).run("read_controls", {})

    line = next(row for row in out.output.splitlines() if 'textbox "Your name"' in row)
    assert out.ok and ' value="' in line
    assert "Zq7" not in out.output and "xxxx" not in out.output


# ── KAN-464: the page knows no stored secret, so a runaway name is masked before Python cuts it ──


def _store(monkeypatch, tmp_path) -> str:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    value = "Zq7" + "Xk9pw" + "Lm2vB4"
    vault.set_secret("pw", value)
    return value


@pytest.mark.parametrize("cut_in_page", [False, True], ids=["whole", "cut by the page"])
async def test_a_runaway_name_is_masked_before_it_is_cut(monkeypatch, tmp_path, cut_in_page):
    value = _store(monkeypatch, tmp_path)
    name = "a" * (NAME_LIMIT - 6) + value + "b" * (30_000 if cut_in_page else 10)

    def row(text, cut):
        return {"handle": text[:5], "role": "button", "name": text, "nameCut": cut, "value": None,
                "states": [], "options": [], "bounds": [0, 0, 1, 1]}

    class _Page:
        url = "about:blank"

        async def evaluate(self, script):
            rows = [row(name[: NAME_LIMIT + 20_000], cut_in_page), row("ok " * 100, False)]
            return {"doc": "d", "total": 2, "controls": rows}

        async def title(self):
            return "t"

    class _Ex:
        async def _current_page(self):
            return _Page()

    long_one, short_one = (await BrowserStructureBackend(_Ex()).read()).controls

    assert long_one.name.startswith("a" * 100) and len(long_one.name) <= NAME_LIMIT
    assert value[:4] not in long_one.name
    assert short_one.name == "ok " * 100


async def test_a_secret_across_the_name_limit_on_a_real_page_leaves_no_fragment(backend, monkeypatch, tmp_path):
    value = _store(monkeypatch, tmp_path)
    label = "a" * (NAME_LIMIT - 6) + value + "b" * 100
    await backend.page.set_content(f"<title>l</title><button>{label}</button>")

    control = (await backend.read()).controls[0]

    assert control.name.startswith("a" * 100) and len(control.name) <= NAME_LIMIT
    assert value[:4] not in control.name and "[sec" in control.name
    assert (await backend.act(control, "click", None)).ok  # the handle still finds it
