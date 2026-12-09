"""Structure backend for the browser (KAN-271): the labelled controls of the current page.

This is the one place in the browser path that reads the DOM. It is the opt-in structure exception
to vision-only: it only runs when ``OPERON_STRUCTURE`` is on and the model asks for the control list
(``read_controls``) or acts on one (``act_on_controls``). It uses ``page.evaluate`` and element handles
only, never ``page.locator``. The model still decides from pixels; the list is extra data.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from operon.agent.structure.backend import ActResult, RawControl, StructureSnapshot

if TYPE_CHECKING:
    from operon.executor.browser_native import NativeBrowserExecutor

logger = logging.getLogger(__name__)

MAX_CONTROLS = 150
NAME_LIMIT = 80
_ACT_TIMEOUT_MS = 5000

# One enumeration, shared by read and act so a handle means the same control in both.
_ENUMERATE_JS = """
(() => {
  const NAME_LIMIT = %(name_limit)d;
  const ARIA_ROLES = new Set(['button','link','checkbox','radio','switch','tab','menuitem','menuitemcheckbox',
    'menuitemradio','option','combobox','textbox','searchbox','slider','spinbutton','treeitem']);
  const TEXT_TYPES = new Set(['text','search','email','url','tel','number','password','date','time',
    'datetime-local','month','week','']);
  const BUTTON_TYPES = new Set(['button','submit','reset','image']);
  const found = [];
  const walk = (root) => {
    for (const el of root.querySelectorAll('*')) {
      found.push(el);
      if (el.shadowRoot) walk(el.shadowRoot);
    }
  };
  walk(document);
  const clean = (s) => (s || '').replace(/\\s+/g, ' ').trim();
  const byId = (el, id) => (el.getRootNode().getElementById ? el.getRootNode().getElementById(id) : null);
  const roleOf = (el) => {
    const explicit = (el.getAttribute('role') || '').trim().split(/\\s+/)[0].toLowerCase();
    if (explicit && ARIA_ROLES.has(explicit)) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return el.hasAttribute('href') ? 'link' : null;
    if (tag === 'button' || tag === 'summary') return 'button';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'select') return 'combobox';
    if (tag === 'input') {
      const t = (el.getAttribute('type') || 'text').toLowerCase();
      if (t === 'hidden') return null;
      if (t === 'checkbox') return 'checkbox';
      if (t === 'radio') return 'radio';
      if (t === 'range') return 'slider';
      if (BUTTON_TYPES.has(t)) return 'button';
      return TEXT_TYPES.has(t) ? 'textbox' : null;
    }
    return null;
  };
  const visible = (el) => {
    for (let n = el; n; n = n.parentElement || (n.getRootNode() && n.getRootNode().host)) {
      if (n.getAttribute && n.getAttribute('aria-hidden') === 'true') return false;
    }
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || cs.visibility === 'collapse') return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const nameOf = (el) => {
    const aria = el.getAttribute('aria-label');
    if (clean(aria)) return clean(aria);
    const by = el.getAttribute('aria-labelledby');
    if (by) {
      const t = clean(by.split(/\\s+/).map((id) => { const n = byId(el, id); return n ? n.textContent : ''; }).join(' '));
      if (t) return t;
    }
    if (el.labels && el.labels.length) {
      const t = clean(Array.from(el.labels).map((l) => l.textContent).join(' '));
      if (t) return t;
    }
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    if (tag === 'input' && (type === 'submit' || type === 'button' || type === 'reset') && clean(el.value)) return clean(el.value);
    for (const attr of ['placeholder', 'alt', 'title']) {
      if (clean(el.getAttribute(attr))) return clean(el.getAttribute(attr));
    }
    if (tag === 'input' || tag === 'textarea' || tag === 'select') return '';
    return clean(el.textContent);
  };
  const out = [];
  const counts = new Map();
  for (const el of found) {
    const role = roleOf(el);
    if (!role || !visible(el)) continue;
    const name = nameOf(el).slice(0, NAME_LIMIT);
    const key = role + '|' + name;
    const n = counts.get(key) || 0;
    counts.set(key, n + 1);
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    const states = [];
    if (el === (el.getRootNode().activeElement || document.activeElement)) states.push('focused');
    if (el.checked === true || el.getAttribute('aria-checked') === 'true') states.push('checked');
    if (el.disabled === true || el.getAttribute('aria-disabled') === 'true') states.push('disabled');
    if (el.getAttribute('aria-expanded') === 'true' || (tag === 'summary' && el.parentElement && el.parentElement.open)) states.push('expanded');
    if (el.required === true || el.getAttribute('aria-required') === 'true') states.push('required');
    if (el.readOnly === true || el.getAttribute('aria-readonly') === 'true') states.push('readonly');
    let value = null;
    let options = [];
    if (tag === 'input' && type === 'password') {
      states.push('password');
    } else if (tag === 'select') {
      options = Array.from(el.options).map((o) => clean(o.label || o.textContent));
      const sel = el.selectedOptions && el.selectedOptions[0];
      value = sel ? clean(sel.label || sel.textContent) : null;
    } else if (tag === 'input' && (type === 'checkbox' || type === 'radio' || BUTTON_TYPES.has(type))) {
      value = null;
    } else if (tag === 'input' || tag === 'textarea') {
      value = el.value === '' ? null : String(el.value).slice(0, 200);
    }
    const r = el.getBoundingClientRect();
    const inView = r.bottom > 0 && r.right > 0 && r.top < innerHeight && r.left < innerWidth;
    out.push({el, handle: key + '|' + n, role, name, value, states, options, inView,
      bounds: [Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height)]});
  }
  return out;
})()
"""
_ENUMERATE = _ENUMERATE_JS % {"name_limit": NAME_LIMIT}

_READ_JS = (
    "() => { const all = " + _ENUMERATE + ";"
    " const rows = all.map((c, i) => ({handle: c.handle, role: c.role, name: c.name, value: c.value,"
    " states: c.states, options: c.options, bounds: c.bounds, inView: c.inView, i}));"
    " rows.sort((a, b) => (b.inView - a.inView) || (a.i - b.i));"
    " return {total: rows.length, controls: rows.slice(0, %(cap)d)}; }"
) % {"cap": MAX_CONTROLS}

_FIND_JS = (
    "(handle) => { const all = " + _ENUMERATE + ";"
    " const hit = all.find((c) => c.handle === handle); return hit ? hit.el : null; }"
)

_TEXT_LIKE_JS = (
    "(el) => { const t = el.tagName.toLowerCase();"
    " if (t === 'textarea') return true;"
    " if (t !== 'input') return false;"
    " return !['checkbox','radio','button','submit','reset','image','range','file','color'].includes("
    "(el.getAttribute('type') || 'text').toLowerCase()); }"
)
_TAG_JS = "(el) => el.tagName.toLowerCase()"


class BrowserStructureBackend:
    """Reads and acts on the current page's controls for ``NativeBrowserExecutor``."""

    def __init__(self, executor: NativeBrowserExecutor) -> None:
        self._executor = executor

    async def read(self) -> StructureSnapshot:
        page = await self._executor._current_page()
        data = await page.evaluate(_READ_JS)
        title = await page.title()
        controls = tuple(
            RawControl(
                handle=row["handle"],
                role=row["role"],
                name=row["name"],
                value=row["value"],
                states=tuple(row["states"]),
                bounds=tuple(row["bounds"]),  # type: ignore[arg-type]
                options=tuple(row["options"]),
            )
            for row in data["controls"]
        )
        return StructureSnapshot(
            window=f"{page.url}|{title}",
            controls=controls,
            truncated=data["total"] > MAX_CONTROLS,
        )

    async def act(self, control: RawControl, op: str, value: str | None) -> ActResult:
        try:
            page = await self._executor._current_page()
            element = (await page.evaluate_handle(_FIND_JS, control.handle)).as_element()
            if element is None:
                return ActResult(False, "control is gone from the page")
            note = await self._do(page, element, control, op, value)
            if note.ok:
                await self._executor.settle_now(0.3)
            return note
        except Exception as exc:  # noqa: BLE001 - Playwright errors become a short failed note
            return ActResult(False, f"{op} failed: {str(exc).splitlines()[0][:120] if str(exc) else type(exc).__name__}")

    async def _do(self, page: Any, element: Any, control: RawControl, op: str, value: str | None) -> ActResult:
        if op == "click":
            await element.scroll_into_view_if_needed(timeout=_ACT_TIMEOUT_MS)
            await element.click(timeout=_ACT_TIMEOUT_MS)
            return ActResult(True, "clicked")
        if op == "type":
            if value is None:
                return ActResult(False, "type needs a value")
            if await element.evaluate(_TEXT_LIKE_JS):
                await element.scroll_into_view_if_needed(timeout=_ACT_TIMEOUT_MS)
                await element.focus()
                await element.fill(value, timeout=_ACT_TIMEOUT_MS)
            else:
                await element.click(timeout=_ACT_TIMEOUT_MS)
                await page.keyboard.type(value)
            return ActResult(True, "typed")
        if op == "select":
            if value is None:
                return ActResult(False, "select needs a value")
            if await element.evaluate(_TAG_JS) != "select":
                return ActResult(False, "not a native select; click it and choose the option instead")
            try:
                await element.select_option(label=value, timeout=_ACT_TIMEOUT_MS)
            except Exception:  # noqa: BLE001 - no option with that label: try it as the option value
                await element.select_option(value=value, timeout=_ACT_TIMEOUT_MS)
            return ActResult(True, "selected")
        return ActResult(False, f"unknown op {op}")
