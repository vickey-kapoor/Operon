"""Structure backend for the browser (KAN-271): the labelled controls of the current page.

This is the one place in the browser path that reads the DOM. The control list is the opt-in structure
exception to vision-only: it only runs when ``OPERON_STRUCTURE`` or
``OPERON_STRUCTURE_READ`` is on and the model asks for it (``read_controls``) or acts on one (``act_on_controls``,
not offered when reading only). It uses ``page.evaluate`` and element handles
only, never ``page.locator``. The model still decides from pixels; the list is extra data.

One more read runs with the flag off too (KAN-553): before a type, ``focused_field_is_secret`` asks
whether the focused field is a password or payment card field. The answer only masks records.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import TYPE_CHECKING, Any

from operon.agent.structure.backend import (
    ASKED_AFTER_ACT,
    ActResult,
    RawControl,
    StructureSnapshot,
)
from operon.core.secret_text import masked_head, register_typed_secret

if TYPE_CHECKING:
    from operon.executor.browser_native import NativeBrowserExecutor

logger = logging.getLogger(__name__)

MAX_CONTROLS = 150
# A control's name is kept whole for the policy gates (a deny or confirm phrase may sit late in a long
# label); only a runaway label is cut, far past anything a person reads. Display shortening is the runner's.
NAME_LIMIT = 2000
# The page knows no stored secrets, so it hands over this much more of a runaway name and Python masks, then cuts.
_NAME_MARGIN = 20_000
_ACT_TIMEOUT_MS = 5000
_LOAD_TIMEOUT_MS = 5000  # with the scroll and the click before it, still inside the runner's ACT_TIMEOUT_S

# One enumeration, shared by read and act so a handle means the same control in both.
_ENUMERATE_JS = """
(() => {
  const NAME_LIMIT = %(name_limit)d;
  const NAME_SENT = %(name_sent)d;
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
    if (!(r.width > 0 && r.height > 0)) return false;
    // Covered (KAN-342): another element sits over the control's centre, so a click would land on that.
    // Off screen is not covered (it scrolls into view), and a label that stands for the control counts as it.
    const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
    if (cx < 0 || cy < 0 || cx >= innerWidth || cy >= innerHeight) return true;
    // Find the topmost element in the composed tree: document.elementFromPoint stops at a shadow host.
    let hit = document.elementFromPoint(cx, cy);
    while (hit && hit.shadowRoot) {
      const inner = hit.shadowRoot.elementFromPoint(cx, cy);
      if (!inner || inner === hit) break;
      hit = inner;
    }
    if (!hit) return true;
    const within = (inner, outer) => {  // outer is inner or one of its composed ancestors
      for (let n = inner; n; n = n.parentNode || n.host) if (n === outer) return true;
      return false;
    };
    if (within(hit, el) || within(el, hit)) return true;
    const label = hit.closest ? hit.closest('label') : null;
    return !!(label && label.control === el);
  };
  const nameOf = (el) => {
    const tag0 = el.tagName.toLowerCase();
    const t0 = (el.getAttribute('type') || '').toLowerCase();
    // A submit/button/reset input shows its value as its words; other inputs show none (their value is data).
    const visibleText = tag0 === 'input' && (t0 === 'submit' || t0 === 'button' || t0 === 'reset') ? clean(el.value)
      : (tag0 === 'input' || tag0 === 'textarea' || tag0 === 'select') ? '' : clean(el.textContent);
    const aria = el.getAttribute('aria-label');
    // A label that disagrees with the words on the control must not hide them from the gates.
    if (clean(aria)) return visibleText && visibleText !== clean(aria) ? clean(aria) + ' - ' + visibleText : clean(aria);
    const by = el.getAttribute('aria-labelledby');
    if (by) {
      const t = clean(by.split(/\\s+/).map((id) => { const n = byId(el, id); return n ? n.textContent : ''; }).join(' '));
      if (t) return visibleText && visibleText !== t ? t + ' - ' + visibleText : t;
    }
    if (el.labels && el.labels.length) {
      const t = clean(Array.from(el.labels).map((l) => l.textContent).join(' '));
      if (t) return visibleText && visibleText !== t ? t + ' - ' + visibleText : t;
    }
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    if (tag === 'input' && (type === 'submit' || type === 'button' || type === 'reset') && clean(el.value)) return clean(el.value);
    if (visibleText) return visibleText;  // the words on the control come before a tooltip
    for (const attr of ['placeholder', 'alt', 'title']) {
      if (clean(el.getAttribute(attr))) return clean(el.getAttribute(attr));
    }
    return '';
  };
  const out = [];
  // A handle names the element itself, not its place among look-alikes: a per-element number from a
  // WeakMap kept on the page, so removing or reordering one 'Delete' button never hands its handle
  // to another. A re-rendered (replaced) element gets a new number, and the old id reports "gone".
  const SID = Symbol.for('operon.structure.ids');
  // doc: this document's own tag, so a reload (same URL and title, counter restarted) never
  // leaves an old handle pointing at a control of the new page.
  if (!window[SID]) window[SID] = {next: 1, ids: new WeakMap(), doc: Math.random().toString(36).slice(2, 10)};
  const sids = window[SID];
  for (const el of found) {
    const role = roleOf(el);
    if (!role || !visible(el)) continue;
    const full = nameOf(el);
    const name = full.slice(0, NAME_SENT);
    let n = sids.ids.get(el);
    if (!n) { n = sids.next++; sids.ids.set(el, n); }
    const key = role + '|' + full.slice(0, NAME_LIMIT);
    const handle = key + '|' + sids.doc + '.' + n;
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
      value = el.value === '' ? null : String(el.value);  // uncut: the runner masks secrets before it cuts
    }
    const r = el.getBoundingClientRect();
    const inView = r.bottom > 0 && r.right > 0 && r.top < innerHeight && r.left < innerWidth;
    out.push({el, handle, doc: sids.doc, role, name, nameCut: full.length > NAME_SENT, value, states, options, inView,
      bounds: [Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height)]});
  }
  return out;
})()
"""
_ENUMERATE = _ENUMERATE_JS % {"name_limit": NAME_LIMIT, "name_sent": NAME_LIMIT + _NAME_MARGIN}

_READ_JS = (
    "() => { const all = " + _ENUMERATE + ";"
    " const doc = all.length ? all[0].doc : (window[Symbol.for('operon.structure.ids')] || {}).doc || '';"
    " const rows = all.map((c, i) => ({handle: c.handle, role: c.role, name: c.name, nameCut: c.nameCut, value: c.value,"
    " states: c.states, options: c.options, bounds: c.bounds, inView: c.inView, i}));"
    " rows.sort((a, b) => (b.inView - a.inView) || (a.i - b.i));"
    " return {doc, total: rows.length, controls: rows.slice(0, %(cap)d)}; }"
) % {"cap": MAX_CONTROLS}

_FIND_JS = (
    "(handle) => { const all = " + _ENUMERATE + ";"
    " const hit = all.find((c) => c.handle === handle); return hit ? hit.el : null; }"
)

_TEXT_LIKE_JS = (
    "(el) => { const t = el.tagName.toLowerCase();"
    " if (t === 'textarea' || el.isContentEditable) return true;"
    " if (t !== 'input') return false;"
    " return !['checkbox','radio','button','submit','reset','image','range','file','color'].includes("
    "(el.getAttribute('type') || 'text').toLowerCase()); }"
)
_TAG_JS = "(el) => el.tagName.toLowerCase()"

# KAN-553: a password field, or a payment card one by its autocomplete or its name. camelCase is split first, so
# "cardCvc" reads "card cvc".
_SECRET_FIELD_JS = r"""(el) => {
  if (!el || !el.getAttribute) return false;
  const attr = (name) => el.getAttribute(name) || '';
  if (el.tagName === 'INPUT' && attr('type').toLowerCase() === 'password') return true;
  const tokens = attr('autocomplete').toLowerCase().split(/\s+/);
  if (tokens.some((t) => t.startsWith('cc-') || t === 'current-password' || t === 'new-password')) return true;
  if (el.tagName !== 'INPUT' && el.tagName !== 'TEXTAREA' && !el.isContentEditable) return false;
  const labels = Array.from(el.labels || [], (l) => l.textContent);
  const card = new RegExp('(?<![a-z])(card[ _-]?(number|num|no)(?![a-z])|cc[ _-]?(number|num)(?![a-z])'
    + '|cvc2?(?![a-z])|cvv2?(?![a-z])|cvn(?![a-z])|csc(?![a-z])|security[ _-]?code|card[ _-]?verification)');
  return [attr('name'), attr('id'), attr('aria-label'), attr('placeholder'), ...labels]
    .some((s) => card.test(s.replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase()));
}"""
# The focused element of one document, through its open shadow roots.
_FOCUSED_JS = """() => {
  let el = document.activeElement;
  while (el && el.shadowRoot && el.shadowRoot.activeElement) el = el.shadowRoot.activeElement;
  return el;
}"""
_FRAME_DEPTH = 8
_DETECT_TIMEOUT_S = 2.0


async def _focused_field(page: Any) -> bool:
    frame = page.main_frame
    for _ in range(_FRAME_DEPTH):
        element = (await frame.evaluate_handle(_FOCUSED_JS)).as_element()
        if element is None:
            return False
        inner = await element.content_frame()  # focus is inside this frame, cross-origin ones too
        if inner is None:
            return await element.evaluate(_SECRET_FIELD_JS) is True
        frame = inner
    return False


async def focused_field_is_secret(page: Any) -> bool:
    """Whether the focused element of ``page`` is a password or card field. Only used to mask records: it never
    changes what is typed or what the model sees, and any failure reads as no."""
    try:
        return await asyncio.wait_for(_focused_field(page), _DETECT_TIMEOUT_S)
    except Exception as exc:  # the check must never fail the type
        logger.debug("password field check did not finish: %s", type(exc).__name__)
        return False


async def _register_if_secret_field(element: Any, value: str) -> None:
    try:
        if await asyncio.wait_for(element.evaluate(_SECRET_FIELD_JS), _DETECT_TIMEOUT_S) is True:
            register_typed_secret(value)
    except Exception as exc:  # the check must never fail the type
        logger.debug("password field check did not finish: %s", type(exc).__name__)
_OPTION_INDEX_JS = (
    "(el, want) => { const clean = (s) => (s || '').replace(/\\s+/g, ' ').trim();"
    " return Array.from(el.options).findIndex((o) => clean(o.label || o.textContent) === clean(want)); }"
)

# Playwright's call log lines start with spaces, "- " and sometimes a repeat count.
_LOG_PREFIX = re.compile(r"^\s*(?:- )?(?:\d+ \u00d7 )?")


def _name(name: str, cut_in_page: bool) -> str:
    """A control's name, at most ``NAME_LIMIT`` characters, a stored secret masked before the cut (KAN-464)."""
    if len(name) <= NAME_LIMIT and not cut_in_page:
        return name
    # A flag, not the page's length: JavaScript counts an emoji as two characters, Python as one.
    return masked_head(name, NAME_LIMIT, _NAME_MARGIN, total=len(name) + cut_in_page)


class MayHaveActed(Exception):
    """The acting call failed after it may have reached the page, so the control may have been acted on."""


def _may_have_acted(op: str, error: str) -> bool:
    """Read from the message of a failed click, fill or select_option whether the page may have got it.

    No call log: only a page closed before the call is known not to have got it. A click was sent once its
    log says "performing click action" (a covered or detached control never gets that far). fill and
    select_option log no such line: an "Element is not ..." refusal is certain, and otherwise only a log
    that ends while waiting on the element means the page script started and never answered (a slow input
    handler, a closing page). Only the last line is read there: the log also quotes the typed value.
    """
    head, _, log = error.partition("Call log:")
    lines = [_LOG_PREFIX.sub("", line) for line in log.splitlines() if line.strip()]
    if not lines:
        return "has been closed" not in head
    if op == "click":
        return "performing click action" in lines
    return "Element is not" not in head and lines[-1].startswith("waiting for element to be visible")


async def _send(op: str, call: Any) -> None:
    """Await the one call that changes the page (KAN-439)."""
    try:
        await call
    except Exception as exc:
        if _may_have_acted(op, str(exc)):
            raise MayHaveActed from exc
        raise


def _failed_note(op: str, exc: BaseException) -> str:
    """Uncut: the runner masks stored secrets before it cuts the note (KAN-440)."""
    return f"{op} failed: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}"


class BrowserStructureBackend:
    """Reads and acts on the current page's controls for ``NativeBrowserExecutor``."""

    last_artifact_path: str | None = None  # this backend takes no screenshot of its own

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
                name=_name(row["name"], row["nameCut"]),
                value=row["value"],
                states=tuple(row["states"]),
                bounds=tuple(row["bounds"]),
                options=tuple(row["options"]),
            )
            for row in data["controls"]
        )
        return StructureSnapshot(
            window=f"{page.url}|{title}|{data['doc']}",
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
        except MayHaveActed as exc:
            return ActResult(False, _failed_note(op, exc.__cause__ or exc), uncertain=True)
        except Exception as exc:  # Playwright errors become a short failed note
            return ActResult(False, _failed_note(op, exc))
        if note.ok:
            clicked = op == "click"
            deadline = time.monotonic() + _LOAD_TIMEOUT_MS / 1000
            if clicked:
                await self._wait_for_load(page, deadline)
            try:
                await self._executor.settle_now(0.3)
                if clicked:
                    # A new tab reaches the run just after the click returns, so look for it here.
                    opened = await self._executor._current_page()
                    if opened is not page:
                        await self._wait_for_load(opened, deadline)
            except Exception as exc:  # KAN-400: the control was acted on; only the wait after it failed
                if not self._executor._dialog_pending():
                    first = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                    return ActResult(True, f"{note.note}; the wait after it failed: {first}")
            # A question can come while the page settles or the page it opened loads (KAN-446).
            return self._after_dialog_check(note.note)
        return note

    def _after_dialog_check(self, done: str) -> ActResult:
        """A page dialog (confirm, alert) raised by this action was cancelled and its question saved
        for the person. Report it as a stop so the call's later controls do not run first."""
        if self._executor._dialog_pending():
            return ActResult(False, f"{done}, {ASKED_AFTER_ACT}")
        return ActResult(True, done)

    async def _wait_for_load(self, page: Any, deadline: float) -> None:
        """A click can open a page: wait for it to load, with the same limit as a pixel click (KAN-418)."""
        try:
            left_ms = (deadline - time.monotonic()) * 1000
            await page.wait_for_load_state(timeout=max(1, left_ms))  # Playwright reads 0 as no limit
        except Exception as exc:  # the click already ran: a slow page, or one that closed itself, is not a failed click
            logger.debug("wait_for_load_state after a structure click did not finish: %s", exc)

    async def _do(self, page: Any, element: Any, control: RawControl, op: str, value: str | None) -> ActResult:
        if op == "click":
            await element.scroll_into_view_if_needed(timeout=_ACT_TIMEOUT_MS)
            await _send(op, element.click(timeout=_ACT_TIMEOUT_MS))
            return self._after_dialog_check("clicked")
        if op == "type":
            if value is None:
                return ActResult(False, "type needs a value")
            if not await element.evaluate(_TEXT_LIKE_JS):
                # Never click a button or link on the way: risk checks do not judge a type call.
                return ActResult(False, "not an editable field; use click for this control")
            await element.scroll_into_view_if_needed(timeout=_ACT_TIMEOUT_MS)
            await element.focus()
            await _register_if_secret_field(element, value)
            await _send(op, element.fill(value, timeout=_ACT_TIMEOUT_MS))
            return self._after_dialog_check("typed")
        if op == "select":
            if value is None:
                return ActResult(False, "select needs a value")
            if await element.evaluate(_TAG_JS) != "select":
                return ActResult(False, "not a native select; click it and choose the option instead")
            # Only an option's visible label can be chosen: the gates judged this text, so an option
            # whose value reads differently (value="1", label "Delete account") is never picked unseen.
            index = await element.evaluate(_OPTION_INDEX_JS, value)
            if index < 0:
                return ActResult(False, "no option with that label; choose one of the listed options")
            await _send(op, element.select_option(index=index, timeout=_ACT_TIMEOUT_MS))
            return self._after_dialog_check("selected")
        return ActResult(False, f"unknown op {op}")
