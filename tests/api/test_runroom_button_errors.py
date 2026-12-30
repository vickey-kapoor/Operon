"""KAN-439: a button whose call got no good answer says it may have gone through, and sends it once.

Runs the page's own ApiError, api and button handlers in Node with a fake fetch.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom" / "runroom.js"

DRIVER = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
function between(a, b) {
  const i = src.indexOf(a), j = src.indexOf(b, i);
  if (i < 0 || j < 0) throw new Error("missing " + a);
  return src.slice(i, j);
}
const code = between("  function ApiError", "  // ---- settings kept")
  + between("  // ---- which model a task uses", "  // ---- options of a new task")
  + between("  function sendTask", "  // ---- run page")
  + between("  function answer(", "  function buildApproval")
  + between("  // ---- the message box", "  // ---- finished run")
  + between("  function toggleControl", "  function sendInput");

let reply, calls, seen, fields;
const field = () => ({ value: "", textContent: "", hidden: true, disabled: false, checked: false });
const ctx = {
  settings: { maxSteps: 5 }, server: {},
  given: { files: [], folder: null }, renderGiven: () => {}, renderOptions: () => {},
  currentRunId: "run-a",
  lastRun: { done: false },
  control: { queue: Promise.resolve(), busy: false }, setText: (node, words) => { node.textContent = words; }, renderFollowHint() {},
  answered: null,
  stepLog: null,
  $: (id) => fields[id] || (fields[id] = field()),
  document: { querySelector: () => ({ value: "browser" }) },
  window: { confirm: () => true, alert: (text) => seen.push("alert: " + text) },
  refreshRuns: () => seen.push("refreshRuns"),
  refreshNow: () => seen.push("refreshNow"),
  navigate() {},
  inControl: () => false,
  controlError() {},
  getKey: () => "k",
  showConnect() {},
  encodeURIComponent,
  fetch: () => { calls += 1; return reply(); },
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;

function answer(status, body) {
  return () => Promise.resolve({
    status, ok: status < 400,
    json: () => (body === null ? Promise.reject(new SyntaxError("not json")) : Promise.resolve(body)),
  });
}
const replies = {
  noAnswer: () => Promise.reject(new TypeError("Failed to fetch")),
  unreadable: answer(200, null),
  crashed: answer(500, null),
  cleanedUp: answer(500, { detail: "The start failed and was cleaned up" }),
  refused: answer(409, { detail: "Run is succeeded" }),
  signedOut: answer(401, null),
};
const buttons = {
  sendTask: () => ctx.sendTask({ preventDefault() {} }),
  answer: () => ctx.answer({ run_id: "run-a" }, "approve", null, "You approved.", []),
  stopRun: () => ctx.stopRun(),
  sendMessage: () => ctx.sendMessage({ preventDefault() {} }),
  toggleControl: () => ctx.toggleControl(),
};
(async () => {
  const out = {};
  for (const [button, press] of Object.entries(buttons)) {
    out[button] = {};
    for (const [name, fn] of Object.entries(replies)) {
      reply = fn;
      calls = 0;
      seen = [];
      fields = { "task-input": Object.assign(field(), { value: "do it" }),
                 "message-input": Object.assign(field(), { value: "a note" }) };
      ctx.control.busy = false;
      press();
      await new Promise((done) => setTimeout(done, 0));
      const shown = button === "sendTask" ? fields["home-error"].textContent
        : button === "sendMessage" ? (fields["message-note"] || field()).textContent : "";
      out[button][name] = { shown, seen, calls, task: fields["task-input"].value };
    }
  }
  console.log(JSON.stringify(out));
})();
"""

_MAY = {
    "sendTask": (
        "Operon didn't answer, and the task may have started. Look for it in the list before you press Start again."
    ),
    "answer": "Operon gave no good answer; your answer may have arrived. Check the run before you answer again.",
    "stopRun": "Operon gave no good answer; the run may have been stopped. Check it before you try again.",
    "sendMessage": "Operon gave no good answer; your message may have arrived. Check the run before you send it again.",
    "toggleControl": (
        "Operon gave no good answer; the change may have gone through. Check who has control before you try again."
    ),
}


def _seen(button: str, text: str, no_good: bool, status: int = 0) -> tuple[str, list[str]]:
    """What the person reads (inline or in an alert) and what the page does, in order."""
    if button == "sendTask":
        return text, ["refreshRuns"] if no_good else []
    if button == "sendMessage":
        return text, []
    if button == "toggleControl":
        return "", [f"alert: {text}", "refreshNow"]
    # KAN-473: a refused answer also reloads the run, to show what it asks now.
    return "", (["refreshNow"] if no_good or (button, status) == ("answer", 409) else []) + [f"alert: {text}"]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_button_with_no_good_answer_says_it_may_have_gone_through(tmp_path: Path) -> None:
    driver = tmp_path / "button_errors.js"
    driver.write_text(DRIVER, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(driver), str(JS)], capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    for button, may in _MAY.items():
        got = out[button]
        for name in ("noAnswer", "unreadable", "crashed"):
            shown, seen = _seen(button, may, True)
            assert (got[name]["shown"], got[name]["seen"]) == (shown, seen), (button, name)
        for name, status, words in (
            ("cleanedUp", 500, "The start failed and was cleaned up"), ("refused", 409, "Run is succeeded")
        ):
            shown, seen = _seen(button, words, False, status)
            assert (got[name]["shown"], got[name]["seen"]) == (shown, seen), (button, name)
        assert got["signedOut"]["shown"] == "" and not [s for s in got["signedOut"]["seen"] if s.startswith("alert")]
        assert all(case["calls"] == 1 for case in got.values()), button  # never sent again by itself
        assert got["noAnswer"]["task"] == "do it"  # the typed task stays in the box
