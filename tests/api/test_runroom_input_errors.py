"""KAN-435: a takeover input with no good answer says it may have run; a plain refusal keeps its own words.

Runs the page's own ApiError, api and sendInput in Node with a fake fetch.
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
  + between("  function sendInput", "  // Where a pointer event");
let reply = null;
let shown = "";
const ctx = {
  currentRunId: "run-a",
  control: { queue: Promise.resolve(), inputErrors: 0 },
  drivesLive: () => true,
  controlError: (text) => { shown = text; },
  getKey: () => "k",
  showConnect() {},
  encodeURIComponent,
  fetch: () => reply(),
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
function answer(status, body) {
  return () => Promise.resolve({
    status, ok: status < 400,
    json: () => (body === null ? Promise.reject(new SyntaxError("not json")) : Promise.resolve(body)),
  });
}
const cases = {
  noAnswer: () => Promise.reject(new TypeError("Failed to fetch")),
  crashed: answer(500, null),
  badGateway: answer(502, { detail: "The run environment is unreachable; your input did not run." }),
  badInput: answer(400, { detail: "bad input" }),
  signedOut: answer(401, null),
  fine: answer(200, { ok: true }),
};
(async () => {
  const out = {};
  for (const [name, fn] of Object.entries(cases)) {
    reply = fn;
    shown = "untouched";
    ctx.sendInput({ input_type: "click" });
    await ctx.control.queue;
    out[name] = shown;
  }
  // Two inputs queued together: the second one's success must not clear the first one's warning.
  const replies = [cases.noAnswer, cases.fine];
  reply = () => replies.shift()();
  shown = "untouched";
  ctx.sendInput({ input_type: "click" });
  ctx.sendInput({ input_type: "click" });
  await ctx.control.queue;
  out.queuedBehindFailure = shown;
  // An input made after the warning was shown does clear it.
  reply = cases.fine;
  ctx.sendInput({ input_type: "click" });
  await ctx.control.queue;
  out.madeAfter = shown;
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_takeover_input_with_no_good_answer_says_it_may_have_run(tmp_path: Path) -> None:
    driver = tmp_path / "input_errors.js"
    driver.write_text(DRIVER, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(driver), str(JS)], capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr
    may = "Operon gave no good answer; your input may have run. Check the screen before you send it again."
    assert json.loads(proc.stdout) == {
        "noAnswer": may,
        "crashed": may,
        "badGateway": "The run environment is unreachable; your input did not run.",
        "badInput": "bad input",
        "signedOut": "untouched",
        "fine": "",
        "queuedBehindFailure": may,
        "madeAfter": "",
    }
