"""Practice screens shaped like ScreenSpot-Pro (KAN-577): our own "professional app" screens, one click per target.

    python -m evals.practice_screens list                      # free
    python -m evals.practice_screens generate [--out-dir DIR]  # free: screenshots and target boxes
    python -m evals.practice_screens run --max-cost-usd 1      # PAID: one model call per target

The screens (a code editor, a spreadsheet, a photo editor) are our own HTML, rendered by Playwright at
2560x1440, so small targets stay small. Each target's box is its element's bounding box at generation time.
``run`` scores a model the way ``evals.grounding`` does, with its backend, scoring and summary. The report is
saved before the first call and after each result, so a killed run keeps what it spent; its model calls are in
``.var/practice/runs/<stamp>/model_calls.jsonl``. The cost cap stops new calls only: calls in flight can go over it.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from evals import grounding
from evals.bench_runner import (
    SHARED_SETTINGS,
    current_gemini_model,
    shown_if_unsaved,
    use_shared_settings,
    write_atomically,
)
from operon.core.run_logging import ensure_console_tag, run_log_scope

WIDTH, HEIGHT = 2560, 1440
OUT_DIR = Path(".var/practice/screens")
RUNS_DIR = Path(".var/practice/runs")
TARGETS_NAME = "targets.json"
DEFAULT_MAX_COST_USD = 1.0
DEFAULT_MODEL = "gemini-3.5-flash-lite"


@dataclass(frozen=True)
class Target:
    id: str  # "<screen>-<element>": the element carries data-t="<element>"
    screen: str
    data_type: str  # text or icon
    instruction: str


TARGETS = (
    Target("code-run", "code", "icon", "Run the current file with the green play button in the toolbar."),
    Target("code-tab-config", "code", "text", "Switch to the config.yaml tab."),
    Target("code-close-tab", "code", "icon", "Close the utils.py tab with its small cross."),
    Target("code-breakpoint", "code", "icon", "Remove the red breakpoint dot next to line 12."),
    Target("sheet-sum", "sheet", "icon", "Insert a sum with the sigma (AutoSum) button."),
    Target("sheet-cell", "sheet", "text", "Select the cell with the March total for the South region."),
    Target("sheet-tab-q2", "sheet", "text", "Open the sheet named Q2."),
    Target("sheet-percent", "sheet", "icon", "Format the selected cells as a percentage."),
    Target("photo-crop", "photo", "icon", "Choose the crop tool in the left toolbar."),
    Target("photo-hide-layer", "photo", "icon", "Hide the Sky layer by clicking its eye."),
    Target("photo-opacity", "photo", "text", "Edit the layer opacity value."),
    Target("photo-export", "photo", "text", "Export the picture."),
)

_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { width: 2560px; height: 1440px; overflow: hidden; font: 22px system-ui, sans-serif; background: #1e1e24; color: #d6d6de; }
div.bar { display: flex; align-items: center; gap: 14px; height: 56px; padding: 0 18px; background: #2b2b33;
  border-bottom: 1px solid #111; }
.btn { display: inline-flex; align-items: center; justify-content: center; min-width: 34px; height: 34px;
  padding: 0 8px; border-radius: 5px; background: #3a3a44; }
.small { min-width: 18px; height: 18px; padding: 0; font-size: 15px; background: none; }
.abs { position: absolute; }
"""


def _buttons(labels: str) -> str:
    return "".join(f'<span class="btn">{label}</span>' for label in labels.split())


def _code_screen() -> str:
    tabs = "".join(
        f'<span class="btn"{tag}>{name} <span class="btn small"{cross}>&#10005;</span></span>' for name, tag, cross in (
            ("main.py", "", ""), ("utils.py", "", ' data-t="close-tab"'), ("config.yaml", ' data-t="tab-config"', ""),
        ))
    files = "".join(f'<div style="padding:6px 24px">{name}</div>' for name in
                    ("src/", "main.py", "utils.py", "config.yaml", "models.py", "tests/", "test_main.py", "README.md"))
    lines = "".join(
        '<div style="display:flex;height:34px;align-items:center"><span style="width:40px">'
        + ('<span data-t="breakpoint" style="display:block;width:16px;height:16px;border-radius:8px;background:#e5484d">'
           "</span>" if n == 12 else "")
        + f'</span><span style="width:60px;color:#777">{n}</span><code style="white-space:pre">{code}</code></div>'
        for n, code in enumerate(("import json", "from pathlib import Path", "", "def load(path):",
                                  "    return json.loads(Path(path).read_text())", "", "def total(rows):",
                                  "    return sum(r['amount'] for r in rows)", "", "def main():",
                                  "    rows = load('data.json')", "    print(total(rows))", "", "main()"), 1))
    run = '<span class="btn" data-t="run" style="color:#46c66d">&#9654;</span>'
    return (f'<div class="bar">{_buttons("File Edit View Go Debug Terminal Help")}</div>'
            f'<div class="bar">{_buttons("&#8634; &#8635; &#128190;")}{run}{_buttons("&#9632; &#9881;")}</div>'
            f'<div style="display:flex;height:1288px"><div style="width:340px;background:#25252d;padding-top:14px">{files}</div>'
            f'<div style="flex:1"><div class="bar">{tabs}</div><div style="padding:14px">{lines}</div>'
            '<div class="abs" style="left:340px;right:0;bottom:0;height:260px;background:#17171c;padding:20px">'
            "TERMINAL<br>$ python main.py<br>1284.50</div></div></div>")


def _sheet_screen() -> str:
    columns = ("Region", "January", "February", "March", "April", "May", "June")
    data = (("North", 4120, 3980, 4410), ("South", 3875, 4015, 4290), ("East", 2990, 3105, 3340), ("West", 5210, 4970, 5380))
    head = "".join(f'<th style="width:220px">{chr(65 + i)}</th>' for i in range(len(columns)))
    rows = [f"<tr><th>1</th>{''.join(f'<td><b>{c}</b></td>' for c in columns)}</tr>"]
    for n, (region, *values) in enumerate(data, 2):
        cells = [f"<td>{region}</td>"] + [
            f'<td{" data-t=cell" if region == "South" and i == 2 else ""}>{v:,}</td>' for i, v in enumerate(values)]
        rows.append(f"<tr><th>{n}</th>{''.join(cells)}{'<td></td>' * 3}</tr>")
    rows += [f"<tr><th>{n}</th>{'<td></td>' * len(columns)}</tr>" for n in range(6, 30)]
    tools = _buttons("B I U &#8676; &#8677; $") + '<span class="btn" data-t="percent">%</span>' \
        + _buttons(".0 .00") + '<span class="btn" data-t="sum">&#931;</span>' + _buttons("&#8645; &#9660;")
    sheets = "".join(f'<span class="btn"{" data-t=tab-q2" if s == "Q2" else ""}>{s}</span>' for s in ("Q1", "Q2", "Q3", "Notes"))
    style = ("<style>table{border-collapse:collapse;background:#fff;color:#222}th{background:#e8e8ee;border:1px solid #bbb}"
             "td{border:1px solid #ccc;height:36px;padding:0 10px}th:first-child{width:60px}</style>")
    return (f'{style}<div class="bar">{_buttons("File Edit Insert Format Data Tools")}</div><div class="bar">{tools}</div>'
            f'<div class="bar">B3 &nbsp; fx &nbsp; 3875</div><table><tr><th></th>{head}</tr>{"".join(rows)}</table>'
            f'<div class="bar abs" style="left:0;right:0;bottom:0">{sheets}</div>')


def _photo_screen() -> str:
    crop = ('<svg width="22" height="22" viewBox="0 0 22 22" fill="none" stroke="currentColor" stroke-width="2">'
            '<path d="M5 1v16h16M1 5h16v16"/></svg>')
    icons = ("&#10530;", "&#9634;", "&#9711;", crop, "&#128396;", "&#9998;", "&#8982;", "T", "&#128269;")
    tools = "".join(f'<span class="btn"{" data-t=crop" if icon == crop else ""} style="margin:8px">{icon}</span>'
                    for icon in icons)
    layers = "".join(
        f'<div class="bar"><span class="btn small"{" data-t=hide-layer" if name == "Sky" else ""}>&#128065;</span>'
        f"{name}</div>" for name in ("Text", "Clouds", "Sky", "Mountains", "Background"))
    export = '<span class="btn abs" data-t="export" style="right:24px;background:#2563eb;color:#fff">Export</span>'
    return (f'<div class="bar">{_buttons("File Edit Image Layer Select Filter View")}{export}</div>'
            f'<div class="bar">Zoom 66% &nbsp; {_buttons("&#8722; + &#8634;")}</div>'
            '<div style="display:flex;height:1328px">'
            f'<div style="width:70px;background:#2b2b33;display:flex;flex-direction:column">{tools}</div>'
            '<div style="flex:1;display:flex;align-items:center;justify-content:center">'
            '<div style="width:1500px;height:900px;background:linear-gradient(#7ab8f5 55%,#4f6b45 55%)"></div></div>'
            '<div style="width:420px;background:#25252d"><div class="bar">LAYERS</div>'
            '<div class="bar">Blend: Normal &nbsp; Opacity <span class="btn" data-t="opacity">80%</span></div>'
            f"{layers}</div></div>")


SCREENS = {"code": _code_screen, "sheet": _sheet_screen, "photo": _photo_screen}


def screen_html(screen: str) -> str:
    return f"<!doctype html><html><head><meta charset='utf-8'><style>{_CSS}</style></head><body>{SCREENS[screen]()}</body></html>"


def element(target: Target) -> str:
    return f'[data-t="{target.id.removeprefix(target.screen + "-")}"]'


def generate(out_dir: Path) -> list[dict]:
    """Write ``<screen>.png`` and ``targets.json`` (each target's box in screenshot pixels). Free."""
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
        for screen in SCREENS:
            page.set_content(screen_html(screen))
            page.screenshot(path=str(out_dir / f"{screen}.png"))
            for target in (t for t in TARGETS if t.screen == screen):
                box = page.locator(element(target)).bounding_box()
                if box is None:
                    raise RuntimeError(f"{target.id}: the element is not on screen")
                rows.append({**asdict(target), "image": f"{screen}.png",
                             "bbox": [box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"]]})
        browser.close()
    write_atomically(out_dir / TARGETS_NAME, json.dumps({"width": WIDTH, "height": HEIGHT, "targets": rows}, indent=1))
    return rows


def samples(rows: list[dict]) -> list[grounding.Sample]:
    return [grounding.Sample(id=r["id"], set="practice", instruction=r["instruction"], image=r["image"],
                             bbox=tuple(r["bbox"]), data_type=r["data_type"], source=r["screen"]) for r in rows]


class _Screens(grounding.Dataset):
    """The generated screenshots, in place of a downloaded dataset: nothing is fetched."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def image(self, sample: grounding.Sample) -> bytes:
        return (self.folder / sample.image).read_bytes()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals.practice_screens", description=(__doc__ or "").split("\n")[0])
    parser.add_argument("command", choices=("list", "generate", "run"), help="list and generate are free; run spends money")
    parser.add_argument("--list", action="store_true", help="list the targets and exit (free)")
    parser.add_argument("--out-dir", help=f"generate: where the screens go (default {OUT_DIR}); run: the report's folder")
    parser.add_argument("--only", action="append", help="only these target ids")
    parser.add_argument("--model", help=f"Gemini model (default: $OPERON_BROWSER_MODEL or {DEFAULT_MODEL})")
    parser.add_argument("--effort", help='Gemini thinking level (default: low, never the shell\'s; "" is the model\'s own)')
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-cost-usd", type=float, default=None,
                        help="start no new call once the run has spent this much (calls in flight can go over it); above 0 "
                             f"(default $MAX_RUN_COST_USD or {DEFAULT_MAX_COST_USD:g})")
    return parser


def cost_cap(flag: float | None) -> float:
    """The run's cost cap: the flag, else $MAX_RUN_COST_USD, else the default. A paid run always has one."""
    raw = flag if flag is not None else os.getenv("MAX_RUN_COST_USD", "").strip() or DEFAULT_MAX_COST_USD
    try:
        cap = float(raw)
    except ValueError:
        cap = math.nan
    if not math.isfinite(cap) or cap <= 0:
        sys.exit(f"--max-cost-usd / MAX_RUN_COST_USD must be a number of US dollars above 0, not {raw!r}. Nothing ran.")
    return cap


async def run(args: argparse.Namespace, make_backend=None) -> int:
    """Render the screens, ask the model once per target and save the report as the results arrive."""
    cap = cost_cap(args.max_cost_usd)
    model = current_gemini_model(args.model or os.getenv("OPERON_BROWSER_MODEL") or DEFAULT_MODEL)
    use_shared_settings()  # KAN-638
    effort = (SHARED_SETTINGS["OPERON_BROWSER_THINKING"] if args.effort is None else args.effort) or None
    started_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    make_backend = make_backend or grounding.BackendFactory(model, effort)  # refuses a model with no price
    out_dir = Path(args.out_dir or grounding.BENCH_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"practice-screens-{started_at}.json"
    # Kept after the run: the screenshots and model_calls.jsonl, the record of spend if the run is killed.
    folder = RUNS_DIR / started_at
    folder.mkdir(parents=True, exist_ok=True)

    done_so_far: list[grounding.SampleResult] = []
    said: list[bool] = []

    def show() -> None:
        said.append(True)
        if done_so_far:
            print(grounding.format_report(grounding.summarize(done_so_far)), flush=True)

    def save(results: list[grounding.SampleResult], stopped: dict | None, *, complete: bool) -> dict:
        summary = grounding.summarize(results)
        # KAN-685: a failed save prints the table once, also when other samples end while the run is stopping.
        with contextlib.nullcontext() if said else shown_if_unsaved(show):
            # No "results" key: the dashboard import takes "summary" plus "results" for a live benchmark report.
            write_atomically(path, json.dumps({
                "kind": "practice-screens", "started_at": started_at, "model": model, "effort": effort,
                "budget_stop": stopped, "complete": complete, "summary": summary,
                "samples": [asdict(r) for r in results]}, indent=2))
        return summary

    def progress(result: grounding.SampleResult, done: int, total: int) -> None:
        done_so_far.append(result)
        save(done_so_far, None, complete=False)
        print(f"[{done}/{total}] {result.id}: {result.outcome}", flush=True)

    rows = await asyncio.to_thread(generate, folder)
    picked = [s for s in samples(rows) if not args.only or s.id in args.only]
    save(done_so_far, None, complete=False)
    ensure_console_tag()  # the scope's operon handler would else silence warnings in this script
    with run_log_scope("practice-screens", folder):
        results, stopped = await grounding.run_samples(
            picked, _Screens(folder), make_backend, folder,
            concurrency=args.concurrency, max_cost_usd=cap, on_result=progress)
    summary = save(results, stopped, complete=True)
    print()
    print(grounding.format_report(summary))
    if stopped:
        print(f"Stopped at the ${cap:.2f} cost cap after {stopped['tasks_run']} of {len(picked)} targets.")
    print(f"\nsaved {path}")
    if all(r.outcome == "error" for r in results):
        return 1
    return grounding.BUDGET_EXIT_CODE if stopped else 0


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    if args.list or args.command == "list":
        for target in TARGETS:
            print(f"{target.id:20} {target.data_type:5} {target.instruction}")
        return 0
    if args.command == "generate":
        out_dir = Path(args.out_dir or OUT_DIR)
        rows = generate(out_dir)
        print(f"{len(rows)} targets on {len(SCREENS)} screens written to {out_dir}")
        return 0
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
