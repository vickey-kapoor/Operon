"""The report of the nine Run room tasks (KAN-603): what each system's test run saves, and the one page made of it.

Stdlib only: the CI job that merges the three systems' results runs this file with the system's ``python3``.
Nothing is saved unless ``OPERON_RUN_ROOM_REPORT`` names a folder. Usage for the merge::

    python3 tests/run_room_report.py <folder with the downloaded results> <out.html>
"""

from __future__ import annotations

import base64
import json
import os
import sys
from collections.abc import Callable, Sequence
from html import escape
from pathlib import Path
from typing import Any

ENV_VAR = "OPERON_RUN_ROOM_REPORT"
SYSTEMS = ("Linux", "Windows", "Mac")
WIDE, PHONE = 1280, 360
# id -> (level, the task as it is typed in the Run room)
TASKS: dict[str, tuple[str, str]] = {
    "easy-1": ("Easy", "Open the museum page and tell me its opening hours"),
    "easy-2": ("Easy", "Search the encyclopedia for the Eiffel Tower and tell me its height"),
    "easy-3": ("Easy", "Find the latest release on the downloads page"),
    "medium-1": ("Medium", "Fill in the contact form and send it"),
    "medium-2": ("Medium", "Find the cheapest blue mug under $15 and add it to the cart"),
    "medium-3": ("Medium", "Read the attached price list and tell me the dearest item"),
    "hard-1": ("Hard", "Sign in and download the invoice"),
    "hard-2": ("Hard", "Book a table for four on Friday, then delete the old booking"),
    "hard-3": ("Hard", "Compare the price of one book in two shops and buy the cheaper one"),
}
ALSO_ON_A_PHONE = ("easy-2", "medium-1", "hard-3")
PICTURES = ("start", "middle", "question", "end")
VIDEO = "video.webm"
RESULT = "result.json"


def system_name(platform: str = sys.platform) -> str:
    return "Windows" if platform == "win32" else "Mac" if platform == "darwin" else "Linux"


class Recorder:
    """One task's pictures, video and outcome. Every method does nothing when no report folder is set, by ``folder``
    (the live run's) or by ``OPERON_RUN_ROOM_REPORT``."""

    def __init__(self, task: str, width: int, *, private: tuple[str, ...] = (), folder: Path | None = None) -> None:
        root = os.environ.get(ENV_VAR, "").strip()
        self.task, self.width, self.private = task, width, private
        self.folder = folder or (Path(root) / system_name() / f"{task}-{width}" if root else None)
        self.taken: list[str] = []
        if self.folder:
            self.folder.mkdir(parents=True, exist_ok=True)

    def context_options(self) -> dict[str, Any]:
        if not self.folder:
            return {}
        size = {"width": 640, "height": 400} if self.width == WIDE else {"width": PHONE, "height": 740}
        return {"record_video_dir": str(self.folder), "record_video_size": size}

    def picture(self, page: Any, name: str) -> None:
        """Keep the first picture of each kind."""
        if self.folder and name not in self.taken:
            page.screenshot(path=str(self.folder / f"{name}.jpg"), type="jpeg", quality=60)
            self.taken.append(name)

    def video(self, page: Any) -> None:
        """Call after the context is closed, which is when the video is written."""
        if self.folder and page.video:
            Path(page.video.path()).replace(self.folder / VIDEO)

    def finish(self, status: str, reason: str = "") -> None:
        if not self.folder:
            return
        line = reason.strip().split("\n", 1)[0]
        for text in self.private:
            line = line.replace(text, "[hidden]")
        row = {"system": system_name(), "task": self.task, "width": self.width, "status": status,
               "reason": line[:300]}
        (self.folder / RESULT).write_text(json.dumps(row), encoding="utf-8")


def _read_results(source: Path) -> dict[tuple[str, str, int], tuple[dict[str, Any], Path]]:
    found: dict[tuple[str, str, int], tuple[dict[str, Any], Path]] = {}
    for path in sorted(source.rglob(RESULT)):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            found[(str(row["system"]), str(row["task"]), int(row["width"]))] = (row, path.parent)
        except (OSError, ValueError, KeyError, TypeError):
            continue  # an unreadable result is no result
    return found


def _data_url(path: Path, kind: str) -> str:
    return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _cell(entry: tuple[dict[str, Any], Path] | None) -> str:
    if entry is None:
        return '<td class="none"><p class="status">no result</p></td>'
    row, folder = entry
    status = row.get("status") if row.get("status") in ("passed", "failed") else "no result"
    css = {"passed": "pass", "failed": "fail"}.get(str(status), "none")
    parts = [f'<td class="{css}"><p class="status">{escape(str(status))}</p>']
    if row.get("reason"):
        parts.append(f'<p class="reason">{escape(str(row["reason"]))}</p>')
    return "".join(parts) + media(folder) + "</td>"


def media(folder: Path) -> str:
    """The pictures and the video saved in ``folder``."""
    parts = []
    for name in PICTURES:
        picture = folder / f"{name}.jpg"
        if picture.is_file():
            parts.append(f'<figure><img alt="{name}" src="{_data_url(picture, "image/jpeg")}">'
                         f"<figcaption>{name}</figcaption></figure>")
    if (folder / VIDEO).is_file():
        parts.append(f'<video controls muted preload="metadata" src="{_data_url(folder / VIDEO, "video/webm")}"></video>')
    return "".join(parts)


_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Run room tasks</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:Arial,sans-serif;margin:16px;color:#111}
table{border-collapse:collapse;width:100%;table-layout:fixed}
th,td{border:1px solid #ccc;padding:8px;vertical-align:top;text-align:left}
.pass .status{color:#05603a;font-weight:bold}.fail .status{color:#b42318;font-weight:bold}.none .status{color:#666}
img,video{max-width:100%;border:1px solid #ddd}figure{margin:6px 0}
.reason{font-family:monospace;font-size:12px;overflow-wrap:anywhere}
</style></head><body><h1>Run room tasks</h1>
"""
FREE_INTRO = "Nine tasks done in the Run room by a headless browser, with scripted model answers ($0)."


def merge(source: Path, out: Path, *, columns: Sequence[str] = SYSTEMS, intro: str = FREE_INTRO,
          cell: Callable[[str, str, int], str] | None = None) -> None:
    """Write one self-contained page with every task under every column. What is missing says "no result".

    The free report's columns are the three systems and its cells are read from ``source``. The live run
    (``evals.run_room_live``) gives its own columns and ``cell(column, task, width)``, at the wide size only."""
    rows = [(task, WIDE) for task in TASKS]
    if cell is None:
        results = _read_results(source)
        rows += [(task, PHONE) for task in ALSO_ON_A_PHONE]

        def cell(column: str, task: str, width: int) -> str:
            return _cell(results.get((column, task, width)))

    rows.sort(key=lambda row: (list(TASKS).index(row[0]), -row[1]))
    body = [_HEAD, f"<p>{escape(intro)}</p>\n"]
    for level in ("Easy", "Medium", "Hard"):
        body.append(f"<h2>{level}</h2><table><tr><th>Task</th>"
                    + "".join(f"<th>{escape(column)}</th>" for column in columns) + "</tr>")
        for task, width in rows:
            if TASKS[task][0] != level:
                continue
            phone = " (phone width)" if width == PHONE else ""
            body.append(f"<tr><th>{escape(TASKS[task][1])}{phone}</th>"
                        + "".join(cell(column, task, width) for column in columns) + "</tr>")
        body.append("</table>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(body) + "</body></html>\n", encoding="utf-8")


if __name__ == "__main__":
    merge(Path(sys.argv[1]), Path(sys.argv[2]))
