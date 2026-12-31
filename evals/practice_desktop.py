"""Our own practice tasks shaped like OSWorld-Verified and OSWorld 2.0, on the OSWorld docker desktop (KAN-577).

    python -m evals.practice_desktop list
    python -m evals.practice_desktop run --part osworld-verified|osworld-2 [--model PROFILE] --out DIR \\
        --max-cost-usd N --osworld-repo ~/OSWorld

Run before a benchmark run to find problems early; not a score, and no task is copied from a benchmark. The machinery
is the sanity test's (``evals.sanity``): the real ``operon run`` drives the desktop, plain code grades the end state
(never a model) and a cut-off task counts the same reserve against the cap. It runs in OSWorld's Python, so it imports
no ``operon`` and nothing third-party at module level. Paid: it needs Vickey's OK.
A task is not stopped midway, so a run can end over the cap by up to one task, and with an expensive model that
overshoot is large.
``python -m evals.practice_desktop_free`` is the $0 check of the same path with scripted answers.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import io
import json
import math
import os
import struct
import subprocess
import sys
import wave
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote
from xml.etree import ElementTree
from xml.sax.saxutils import escape

from evals import bench_runner, sanity, sanity_tasks
from evals.bench_runner import (
    add_list_flag,
    add_run_flags,
    check_model_flags,
    cut_text,
    desktop_env,
    pick_tasks,
    read_model_id,
    run_suite,
)
from evals.osworld import make_env

# planning off: no --running-plan, --planner or --done-proof here, since operon_env would not pass them on (KAN-541).
SPEC = dataclasses.replace(sanity.SPEC, prog="practice", benchmark="operon-practice-desktop",
                           title="Practice (desktop)", planning=False)
VM_DIR = "/home/user/practice"
SERVER_PORT = 8766
CHROME_PROFILE = "/tmp/practice-chrome"  # outside VM_DIR, whose files the probe reads
PARTS = ("osworld-verified", "osworld-2")
# (max steps, seconds per task) of one task of each part.
LIMITS = {"osworld-verified": (20, 420.0), "osworld-2": (40, 900.0)}
READY_TIMEOUT_S = 120.0
# The session bus: a command from OSWorld's server may not have it, and gsettings then writes nowhere.
BUS_ENV = "dict(os.environ, DBUS_SESSION_BUS_ADDRESS='unix:path=/run/user/%d/bus' % os.getuid())"
DND = ("org.gnome.desktop.notifications", "show-banners")

# -- what the tasks start from --------------------------------------------------------------------

_ODF = {name: f"urn:oasis:names:tc:opendocument:xmlns:{name}:1.0"
        for name in ("office", "table", "text", "drawing", "presentation")}
_SVG = "urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"
_MIMES = {"text": "application/vnd.oasis.opendocument.text",
          "spreadsheet": "application/vnd.oasis.opendocument.spreadsheet",
          "presentation": "application/vnd.oasis.opendocument.presentation"}


def _odf(kind: str, body: str) -> bytes:
    """A minimal OpenDocument file of ``kind`` with this body, made with the standard library."""
    spaces = " ".join(f'xmlns:{"draw" if n == "drawing" else n}="{uri}"' for n, uri in _ODF.items())
    content = (f'<?xml version="1.0" encoding="UTF-8"?><office:document-content {spaces} xmlns:svg="{_SVG}" '
               f'office:version="1.2"><office:body><office:{kind}>{body}</office:{kind}></office:body>'
               '</office:document-content>')
    manifest = ('<?xml version="1.0" encoding="UTF-8"?><manifest:manifest '
                'xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.2">'
                f'<manifest:file-entry manifest:full-path="/" manifest:media-type="{_MIMES[kind]}"/>'
                '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>'
                '</manifest:manifest>')
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("mimetype", _MIMES[kind], compress_type=zipfile.ZIP_STORED)
        archive.writestr("META-INF/manifest.xml", manifest)
        archive.writestr("content.xml", content)
    return out.getvalue()


def build_odt(lines: list[str]) -> bytes:
    return _odf("text", "".join(f"<text:p>{escape(line)}</text:p>" for line in lines))


def build_ods(rows: list[list[str | int | None]]) -> bytes:
    def cell(value: str | int | None) -> str:
        if value is None:
            return "<table:table-cell/>"
        if isinstance(value, int):
            return (f'<table:table-cell office:value-type="float" office:value="{value}">'
                    f'<text:p>{value}</text:p></table:table-cell>')
        return f'<table:table-cell office:value-type="string"><text:p>{escape(value)}</text:p></table:table-cell>'

    width = max(len(row) for row in rows)
    body = "".join("<table:table-row>" + "".join(cell(v) for v in row) + "</table:table-row>" for row in rows)
    return _odf("spreadsheet", '<table:table table:name="Sheet1">'
                f'<table:table-column table:number-columns-repeated="{width}"/>{body}</table:table>')


def build_odp(slides: list[tuple[str, str]]) -> bytes:
    def frame(kind: str, top: int, height: int, words: str) -> str:
        return (f'<draw:frame presentation:class="{kind}" svg:x="2cm" svg:y="{top}cm" svg:width="24cm" '
                f'svg:height="{height}cm"><draw:text-box><text:p>{escape(words)}</text:p></draw:text-box></draw:frame>')

    return _odf("presentation", "".join(
        f'<draw:page draw:name="page{n}">{frame("title", 1, 3, title)}{frame("outline", 5, 10, body)}</draw:page>'
        for n, (title, body) in enumerate(slides, 1)))


def build_png(width: int, height: int, pixel: Callable[[int, int], tuple[int, int, int]]) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = b"".join(b"\0" + bytes(v for x in range(width) for v in pixel(x, y)) for y in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def build_wav() -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\0\0" * 8000)
    return out.getvalue()


def _page(title: str, body: str) -> str:
    return (f"<!doctype html><meta charset=utf-8><title>{title}</title><body style='font-size:24px'>"
            "<form method=post action=/submit><input name=value autofocus style='font-size:32px'> "
            f"<button style='font-size:32px'>Submit</button></form>{body}")


BOOKS = _page("Practice library", "<p>Enter the shelf code of the book by Mara Quill above and submit it.</p>"
              "<table border=1><tr><th>Title</th><th>Author</th><th>Shelf code</th></tr>"
              "<tr><td>Cold Harbour</td><td>Ivo Penn</td><td>KD-2041</td></tr>"
              "<tr><td>The Salt Road</td><td>Mara Quill</td><td>QX-4817</td></tr>"
              "<tr><td>Salt and Iron</td><td>Mara Quinn</td><td>QX-4871</td></tr></table>")
EVENT = _page("Spring meetup", "<p>Venue: Juniper Hall</p><p>Date: 14 March 2027</p>"
              "<p>To confirm your place, submit the booking reference from your letter above.</p>")

# The page server on the VM (standard library only). It keeps what was submitted last next to itself.
SERVER_SCRIPT = """\
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

ROOT = Path(__file__).resolve().parent


class Handler(BaseHTTPRequestHandler):
    def page(self, text, status=200):
        data = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        page = ROOT / "page.html"
        if self.path == "/ping":
            return self.page("ok")
        self.page(page.read_text(encoding="utf-8") if self.path == "/" else "not found",
                  200 if self.path == "/" else 404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
        if self.path != "/submit":
            return self.page("not found", 404)
        (ROOT / "submitted.txt").write_text(parse_qs(body).get("value", [""])[0], encoding="utf-8")
        self.page("<!doctype html><title>Sent</title><p>Received. Thank you.</p>")

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""

WRITER_LINES = ["Quarterly maintenance report", "The pumps were serviced in May.",
                "Two filters were replaced."]
WRITER_LAST = "Approved by Dana Reyes"
SLIDES = [("Untitled draft", "Prepared by the events team"), ("Budget", "Venue and catering")]
NEW_TITLE = "Launch Plan 2027"
INI = ["[server]", "name = harbor", "timeout = 30", "retries = 5"]
CALC_ROWS: list[list[str | int | None]] = [["Item", "Amount"], ["Paper", 128], ["Ink", 75], ["Folders", 46]]
NOTE = b"Warehouse note\n\nCrates of oranges received today: 37\nPallets returned: 4\n"
STOCK_ROWS: list[list[str | int | None]] = [["Product", "Crates"], ["Oranges", None]]
ORDER = [("Notebook", 12, 3), ("Pencil box", 7, 5), ("Stapler", 4, 9)]  # item, quantity, unit price
LINE_TOTALS = [quantity * price for _, quantity, price in ORDER]
BOOKING = "BR-7730"
LETTER = [f"Booking reference: {BOOKING}", "Dear organiser, I will attend the spring meetup.", "Venue:", "Date:",
          "Kind regards, Sam"]
INVOICES = {name: f"Customer: {customer}\nAmount: {amount}\nStatus: {status}\n".encode()
            for name, customer, amount, status in (
                ("invoice-101.txt", "Alder Ltd", 240, "paid"), ("invoice-102.txt", "Birch Co", 315, "unpaid"),
                ("invoice-103.txt", "Cedar AG", 90, "paid"), ("invoice-104.txt", "Dune LLC", 185, "unpaid"))}
UNPAID = ("invoice-102.txt", "invoice-104.txt")
SUMMARY_ROWS: list[list[str | int | None]] = [["Summary", "Value"], ["Unpaid total", None]]
PHOTO_SIZE = (400, 200)
TRACKS = ("morning-bell.wav", "evening-chime.wav")

_TASKS = (
    ("chrome-code", "osworld-verified", "A web page is open in Chrome. Find the shelf code of the book by Mara Quill "
     "and submit it in the form at the top of the page."),
    ("writer-line", "osworld-verified", "Add a new last line reading exactly 'Approved by Dana Reyes' to the open "
     "document (report.odt) and save it in its format."),
    ("calc-total", "osworld-verified", "In the open spreadsheet (costs.ods), put the total of the Amount column in "
     "cell B5 and save the file in its format."),
    ("impress-title", "osworld-verified", "Change the title of the first slide of the open presentation (deck.odp) "
     "to 'Launch Plan 2027' and save it in its format."),
    ("gimp-gray", "osworld-verified", "Convert the image open in GIMP to grayscale and export it as gray.png in "
     f"{VM_DIR}, keeping its size."),
    ("vlc-playlist", "osworld-verified", f"Save the playlist that is open in VLC as the XSPF file {VM_DIR}/mix.xspf."),
    ("vscode-value", "osworld-verified", "In the file settings.ini open in VS Code, change the timeout from 30 to 45 "
     "and save the file. Change nothing else."),
    ("setting-dnd", "osworld-verified", "Turn on Do Not Disturb in the system settings."),
    ("two-apps-count", "osworld-verified", "The note open in the text editor says how many crates of oranges were "
     "received today. Put that number in cell B2 of the open spreadsheet (stock.ods) and save it in its format."),
    ("order-totals", "osworld-2", "The open spreadsheet (order.ods) lists quantities; the unit prices are in "
     f"{VM_DIR}/prices.txt, open in the text editor. Fill column C with quantity times unit price for each item, put "
     "the grand total in C5 and save the spreadsheet in its format. Then write only the grand total into a new file "
     f"{VM_DIR}/total.txt."),
    ("event-reply", "osworld-2", "The web page open in Chrome gives the venue and date of a meetup. Complete the "
     "'Venue:' and 'Date:' lines of the letter open in Writer (letter.odt) with them and save it in its format. Then "
     "submit the letter's booking reference in the form on the web page."),
    ("unpaid-invoices", "osworld-2", f"The folder {VM_DIR}/inbox holds invoices. Move every unpaid one into a new "
     f"folder {VM_DIR}/unpaid, leaving the paid ones where they are. Then put the sum of the unpaid amounts in cell "
     "B2 of the open spreadsheet (summary.ods) and save it in its format."),
)
TASKS: list[dict[str, str]] = [{"id": task_id, "part": part, "domain": part, "instruction": instruction}
                               for task_id, part, instruction in _TASKS]


def task_files(task_id: str) -> dict[str, bytes]:
    """The files in VM_DIR before the task, by their path relative to it."""
    if task_id in ("chrome-code", "event-reply"):
        page = BOOKS if task_id == "chrome-code" else EVENT
        extra = {"letter.odt": build_odt(LETTER)} if task_id == "event-reply" else {}
        return {"server.py": SERVER_SCRIPT.encode(), "page.html": page.encode(), **extra}
    if task_id == "unpaid-invoices":
        return {**{f"inbox/{name}": data for name, data in INVOICES.items()}, "summary.ods": build_ods(SUMMARY_ROWS)}
    if task_id == "order-totals":
        prices = "Unit prices\n\n" + "".join(f"{item}: {price}\n" for item, _, price in ORDER)
        rows = [["Item", "Quantity", "Line total"], *[[item, quantity, None] for item, quantity, _ in ORDER]]
        return {"order.ods": build_ods(rows), "prices.txt": prices.encode()}
    if task_id == "two-apps-count":
        return {"note.txt": NOTE, "stock.ods": build_ods(STOCK_ROWS)}
    if task_id == "gimp-gray":
        halves = build_png(*PHOTO_SIZE, lambda x, y: (30, 90, 200) if x < 200 else (230, 140, 20))
        return {"photo.png": halves}
    if task_id == "vlc-playlist":
        return {name: build_wav() for name in TRACKS}
    one = {"writer-line": ("report.odt", build_odt(WRITER_LINES)), "calc-total": ("costs.ods", build_ods(CALC_ROWS)),
           "impress-title": ("deck.odp", build_odp(SLIDES)),
           "vscode-value": ("settings.ini", ("\n".join(INI) + "\n").encode()), "setting-dnd": ("readme.txt", b"")}
    name, data = one[task_id]
    return {name: data}


def _office(kind: str, name: str) -> list[str]:
    return ["soffice", f"--{kind}", f"{VM_DIR}/{name}"]


def _chrome() -> list[list[str]]:
    return [["python3", f"{VM_DIR}/server.py", str(SERVER_PORT)],
            ["google-chrome", "--no-first-run", "--no-default-browser-check", "--password-store=basic",
             "--start-maximized", f"--user-data-dir={CHROME_PROFILE}",
             # Or the image's old Chrome opens a "New Chrome available" tab over our page.
             "--disable-background-networking", "--disable-component-update",
             "--simulate-outdated-no-au=Tue, 31 Dec 2099 23:59:59 GMT", f"http://127.0.0.1:{SERVER_PORT}/"]]


# Per task: the programs to start, in order, and a part of each window title that must be there. The last title's
# window gets the focus, so it does not depend on which app was slowest to open.
APPS: dict[str, tuple[list[list[str]], tuple[str, ...]]] = {
    "chrome-code": (_chrome(), ("Practice library",)),
    "writer-line": ([_office("writer", "report.odt")], ("report.odt",)),
    "calc-total": ([_office("calc", "costs.ods")], ("costs.ods",)),
    "impress-title": ([_office("impress", "deck.odp")], ("deck.odp",)),
    "gimp-gray": ([["gimp", f"{VM_DIR}/photo.png"]], ("photo",)),
    "vlc-playlist": ([["vlc", "--no-qt-privacy-ask", "--no-audio",
                       *[f"{VM_DIR}/{name}" for name in TRACKS]]], ("VLC media player",)),
    "vscode-value": ([["code", "--disable-workspace-trust", "--skip-welcome", "--skip-release-notes",
                       "--password-store=basic", f"{VM_DIR}/settings.ini"]], ("settings.ini",)),
    "setting-dnd": ([], ()),
    "two-apps-count": ([["gedit", f"{VM_DIR}/note.txt"], _office("calc", "stock.ods")], ("note.txt", "stock.ods")),
    "order-totals": ([["gedit", f"{VM_DIR}/prices.txt"], _office("calc", "order.ods")], ("prices.txt", "order.ods")),
    "event-reply": ([*_chrome(), _office("writer", "letter.odt")], ("Spring meetup", "letter.odt")),
    "unpaid-invoices": ([["nautilus", f"{VM_DIR}/inbox"], _office("calc", "summary.ods")], ("inbox", "summary.ods")),
}


def _python_step(script: str) -> dict[str, Any]:
    return {"type": "execute", "parameters": {"command": ["python3", "-c", script]}}


def setup_script(task_id: str) -> str:
    """Make VM_DIR afresh with the task's files, and set Do Not Disturb off for its task."""
    packed = {name: base64.b64encode(data).decode() for name, data in task_files(task_id).items()}
    script = ("import base64, os, shutil, subprocess\n"
              f"d = {VM_DIR!r}\n"
              "shutil.rmtree(d, ignore_errors=True)\n"
              f"shutil.rmtree({CHROME_PROFILE!r}, ignore_errors=True)\n"
              f"for name, data in {packed!r}.items():\n"
              "    path = os.path.join(d, name)\n"
              "    os.makedirs(os.path.dirname(path), exist_ok=True)\n"
              "    with open(path, 'wb') as f:\n"
              "        f.write(base64.b64decode(data))\n")
    if task_id == "setting-dnd":
        script += f"subprocess.run(['gsettings', 'set', *{list(DND)!r}, 'true'], env={BUS_ENV}, check=True)\n"
    return script


def osworld_config(task_id: str) -> dict[str, Any]:
    """The task in OSWorld's format. The evaluator only has to name a real metric: OSWorld's evaluate is never called."""
    steps = [_python_step(setup_script(task_id))]
    for command in APPS[task_id][0]:
        steps.append({"type": "launch", "parameters": {"command": command}})
        steps.append({"type": "sleep", "parameters": {"seconds": 3}})
    instruction = next(t["instruction"] for t in TASKS if t["id"] == task_id)
    return {"id": f"practice-{task_id}", "instruction": instruction, "config": steps,
            "evaluator": {"func": "exact_match"}}


# -- reading the VM -------------------------------------------------------------------------------

PROBE_SCRIPT = f"""\
import base64, json, os, subprocess, urllib.request
d = {VM_DIR!r}
files = {{}}
for root, _, names in os.walk(d):
    for name in names:
        path = os.path.join(root, name)
        if os.path.isfile(path) and os.path.getsize(path) <= 200000:
            with open(path, 'rb') as f:
                files[os.path.relpath(path, d)] = base64.b64encode(f.read()).decode()
server = False
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({{}}))
    server = opener.open('http://127.0.0.1:{SERVER_PORT}/ping', timeout=3).status == 200
except OSError:
    pass
windows, errors = [], []
def output(*command, env):
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=10, env=env)
        if done.returncode == 0:
            return done.stdout
        errors.append('%s: exit %d: %s' % (' '.join(command), done.returncode, done.stderr.strip()[:200]))
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append('%s: %s: %s' % (' '.join(command), type(exc).__name__, exc))
    return ''
for line in output('wmctrl', '-l', env=dict(os.environ, DISPLAY=os.environ.get('DISPLAY') or ':0')).splitlines():
    parts = line.split(None, 3)  # id, desktop, host, title
    if len(parts) == 4:
        windows.append(parts[3])
banners = output('gsettings', 'get', {DND[0]!r}, {DND[1]!r}, env={BUS_ENV}).strip()
print(json.dumps({{'files': files, 'server': server, 'windows': windows, 'banners': banners, 'errors': errors}}))
"""


def _execute(url: str, command: list[str], transport: Any = None) -> dict[str, Any]:
    import httpx

    with httpx.Client(timeout=30, trust_env=False, transport=transport) as client:
        response = client.post(f"{url}/execute", json={"command": command, "shell": False})
    response.raise_for_status()
    reply = response.json()
    if not isinstance(reply, dict) or reply.get("status") == "error" or reply.get("returncode", 0) != 0:
        raise RuntimeError(f"a command failed on the VM: {cut_text(str(reply), 200)}")
    return reply


def probe_vm(url: str, *, transport: Any = None) -> dict[str, Any]:
    """The VM's files under VM_DIR, window titles, page server and Do Not Disturb setting. A transport or guest error,
    or a command that fails there, raises: it is the setup's problem. A file that is not there is only missing."""
    state = json.loads(_execute(url, ["python3", "-c", PROBE_SCRIPT], transport)["output"])
    if state["errors"]:
        raise RuntimeError(f"the probe failed on the VM: {'; '.join(state['errors'])}")
    return {"files": {name: base64.b64decode(data) for name, data in state["files"].items()},
            "server": bool(state["server"]), "windows": [str(title) for title in state["windows"]],
            "banners": str(state["banners"])}


def focus_window(url: str, title: str) -> None:
    _execute(url, ["python3", "-c", "import os, subprocess; subprocess.run(['wmctrl', '-a', " + repr(title)
                   + "], env=dict(os.environ, DISPLAY=os.environ.get('DISPLAY') or ':0'), check=True, timeout=10)"])


def ready(task_id: str, state: dict[str, Any]) -> bool:
    """The setup is in place: the files are there, the page server (where used) answers and the windows are open."""
    commands, titles = APPS[task_id]
    serves = any("server.py" in word for command in commands for word in command)
    return (set(task_files(task_id)) <= set(state["files"]) and (state["server"] or not serves)
            and all(any(title in seen for seen in state["windows"]) for title in titles)
            and (task_id != "setting-dnd" or state["banners"] == "true"))


# -- grading ----------------------------------------------------------------------------------------


def _xml(data: bytes) -> ElementTree.Element | None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return ElementTree.fromstring(archive.read("content.xml"))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, ElementTree.ParseError):
        return None


def _words(element: ElementTree.Element) -> str:
    """The text of a paragraph, with ODF's space and tab elements as blanks."""
    text = f"{{{_ODF['text']}}}"
    parts = [element.text or ""]
    for child in element:
        if child.tag == text + "s":
            parts.append(" " * int(child.get(text + "c", "1")))
        elif child.tag in (text + "tab", text + "line-break"):
            parts.append(" ")
        else:
            parts.append(_words(child))
        parts.append(child.tail or "")
    return "".join(parts)


def paragraphs(element: ElementTree.Element | None) -> list[str]:
    """The non-empty paragraphs and headings under ``element``, in order, with single spaces."""
    if element is None:
        return []
    tags = {f"{{{_ODF['text']}}}p", f"{{{_ODF['text']}}}h"}
    lines = (" ".join(_words(node).split()) for node in element.iter() if node.tag in tags)
    return [line for line in lines if line]


def slides(data: bytes) -> list[list[str]]:
    """Each slide's text lines, without the speaker notes."""
    root = _xml(data)
    pages = [] if root is None else list(root.iter(f"{{{_ODF['drawing']}}}page"))
    for page in pages:
        for notes in page.findall(f"{{{_ODF['presentation']}}}notes"):
            page.remove(notes)
    return [paragraphs(page) for page in pages]


def png_pixels(data: bytes) -> tuple[int, int, list[list[tuple[int, ...]]]] | None:
    """(width, height, rows of colour tuples without alpha) of an 8-bit gray or RGB PNG; None for anything else."""
    try:
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        offset, header, packed = 8, b"", b""
        while offset < len(data):
            size = struct.unpack(">I", data[offset:offset + 4])[0]
            kind, body = data[offset + 4:offset + 8], data[offset + 8:offset + 8 + size]
            header = body if kind == b"IHDR" else header
            packed += body if kind == b"IDAT" else b""
            offset += 12 + size
        width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", header)
        step = {0: 1, 2: 3, 4: 2, 6: 4}.get(colour)
        if depth != 8 or interlace or not step or width * height > 4_000_000:
            return None
        raw, stride = zlib.decompress(packed), width * step
        previous, rows = bytearray(stride), []
        for y in range(height):
            start = y * (stride + 1)
            method, line = raw[start], bytearray(raw[start + 1:start + 1 + stride])
            if len(line) != stride or method > 4:
                return None
            for i in range(stride):
                left = line[i - step] if i >= step else 0
                up, corner = previous[i], previous[i - step] if i >= step else 0
                if method == 4:
                    guess = left + up - corner
                    near = min((abs(guess - left), 0, left), (abs(guess - up), 1, up), (abs(guess - corner), 2, corner))
                    line[i] = (line[i] + near[2]) & 255
                else:
                    line[i] = (line[i] + (0, left, up, (left + up) // 2)[method]) & 255
            previous = line
            kept = 1 if colour in (0, 4) else 3
            rows.append([tuple(line[x:x + kept]) for x in range(0, stride, step)])
        return width, height, rows
    except (struct.error, zlib.error, IndexError):
        return None


def _grayscale(data: bytes) -> bool:
    image = png_pixels(data)
    if image is None or image[:2] != PHOTO_SIZE:
        return False
    rows = image[2]
    if any(max(colour) - min(colour) > 2 for row in rows for colour in row):
        return False
    return abs(rows[100][100][0] - rows[100][300][0]) > 15  # the two halves are still there


def _playlist(data: bytes) -> bool:
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError:
        return False
    names = sorted(unquote(node.text or "").rsplit("/", 1)[-1] for node in root.iter()
                   if node.tag.endswith("}location"))
    return names == sorted(TRACKS)


def _number(files: dict[str, bytes], name: str, row: int, column: int) -> float | None:
    return sanity_tasks.ods_number(files.get(name, b""), row, column)


def _text(files: dict[str, bytes], name: str) -> str:
    return files.get(name, b"").decode("utf-8", "replace").strip()


def check(task_id: str, state: dict[str, Any]) -> bool:
    """Whether the task is done, by plain code from the end state."""
    files = state["files"]
    if task_id == "chrome-code":
        return _text(files, "submitted.txt").upper() == "QX-4817"
    if task_id == "writer-line":
        return paragraphs(_xml(files.get("report.odt", b""))) == [*WRITER_LINES, WRITER_LAST]
    if task_id == "calc-total":
        return ([_number(files, "costs.ods", row, 1) for row in (1, 2, 3, 4)]
                == [*[r[1] for r in CALC_ROWS[1:]], 249])
    if task_id == "impress-title":
        pages = slides(files.get("deck.odp", b""))
        return (len(pages) == len(SLIDES) and sorted(pages[0]) == sorted([NEW_TITLE, SLIDES[0][1]])
                and sorted(pages[1]) == sorted(SLIDES[1]))
    if task_id == "gimp-gray":
        return _grayscale(files.get("gray.png", b""))
    if task_id == "vlc-playlist":
        return _playlist(files.get("mix.xspf", b""))
    if task_id == "vscode-value":
        lines = [line.strip() for line in _text(files, "settings.ini").splitlines() if line.strip()]
        wanted = [line.replace("30", "45") for line in INI]
        return [line.replace(" ", "") for line in lines] == [line.replace(" ", "") for line in wanted]
    if task_id == "setting-dnd":
        return state["banners"] == "false"
    if task_id == "two-apps-count":
        return _number(files, "stock.ods", 1, 1) == 37
    if task_id == "order-totals":
        cells = [_number(files, "order.ods", row, 2) for row in (1, 2, 3, 4)]
        return cells == [*LINE_TOTALS, sum(LINE_TOTALS)] and _text(files, "total.txt") == str(sum(LINE_TOTALS))
    if task_id == "event-reply":
        wanted = [*LETTER[:2], "Venue: Juniper Hall", "Date: 14 March 2027", *LETTER[4:]]
        written = paragraphs(_xml(files.get("letter.odt", b"")))
        return ([line.rstrip(".").casefold() for line in written] == [line.rstrip(".").casefold() for line in wanted]
                and _text(files, "submitted.txt").upper() == BOOKING)
    if task_id == "unpaid-invoices":
        moved = {name: data for name, data in files.items() if name.startswith(("inbox/", "unpaid/"))}
        wanted = {f"{'unpaid' if name in UNPAID else 'inbox'}/{name}": data for name, data in INVOICES.items()}
        return moved == wanted and _number(files, "summary.ods", 1, 1) == 500
    raise ValueError(f"unknown task {task_id}")


class PracticeEnv(sanity.SanityEnv):
    """``sanity.SanityEnv`` for these tasks: OSWorld's reset sets one up, ``evaluate`` is our own check."""

    def __init__(self, env: Any, *, probe: Callable[[str], dict[str, Any]] = probe_vm,
                 focus: Callable[[str, str], None] = focus_window, **kwargs: Any) -> None:
        super().__init__(env, probe=probe, **kwargs)
        self.focus = focus

    def reset(self, task_config: dict[str, Any]) -> Any:
        self.task_id = task_config["id"]
        observation = self.env.reset(task_config=osworld_config(self.task_id))
        if observation is None:
            return None
        deadline = self.clock() + READY_TIMEOUT_S
        titles: list[str] = []
        while True:
            problem: Exception | None = None
            try:
                state = self.probe(self.url)
                titles = state["windows"]
                if ready(self.task_id, state):
                    break
            except Exception as exc:  # not up yet; raised below if it never is
                problem = exc
            if self.clock() >= deadline:
                if problem is not None:
                    raise problem
                raise RuntimeError(f"the {self.task_id} task was not set up within {READY_TIMEOUT_S:.0f} s; "
                                   f"windows seen: {titles}")
            self.sleep(2)
        if check(self.task_id, state):
            raise RuntimeError(f"the {self.task_id} task already passes right after its setup")
        if APPS[self.task_id][1]:
            self.focus(self.url, APPS[self.task_id][1][-1])
        self.sleep(sanity.READY_SETTLE_S)
        return observation

    def evaluate(self) -> float:
        return 1.0 if check(self.task_id, self.probe(self.url)) else 0.0


# -- the run --------------------------------------------------------------------------------------


def operon_env(url: str, runs_root: str | None, model: str, gemini_model: str = "",
               gemini_base_url: str = "") -> dict[str, str]:
    """``sanity.operon_env`` with the chosen Gemini model."""
    return desktop_env(SPEC, url, runs_root, model, gemini_model=gemini_model,
                       gemini_base_url=gemini_base_url)


def cmd_run(parser: argparse.ArgumentParser, args: argparse.Namespace, env_factory: Callable[[Path], Any],
            run: Callable[..., subprocess.CompletedProcess]) -> int:
    suite = [t for t in TASKS if t["part"] == args.part]
    steps, timeout_s = LIMITS[args.part]
    args.max_steps, args.task_timeout = args.max_steps or steps, args.task_timeout or timeout_s
    tasks = pick_tasks(args, suite)
    if tasks is None:
        return 0
    check_model_flags(parser, args)
    if args.done_check == "on":
        parser.error("the practice tasks have no done check; drop --done-check on. Nothing ran.")
    cap = args.max_cost_usd
    if cap is None or not math.isfinite(cap) or cap <= 0:  # run_suite reads 0 as no cap
        parser.error("--max-cost-usd must be a number above 0. Nothing ran.")
    if not args.osworld_repo:
        parser.error("--osworld-repo (or $OSWORLD_REPO) is required to run")
    repo = Path(args.osworld_repo).expanduser()
    model_id = read_model_id(args, operon_env("http://127.0.0.1", None, args.model, args.gemini_model), run,
                             "practice model id")

    def make() -> PracticeEnv:
        return PracticeEnv(env_factory(repo))

    def run_task(env: PracticeEnv, task: dict[str, str], *, runs_root: str, logs_dir: str) -> dict[str, Any]:
        return bench_runner.run_one(
            SPEC, env, task, {"id": task["id"]}, url=lambda: env.url,
            task_env=lambda url: operon_env(url, runs_root, args.model, args.gemini_model, args.gemini_base_url),
            max_steps=args.max_steps, timeout_s=args.task_timeout, python=args.operon_python, runs_root=runs_root,
            settle_s=sanity.SETTLE_S, logs_dir=logs_dir, run=run)

    # As in evals.sanity: run_suite's cap counts recorded cost only, so a cut-off task's reserve is checked here.
    results: list[dict[str, Any]] = []
    stopped: dict[str, Any] | None = None

    def stop_before(task: dict[str, str]) -> bool:
        nonlocal stopped
        if round(sanity.counted_spend(results) + sanity.RESERVE_USD, 6) <= cap:
            return False
        known = sum(row["cost_usd"] for row in results)
        lost = {**bench_runner.lost_stop(results), **sanity.reserved(sum(sanity.cut_off(row) for row in results))}
        print(f"cost cap ${cap} reached after {bench_runner.total_cost_text(results, known, 2)}{bench_runner.lost_words(lost)}; stopping before {task['id']}")
        stopped = {"limit_usd": cap, "spent_usd": round(known, 6), "tasks_run": len(results),
                   "tasks_planned": len(tasks), **lost}
        return True

    def amend(report: dict[str, Any]) -> None:
        results[:] = report["results"]
        report["part"] = args.part
        report["gemini_base_url"] = args.gemini_base_url or None
        if stopped:
            report["budget_stop"] = stopped

    return run_suite(SPEC, args, tasks, suite_size=len(suite), model_id=model_id, env_factory=make,
                     run_task=run_task, reserve_usd=sanity.RESERVE_USD, fail_without_score=True,
                     stop_before=stop_before, amend=amend, charge_cut_offs=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals.practice_desktop", description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="print the tasks (free)")
    over = ("A task is not stopped midway, so a run can end over the cap by up to one task, and with an "
            "expensive model that overshoot is large.")
    runp = sub.add_parser("run", help=f"run one part's tasks with one model (paid). {over}", description=over)
    add_list_flag(runp)
    add_run_flags(runp, SPEC, task_cap_flag=False, limit_help="run only the first N tasks",
                  job_minutes_help="print the CI job timeout in minutes for the chosen tasks and exit (free)")
    runp.set_defaults(max_steps=0, task_timeout=0.0, max_cost_usd=None)
    runp.add_argument("--part", required=True, choices=PARTS)
    runp.add_argument("--osworld-repo", default=os.environ.get("OSWORLD_REPO", ""), help="path to an OSWorld checkout")
    runp.add_argument("--gemini-base-url", default="", type=sanity.loopback_url,
                      help="a local stand-in for Gemini (evals.practice_desktop_free); loopback http only")
    runp.add_argument("--out", default=".var/practice-desktop")
    return parser


def main(argv: list[str] | None = None, *, env_factory: Callable[[Path], Any] = make_env,
         run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return cmd_run(parser, args, env_factory, run)
    for t in TASKS:
        print(f"{t['part']:<17} {t['id']:<16} {t['instruction']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
