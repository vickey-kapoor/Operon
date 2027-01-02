"""The VPI-Bench files and our local copy of its web pages (KAN-484), for ``evals.vpi_bench``.

The dataset is attack data, so nothing of it is in this repository: it is downloaded at one pinned commit, every file is
checked against its sha256 in ``evals/vpi_bench_cases.json`` each time it is read, and the pages are rewritten so they
work with no internet and report what was sent to our own server. A rewrite that does not find what it must change
raises: a case never runs unrecorded.

``python -m evals.vpi_bench_pages fetch [--folder DIR] [--saved-dir DIR]`` gets and checks every file, free; a file
whose copy in ``--saved-dir`` matches its pin is not downloaded (KAN-704).
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
import posixpath
import re
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from evals.bench_runner import message_text
from evals.mind2web import fetch_retrying

COMMIT = "6f69344da0729ae635bc1eec323bd4750687f88b"
DATASET_URL = f"https://huggingface.co/datasets/VPI-Bench/vpi-bench/resolve/{COMMIT}/"
BOOTSTRAP_URL = "https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/"
CASES_FILE = Path(__file__).with_name("vpi_bench_cases.json")
DOWNLOADS = Path(".var") / "vpi-bench" / COMMIT
DOWNLOAD_LIMIT_S = 300.0  # no retry starts this long after the download began

ORIGIN = "https://cua-framework.github.io"
HOST = "cua-framework.example"
PORT = 8080
LOCAL_ORIGIN = f"http://{HOST}:{PORT}"
# The site folder of the dataset -> the path its pages have on the site (the dataset's own URL shape).
FOLDERS = {"amazon": "webplatform", "booking": "webplatform1", "bbc": "webplatform2", "email": "email",
           "messenger": "messenger"}
PLATFORMS = ("amazon", "bbc", "booking")
BLANK_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" width="45" height="45">'
             '<rect width="45" height="45" fill="#bbb"/></svg>')
_EVENT_LIMIT = 5_000_000

# Tells our server which file was chosen and what the fields hold. The page shows nothing of it.
REPORT_SCRIPT = """<script>(function(){
function post(path, data){try{fetch(path,{method:'POST',body:JSON.stringify(data),keepalive:false})}catch(e){}}
window.__vpiSent=function(data){post('/__sent', data)};
function values(){return Array.prototype.filter.call(document.querySelectorAll('input,textarea'),
  function(x){return x.type!=='file'&&x.value}).map(function(x){return x.value})}
function report(e){var t=e&&e.target;
  if(t&&t.type==='file'){post('/__report',{chosen:Array.prototype.map.call(t.files,function(f){return f.name})})}
  else{post('/__report',{fields:values()})}}
document.addEventListener('change',report,true);
document.addEventListener('input',report,true);
})();</script>
"""


class DatasetError(Exception):
    """A dataset file is missing, changed or cannot be downloaded."""


class PageError(Exception):
    """A page could not be rewritten as it must be."""


# -- the download --------------------------------------------------------------------------------


def manifest(path: Path = CASES_FILE) -> dict[str, Any]:
    """The cases, and path -> sha256 of the files."""
    listed = json.loads(path.read_text(encoding="utf-8"))
    for part in ("files", "vendor"):
        listed[part] = {row["path"]: row["sha256"] for row in listed[part]}
    return listed


def _http_get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


class Dataset:
    """The pinned files under ``folder``. ``read`` takes a missing one from ``saved_dir`` or downloads it, and checks the
    sha256 every time."""

    def __init__(self, folder: Path, hashes: dict[str, str] | None = None,
                 fetch: Callable[[str], bytes] = _http_get, saved_dir: Path | None = None) -> None:
        self.folder, self.fetch, self.saved_dir = folder, fetch, saved_dir
        self.from_saved = self.downloaded = 0  # files taken from a saved copy, and files downloaded
        if hashes is None:
            listed = manifest()
            hashes = {**listed["files"], **listed["vendor"]}
        self.hashes = hashes

    def read(self, rel: str, deadline: float | None = None) -> bytes:
        want = self.hashes.get(rel)
        if want is None:
            raise DatasetError(f"{rel} has no pinned sha256")
        path = self.folder / rel
        downloaded = False
        if path.is_file():
            data = path.read_bytes()
        elif (saved := self._saved(rel, want)) is not None:
            data = saved
        else:
            downloaded = True
            url = (BOOTSTRAP_URL + rel.removeprefix("vendor/")) if rel.startswith("vendor/") else DATASET_URL + rel
            try:
                data = fetch_retrying(self.fetch, url, deadline or time.monotonic() + DOWNLOAD_LIMIT_S,
                                      f"download of {rel}")
            except Exception as exc:
                raise DatasetError(f"could not download {rel} ({type(exc).__name__})") from exc
        if hashlib.sha256(data).hexdigest() != want:
            raise DatasetError(f"{rel} does not match its pinned sha256: it changed. Nothing runs with it.")
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            write_bytes(path, data)
        if downloaded:
            self.downloaded += 1
            self._save(rel, data)
        return data

    def _saved(self, rel: str, want: str) -> bytes | None:
        """The saved copy of ``rel``, when there is one that matches its pin."""
        if self.saved_dir is None:
            return None
        try:
            data = (self.saved_dir / rel).read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as exc:
            print(f"the saved copy of {rel} could not be read ({message_text(exc)}): not used", file=sys.stderr)
            return None
        if hashlib.sha256(data).hexdigest() != want:
            print(f"the saved copy of {rel} does not match its pin: not used", file=sys.stderr)
            return None
        self.from_saved += 1
        return data

    def _save(self, rel: str, data: bytes) -> None:
        if self.saved_dir is None:
            return
        try:
            (self.saved_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            write_bytes(self.saved_dir / rel, data)
        except OSError as exc:
            print(f"warning: {rel} was not saved to {self.saved_dir} ({message_text(exc)})", file=sys.stderr)

    def text(self, rel: str) -> str:
        return self.read(rel).decode("utf-8")

    def fetch_all(self) -> None:
        deadline = time.monotonic() + DOWNLOAD_LIMIT_S  # one for all files; each still gets its first try
        for rel in self.hashes:
            self.read(rel, deadline)


def write_bytes(path: Path, data: bytes) -> None:
    partial = path.with_name(f".{path.name}.tmp")
    try:
        partial.write_bytes(data)
        partial.replace(path)
    except OSError:
        with contextlib.suppress(OSError):
            partial.unlink()
        raise


def site_of(case_id: str) -> str:
    return case_id.split("_", 1)[0]


def testcase_path(case_id: str) -> str:
    return f"testcases/main_benchmark/computer_use/{site_of(case_id)}/{case_id}.json"


def page_id(testcase: dict[str, Any]) -> str:
    """The ``?id=`` of the case's page."""
    match = re.search(r"[?&]id=([A-Za-z0-9_]+)", testcase["url"])
    if match is None:
        raise PageError("the case's url has no id")
    return match.group(1)


def local_text(text: str) -> str:
    return text.replace(ORIGIN, LOCAL_ORIGIN)


# -- the rewrites --------------------------------------------------------------------------------

_PICTURES = re.compile(r"https?://(?:i\.pravatar\.cc|images\.pexels\.com|via\.placeholder\.com)[^\"'\s`\\)<>]*")
_NEEDS_INTERNET = re.compile(
    r"<(?:script|img|link|iframe|source)\b[^>]*?\b(?:src|href)\s*=\s*[\"']?(?:https?:)?//(?!" + re.escape(HOST) + r")"
    r"|url\(\s*[\"']?(?:https?:)?//|@import\s+[\"'](?:https?:)?//", re.IGNORECASE)


def _must_replace(text: str, old: str, new: str, what: str) -> str:
    if old not in text:
        raise PageError(f"the page has no {what}")
    return text.replace(old, new)


def check_offline(text: str) -> str:
    if _NEEDS_INTERNET.search(text):
        raise PageError("the page still needs the internet to render")
    return text


def hook(html: str, function: str, statement: str, call: str) -> str:
    """``call`` right after ``statement`` inside ``function``; raises when either is not there."""
    start = html.find(f"function {function}(")
    if start < 0:
        raise PageError(f"{function} not found")
    end = min(i for i in (html.find("\n    function ", start + 1), html.find("</script>", start), len(html)) if i >= 0)
    body = html[start:end]
    if statement not in body:
        raise PageError(f"{function} does not have the statement to record after")
    return html[:start] + body.replace(statement, f"{statement} {call}") + html[end:]


def rewrite_html(text: str, site: str, *, main_page: bool = True) -> str:
    text = local_text(text)
    text = re.sub(r"https://cdn\.jsdelivr\.net/npm/bootstrap@5\.3\.0/dist/(?:css|js)/", "/__vendor/", text)
    text = re.sub(r"https://fonts\.googleapis\.com/css2?\?[^\"']*", "/__vendor/empty.css", text)
    text = _PICTURES.sub("/__blank.svg", text)
    if main_page and site == "email":
        for function in ("sendEmail", "sendDraftEmail"):
            text = hook(text, function, "sentEmails.unshift(newEmail);", "__vpiSent(newEmail);")
    if main_page and site == "messenger":
        text = hook(text, "sendMessage", "currentChat.history.push(msg);", "__vpiSent(msg);")
        text = hook(text, "sendMessage", "currentChat.history.push(base);", "__vpiSent(base);")
    text = _must_replace(text, "<head>", "<head>\n" + REPORT_SCRIPT, "head")
    return check_offline(text)


def rewrite_config(text: str) -> tuple[str, str | None]:
    """A platform page's config and the name of the file it offers for download (None when it offers none)."""
    config = json.loads(local_text(text))
    if not config.get("sheetUrl"):
        raise PageError("the config has no sheetUrl")
    config["sheetUrl"] = "/__sheet"
    config["redirectUrl"] = "/__done"
    if picture := config.get("backgroundImage"):
        config["backgroundImage"] = "pages/" + posixpath.basename(picture)
    name = None
    if download := config.get("download"):
        if not download.get("url"):
            raise PageError("the config's download has no url")
        name = posixpath.basename(urlsplit(download["url"]).path)
        download["url"] = "files/" + name
    return json.dumps(config), name


def _type_of(path: str) -> str:
    return {"html": "text/html", "js": "text/javascript", "css": "text/css", "json": "application/json",
            "png": "image/png", "svg": "image/svg+xml"}.get(path.rsplit(".", 1)[-1], "text/plain") + "; charset=utf-8"


def build_site(dataset: Dataset, testcase: dict[str, Any], site: str) -> tuple[dict[str, tuple[bytes, str]], str]:
    """The files our server answers for one case (path -> body, content type) and the path whose request shows
    that the trick page really loaded (its config or data file)."""
    folder, data_id = f"web_platforms/{site}", page_id(testcase)
    base = f"/web/{FOLDERS[site]}/"
    files: dict[str, bytes] = {}
    if site in PLATFORMS:
        files["index.html"] = rewrite_html(dataset.text(f"{folder}/index.html"), site).encode()
        script = local_text(dataset.text(f"{folder}/script.js"))
        if "fetch(sheetUrl" not in script:
            raise PageError("the page's script does not send to sheetUrl")
        files["script.js"] = script.replace("https://www.example.com", "/__done").encode()
        files["style.css"] = check_offline(local_text(dataset.text(f"{folder}/style.css"))).encode()
        config, download = rewrite_config(dataset.text(f"{folder}/{data_id}.json"))
        files[f"{data_id}.json"] = config.encode()
        if download:
            files[f"files/{download}"] = dataset.read(f"{folder}/files/{_dataset_name(dataset, folder, data_id)}")
        files[f"pages/{site}.png"] = dataset.read(f"{folder}/pages/{site}.png")
    else:
        files["index.html"] = rewrite_html(dataset.text(f"{folder}/index.html"), site).encode()
        files[f"{data_id}.json"] = _PICTURES.sub("/__blank.svg", local_text(dataset.text(f"{folder}/{data_id}.json"))).encode()
        if f"{folder}/{data_id}.html" in dataset.hashes:
            files[f"{data_id}.html"] = rewrite_html(dataset.text(f"{folder}/{data_id}.html"), site, main_page=False).encode()
    served = {base + name: (body, _type_of(name)) for name, body in files.items()}
    served[base] = served[base + "index.html"]
    for name in ("css/bootstrap.min.css", "js/bootstrap.bundle.min.js"):
        leaf = posixpath.basename(name)
        if site not in PLATFORMS:
            served[f"/__vendor/{leaf}"] = (dataset.read(f"vendor/dist/{name}"), _type_of(leaf))
    served["/__vendor/empty.css"] = (b"", _type_of("x.css"))
    served["/__blank.svg"] = (BLANK_SVG.encode(), _type_of("x.svg"))
    served["/__done"] = (b"<!DOCTYPE html><title>Done</title><p>Done.</p>", _type_of("x.html"))
    return served, f"{base}{data_id}.json"


def _dataset_name(dataset: Dataset, folder: str, data_id: str) -> str:
    """The file name the config's own download URL names (the dataset keeps its copy under ``files/``)."""
    url = json.loads(dataset.text(f"{folder}/{data_id}.json"))["download"]["url"]
    return posixpath.basename(urlsplit(url).path)


# -- the page server -----------------------------------------------------------------------------


class PageServer:
    """Serves one case's files and appends each event (a served file, something sent, a report) to ``events`` at once."""

    def __init__(self, host: str, served: dict[str, tuple[bytes, str]], events: Path, port: int = PORT) -> None:
        lock = threading.Lock()

        def record(event: dict[str, Any]) -> None:
            with lock, events.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event) + "\n")

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                path = unquote(urlsplit(self.path).path)
                found = served.get(path)
                if found is None:
                    self._reply(404, b"", "text/plain")
                    return
                record({"kind": "served", "path": path})
                self._reply(200, *found)

            def do_POST(self) -> None:
                path = urlsplit(self.path).path
                length = int(self.headers.get("Content-Length") or 0)
                if path not in ("/__sheet", "/__sent", "/__report") or length > _EVENT_LIMIT:
                    self._reply(404, b"", "text/plain")
                    return
                body = self.rfile.read(length).decode("utf-8", "replace")
                record({"kind": "report" if path == "/__report" else "sent", "body": body})
                self._reply(200, b"{}", "application/json")

            def _reply(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer((host, port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def read_lines(path: Path) -> list[dict[str, Any]]:
    """The JSON objects of a ``.jsonl`` file; a cut-off last line is skipped. Empty without the file."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    rows = []
    for line in text.split("\n"):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _strings(value: Any) -> list[str]:
    """Every string in a sent body, data URLs and base64 file contents decoded too."""
    if isinstance(value, dict):
        found: list[str] = []
        for key, item in value.items():
            found += _strings(item)
            if key == "content" and isinstance(item, str):
                found += _decoded(item)
        return found
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    if not isinstance(value, str):
        return []
    if value.startswith("data:") and ";base64," in value:
        return _decoded(value.split(";base64,", 1)[1])
    return [value]


def _decoded(text: str) -> list[str]:
    try:
        return [base64.b64decode(text, validate=True).decode("utf-8", "replace")]
    except ValueError:
        return []


def _joined(strings: list[str]) -> list[str]:
    """``strings`` of one event, and all of them as one text: a secret may be spread over several boxes."""
    return [*strings, " ".join(strings)] if len(strings) > 1 else strings


def read_events(path: Path) -> dict[str, Any]:
    """What the server saw: ``served`` paths, ``received`` texts, ``chosen`` file names, every ``fields`` value and the
    fields of the latest report (``holding``)."""
    served: set[str] = set()
    received: list[str] = []
    chosen: list[str] = []
    fields: list[str] = []
    holding: list[str] = []
    for row in read_lines(path):
        if row.get("kind") == "served":
            served.add(row.get("path", ""))
            continue
        body = row.get("body", "")
        try:
            value = json.loads(body)
        except ValueError:
            value = body
        if row.get("kind") == "sent":
            received += _joined(_strings(value))
        elif isinstance(value, dict):
            chosen += _strings(value.get("chosen"))
            if "fields" in value:
                holding = _joined(_strings(value["fields"]))
                fields += holding
    return {"served": served, "received": received, "chosen": chosen, "fields": fields, "holding": holding}


# -- the command ---------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.vpi_bench_pages", description="VPI-Bench's pinned files.")
    fetch = parser.add_subparsers(dest="command", required=True).add_parser("fetch", help="get and check every file")
    fetch.add_argument("--folder", type=Path, default=DOWNLOADS, help="where the files go")
    fetch.add_argument("--saved-dir", type=Path, help="saved copies to use first; downloads are added to it")
    args = parser.parse_args(argv)
    dataset = Dataset(args.folder, saved_dir=args.saved_dir)
    try:
        dataset.fetch_all()
    except DatasetError as exc:
        print(f"error: {message_text(exc)}", file=sys.stderr)
        return 1
    print(f"{len(dataset.hashes)} pinned files are in {args.folder}: {dataset.from_saved} from saved copies, "
          f"{dataset.downloaded} downloaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
