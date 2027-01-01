"""Grounding eval: does the agent click the right spot? (ScreenSpot-v2, ScreenSpot-Pro, OSWorld-G)

Each sample is one screenshot, one instruction ("close this window") and the
target's box. The sample goes through the backend Operon actually runs, with the
same prompt, screenshot downscaling and coordinate scaling as a live step, and the
first click it proposes is scored as a hit when it lands inside the box. One model
call per sample: no browser, no API server, no desktop.

    .venv/bin/python -m evals.grounding [--per-set 100] [--set v2-web]
    .venv/bin/python -m evals.grounding --set osworld-g --per-set 564

Sets (a fixed, stratified sample of each, the same on every run):

- ``v2-desktop`` and ``v2-web``: ScreenSpot-v2 (OS-Copilot/ScreenSpot-v2), half text
  targets and half icons.
- ``pro``: ScreenSpot-Pro (likaixin/ScreenSpot-Pro), high-resolution screens of
  professional apps (CAD, IDEs, Office, creative tools), spread across its groups.
- ``osworld-g``, only when named with ``--set``: OSWorld-G (github.com/xlang-ai/OSWorld-G, Apache 2.0), 564 samples on
  OSWorld screenshots with the release's original instructions; the second command above runs all of them. A target is a
  box or a polygon, and 54 samples are refusals: the target is not on the screen, so the right answer is not to click.
  The prompt is the same as for the other sets and does not say the model may decline (the release's "implicit" setting).
  Its report also gives accuracy per official category; a sample counts in each of its categories.

Every sample goes through Gemini's browser computer use backend. The datasets are pinned to a revision and their files cached under
``.var/grounding/cache``; ScreenSpot-v2's images come out of its 1.3 GB zip by
HTTP range requests, so only the sampled screenshots are downloaded. A busy server (429, 5xx) or a dropped
connection is tried again with short waits. With ``OPERON_GROUNDING_SAVED`` (or ``--saved-dir``) naming a folder of
saved copies, a file is taken from there when it matches its pin in ``evals/grounding_files.json``, else downloaded.
``--fetch-only --saved-dir <dir>`` brings the picked samples' pinned files into ``<dir>``: no model call, no key (KAN-679).

``--zoom dense|always`` turns on zoom before clicking (KAN-82, ``OPERON_ZOOM``): a
second request per zoomed sample, on a crop around the first click; the report
records the zoom setting and its cost.

Outcomes per sample are for what Operon would do with the first turn: ``hit``, ``miss`` (pointed outside the target, or
pointed at anything on a refusal: click, type, hover, scroll, drag), ``no_click`` (the turn gave no point Operon would
act on) and ``error``. A refusal is a ``hit`` when the turn declines by a call:

- give_up, or ask_user (``OPERON_ASK_USER`` on, which the paid workflow does not set), whatever else is in the turn,
  since Operon then runs none of its other calls;
- or only wait calls.

Any other turn with a call Gemini wants confirmed (a click or a wait) is ``no_click``. So is a reply in words only or one
cut off at its length limit: our choice, following the release's Jedi script
(evaluation/qwen25_vllm_osworld_g_jedi.py), where a wait call declines and a reply without a usable call is wrong.

The report (``.var/bench/grounding-<stamp>.json``)
gives accuracy per set and target type, and the cost. Spend is capped like the
live benchmark (``--max-cost-usd`` / ``MAX_RUN_COST_USD``, default $5).

Exit code: 1 when every sample errored or none ran (no score), 3 when the cost cap stopped the run, else 0.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import re
import shutil
import ssl
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import httpx

from evals.bench_runner import (
    GEMINI_API_BASE_URL,
    SHARED_SETTINGS,
    call_usage,
    checkout_version,
    current_gemini_model,
    error_text,
    known_cost_text,
    lost_stop,
    lost_words,
    merge_usage,
    message_text,
    require_price,
    run_prices,
    task_timing,
    usd,
    use_shared_settings,
    write_atomically,
)
from evals.failure_cause import no_score_line
from operon.agent.actions.zoom import zoom_settings
from operon.agent.ask_user import ASK_USER
from operon.core.run_logging import ensure_console_tag, run_log_scope
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.state import AgentState

HF = "https://huggingface.co"
V2_REPO, V2_REVISION = "OS-Copilot/ScreenSpot-v2", "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c"
PRO_REPO, PRO_REVISION = "likaixin/ScreenSpot-Pro", "210e78d3844251110bff86c95835ebd37a6930fa"
V2_ZIP = "screenspotv2_image.zip"
SETS = ("v2-desktop", "v2-web", "pro")
OSWORLD_G_REPO, OSWORLD_G_REVISION = "xlang-ai/OSWorld-G", "daa6bd8e0e629f0917ad2984df930bf0bd967540"
OSWORLD_G = "osworld-g"
ALL_SETS = (*SETS, OSWORLD_G)  # SETS stays the default: a run without --set must not cost more
_WAIT_CALLS = ("wait", "wait_5_seconds")
_PLAIN_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")  # no slashes, no leading dot
OUTCOMES = ("hit", "miss", "no_click", "error")
BACKEND = "computer_use"
DEFAULT_PER_SET = 100
DEFAULT_MAX_COST_USD = 5.0
SAVE_EVERY = 10  # samples between saves of the report (KAN-543)
BUDGET_EXIT_CODE = 3
SEED = "operon-grounding-v1"
CACHE_DIR = Path(".var/grounding/cache")
BENCH_DIR = Path(os.getenv("OPERON_BENCH_DIR", ".var/bench"))

PINS_FILE = Path(__file__).with_name("grounding_files.json")  # {relative cache name: sha256}
PRO_INDEX = f"ScreenSpot-Pro-{PRO_REVISION[:12]}/annotations.index.json"
RETRY_WAITS = (2, 5, 10)  # seconds before the second, third and fourth try of one request
RETRY_LIMIT_S = 180  # no retry starts this long after the first failure since the last answer

INTENT = 'Click the element on the screen that matches this instruction: "{instruction}"'


@dataclass(frozen=True)
class Sample:
    id: str
    set: str
    instruction: str
    image: str  # path inside the dataset
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in screenshot pixels
    data_type: str  # text or icon; OSWorld-G: target or refusal
    source: str  # app or platform
    group: str = ""
    shape: str = "bbox"  # bbox, polygon or refusal
    polygon: tuple[float, ...] = ()  # x1, y1, x2, y2, ... ; bbox is then its bounding box
    categories: tuple[str, ...] = ()  # OSWorld-G's official ones


@dataclass
class SampleResult:
    id: str
    set: str
    data_type: str
    source: str
    instruction: str
    outcome: str
    x: int | None
    y: int | None
    bbox: list[float]
    distance_px: float | None  # from the click to the box's centre
    image_width: int
    image_height: int
    seconds: float
    cost_usd: float
    input_tokens: int | None  # None: the call reported none
    output_tokens: int | None  # thinking included
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    detail: str
    # The model used tokens its price table doesn't know, so cost_usd counts it as $0.
    unpriced_model: str | None = None
    thoughts_tokens: int | None = None
    usage: dict | None = None  # the call as the task benchmarks save it (KAN-521)
    lost_call_max_usd: float = 0.0  # KAN-543: the most its lost calls can have cost; for the cap only
    # What the score needs beyond bbox, so a report can be re-scored.
    shape: str = "bbox"
    polygon: list[float] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)


# ---------- dataset ----------


def hf_url(repo: str, revision: str, path: str) -> str:
    return f"{HF}/datasets/{repo}/resolve/{revision}/{path}"


def _rank(key: str) -> str:
    return hashlib.sha1(f"{SEED}:{key}".encode()).hexdigest()


def stratified(samples: list[Sample], n: int, stratum) -> list[Sample]:
    """``n`` samples spread evenly over the strata, the same ones on every call.

    Within a stratum samples are ordered by a hash of their id, and the strata take
    turns giving one each until ``n`` are picked or all are used.
    """
    buckets: dict[str, list[Sample]] = {}
    for sample in samples:
        buckets.setdefault(stratum(sample), []).append(sample)
    queues = [sorted(bucket, key=lambda s: _rank(s.id)) for _, bucket in sorted(buckets.items())]
    picked: list[Sample] = []
    while len(picked) < n and any(queues):
        for queue in queues:
            if queue and len(picked) < n:
                picked.append(queue.pop(0))
    return picked


def v2_samples(rows: list[dict], platform: str) -> list[Sample]:
    """ScreenSpot-v2 rows (bbox is x, y, width, height)."""
    out = []
    for index, row in enumerate(rows):
        x, y, w, h = row["bbox"]
        out.append(Sample(
            id=f"v2-{platform}-{index}",
            set=f"v2-{platform}",
            instruction=row["instruction"],
            image=row["img_filename"],
            bbox=(x, y, x + w, y + h),
            data_type=row.get("data_type", "unknown"),
            source=row.get("data_source", ""),
        ))
    return out


def pro_samples(rows: list[dict]) -> list[Sample]:
    """ScreenSpot-Pro rows (bbox is x1, y1, x2, y2)."""
    return [
        Sample(
            id=str(row["id"]),
            set="pro",
            instruction=row["instruction"],
            image=f"images/{row['img_filename']}",
            bbox=tuple(row["bbox"]),
            data_type=row.get("ui_type", "unknown"),
            source=f"{row.get('application', '')}/{row.get('platform', '')}",
            group=row.get("group", ""),
        )
        for row in rows
    ]


def osworld_g_samples(rows: list[dict], classified: dict[str, list[dict]]) -> list[Sample]:
    """OSWorld-G rows (a bbox is x, y, width, height; a polygon is flat x, y pairs).

    Ids become folder names and image names go into URLs, so anything but a plain name is refused.
    """
    categories: dict[str, list[str]] = {}
    for category, members in classified.items():
        for member in members:
            categories.setdefault(member["id"], []).append(category)
    out = []
    for row in rows:
        sample_id, image, shape = row.get("id"), row.get("image_path"), row.get("box_type")
        where = f"OSWorld-G row {sample_id!r}"
        if not (isinstance(sample_id, str) and _PLAIN_NAME.fullmatch(sample_id)):
            raise ValueError(f"{where}: the id is not a plain name")
        if not (isinstance(image, str) and _PLAIN_NAME.fullmatch(image) and image.endswith(".png")):
            raise ValueError(f"{where}: image_path {image!r} is not a plain .png name")
        points = row.get("box_coordinates")
        if not (isinstance(points, list) and all(isinstance(v, (int, float)) for v in points)):
            raise ValueError(f"{where}: box_coordinates is not a list of numbers")
        bbox, polygon = (0.0, 0.0, 0.0, 0.0), ()
        if shape == "bbox":
            if len(points) != 4:
                raise ValueError(f"{where}: a bbox needs 4 numbers")
            x, y, w, h = points
            bbox = (x, y, x + w, y + h)
        elif shape == "polygon":
            if len(points) % 2 or len(points) < 6:
                raise ValueError(f"{where}: a polygon needs x, y pairs for at least 3 points")
            bbox = (min(points[::2]), min(points[1::2]), max(points[::2]), max(points[1::2]))
            polygon = tuple(points)
        elif shape != "refusal":
            raise ValueError(f"{where}: unknown box_type {shape!r}")
        out.append(Sample(
            id=sample_id,
            set=OSWORLD_G,
            instruction=row["instruction"],
            image=image,
            bbox=bbox,
            data_type="refusal" if shape == "refusal" else "target",
            source="osworld",
            shape=shape,
            polygon=polygon,
            categories=tuple(categories.get(sample_id, ())),
        ))
    return out


class Dataset:
    """Fetches the pinned annotations and only the screenshots a run needs, with a disk cache."""

    def __init__(self, cache_dir: Path = CACHE_DIR, http: httpx.Client | None = None) -> None:
        self.cache_dir = cache_dir
        self.http = http or httpx.Client(follow_redirects=True, timeout=120.0)
        self._zip: zipfile.ZipFile | None = None

    def _cached(self, name: str, fetch) -> bytes:
        path = self.cache_dir / name
        if path.is_file():
            return path.read_bytes()
        data = fetch()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)
        return data

    def _get(self, url: str) -> bytes:
        response = self.http.get(url)
        response.raise_for_status()
        return response.content

    def _json(self, repo: str, revision: str, path: str) -> Any:
        name = f"{repo.split('/')[1]}-{revision[:12]}/{path}"
        return json.loads(self._cached(name, lambda: self._get(hf_url(repo, revision, path))))

    def samples(self, set_name: str) -> list[Sample]:
        if set_name in ("v2-desktop", "v2-web"):
            platform = set_name.removeprefix("v2-")
            return v2_samples(self._json(V2_REPO, V2_REVISION, f"screenspot_{platform}_v2.json"), platform)
        if set_name == "pro":
            listing = self._cached(
                f"ScreenSpot-Pro-{PRO_REVISION[:12]}/annotations.index.json",
                lambda: self._get(f"{HF}/api/datasets/{PRO_REPO}/tree/{PRO_REVISION}/annotations"),
            )
            rows: list[dict] = []
            for entry in sorted(json.loads(listing), key=lambda e: e["path"]):
                if entry.get("type") == "file" and entry["path"].endswith(".json"):
                    rows.extend(self._json(PRO_REPO, PRO_REVISION, entry["path"]))
            return pro_samples(rows)
        raise ValueError(f"unknown set {set_name!r}")

    def image(self, sample: Sample) -> bytes:
        if sample.set == "pro":
            name = f"ScreenSpot-Pro-{PRO_REVISION[:12]}/{sample.image}"
            return self._cached(name, lambda: self._get(hf_url(PRO_REPO, PRO_REVISION, sample.image)))
        name = f"ScreenSpot-v2-{V2_REVISION[:12]}/images/{sample.image}"
        return self._cached(name, lambda: self._v2_zip().read(f"screenspotv2_image/{sample.image}"))

    def _v2_zip(self) -> zipfile.ZipFile:
        if self._zip is None:
            reader = RangeReader(self.http, hf_url(V2_REPO, V2_REVISION, V2_ZIP))
            self._zip = zipfile.ZipFile(io.BufferedReader(reader, buffer_size=1 << 16))
        return self._zip


def _certificate_failure(error: BaseException | None) -> bool:
    """httpx wraps a bad certificate in a ConnectError: look down the chain for it."""
    while error is not None:
        if isinstance(error, ssl.SSLCertVerificationError):
            return True
        error = error.__cause__ or error.__context__
    return False


class _RetryingHttp:
    """``get`` and ``head`` of an httpx client, tried again when the server is busy (429, 5xx) or the connection drops
    or times out (KAN-679). Other answers (404, 403) are returned at once. The waits hold no lock of their own."""

    def __init__(self, http: httpx.Client) -> None:
        self.http = http
        self._failing_since: float | None = None  # one limit for an outage, not one per file

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self._send(self.http.get, url, kwargs)

    def head(self, url: str, **kwargs: Any) -> httpx.Response:
        return self._send(self.http.head, url, kwargs)

    def _send(self, send, url: str, kwargs: dict) -> httpx.Response:
        for wait in (*RETRY_WAITS, None):
            response = error = None
            try:
                response = send(url, **kwargs)
            except httpx.TransportError as exc:
                if _certificate_failure(exc):
                    raise
                error = exc
            if response is not None and response.status_code != 429 and response.status_code < 500:
                self._failing_since = None
                return response
            now = time.monotonic()
            since = self._failing_since = self._failing_since or now
            if wait is None or now + wait >= since + RETRY_LIMIT_S:
                break
            why = f"HTTP {response.status_code}" if response is not None else type(error).__name__
            print(f"{url} failed ({why}); retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
        if response is None:
            assert error is not None  # a try ends in a response or an error
            raise error
        return response


def _read_pinned(folder: Path, name: str, pin: str) -> bytes | None:
    """``folder/name``, read once, when its sha256 is ``pin``; else None."""
    try:
        data = (folder / name).read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest() != pin:
        print(f"saved copy of {name} does not match its pin; not used", file=sys.stderr)
        return None
    return data


def _write_whole(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class GroundingDataset(Dataset):
    """``Dataset`` plus OSWorld-G, retries and saved copies (KAN-679). Kept apart so a frozen season's hash of
    ``Dataset`` still holds.

    ``saved_dir`` holds saved copies, used only when they match their pin. ``store_dir`` (``--fetch-only``) receives
    every pinned file this dataset reads; the cache is then neither read nor written for those.
    """

    def __init__(self, cache_dir: Path = CACHE_DIR, http: httpx.Client | None = None,
                 saved_dir: Path | None = None, store_dir: Path | None = None) -> None:
        super().__init__(cache_dir, http)
        self.http = _RetryingHttp(self.http)  # only get and head are used
        self.saved_dir, self.store_dir = saved_dir, store_dir
        self.pins: dict[str, str] = json.loads(PINS_FILE.read_text(encoding="utf-8"))
        self._locks: dict[str, threading.Lock] = {}
        self._zip_lock = threading.Lock()

    def _cached(self, name: str, fetch) -> bytes:
        if name == PRO_INDEX:  # asked of an API, whose answer has no fixed bytes: the pins already name these files
            folder = name.removesuffix("annotations.index.json")
            paths = [n.removeprefix(folder) for n in self.pins if n.startswith(f"{folder}annotations/")]
            return json.dumps([{"type": "file", "path": path} for path in paths]).encode()
        # Samples share screenshots and workers fetch at once: two writers of one ``.part`` file would lose a sample.
        with self._locks.setdefault(name, threading.Lock()):
            pin = self.pins.get(name)
            if pin is None:
                return super()._cached(name, fetch)
            if self.store_dir is not None:
                return self._store(name, pin, fetch)
            return super()._cached(name, lambda: self._saved_or(name, pin, fetch))

    def _saved_or(self, name: str, pin: str, fetch) -> bytes:
        saved = _read_pinned(self.saved_dir, name, pin) if self.saved_dir else None
        return fetch() if saved is None else saved

    def _store(self, name: str, pin: str, fetch) -> bytes:
        data = _read_pinned(self.store_dir, name, pin)
        if data is None:
            data = self._saved_or(name, pin, fetch)
            if hashlib.sha256(data).hexdigest() != pin:
                raise ValueError(f"the download of {name} does not match its pin; not saved")
            _write_whole(self.store_dir / name, data)
        return data

    def _v2_zip(self) -> zipfile.ZipFile:
        with self._zip_lock:  # one HEAD, however many threads ask first; zipfile itself locks its reads
            return super()._v2_zip()

    def image_name(self, sample: Sample) -> str:
        """The cache name ``image`` reads."""
        if sample.set == OSWORLD_G:
            return f"OSWorld-G-{OSWORLD_G_REVISION[:12]}/benchmark/images/{sample.image}"
        if sample.set == "pro":
            return f"ScreenSpot-Pro-{PRO_REVISION[:12]}/{sample.image}"
        return f"ScreenSpot-v2-{V2_REVISION[:12]}/images/{sample.image}"

    def samples(self, set_name: str) -> list[Sample]:
        if set_name != OSWORLD_G:
            return super().samples(set_name)
        rows = json.loads(self._osworld_g("benchmark/OSWorld-G.json"))
        classified = json.loads(self._osworld_g("benchmark/classification_result.json"))["classified"]
        return osworld_g_samples(rows, classified)

    def image(self, sample: Sample) -> bytes:
        if sample.set != OSWORLD_G:
            return super().image(sample)
        return self._osworld_g(f"benchmark/images/{sample.image}")

    def _osworld_g(self, path: str) -> bytes:
        url = f"https://raw.githubusercontent.com/{OSWORLD_G_REPO}/{OSWORLD_G_REVISION}/{path}"
        return self._cached(f"OSWorld-G-{OSWORLD_G_REVISION[:12]}/{path}", lambda: self._get(url))


class RangeReader(io.RawIOBase):
    """A seekable read-only file over HTTP range requests, so ``zipfile`` can pick out one member."""

    def __init__(self, http: httpx.Client, url: str) -> None:
        head = http.head(url)
        head.raise_for_status()
        self.http, self.url = http, str(head.url)
        self.size = int(head.headers["content-length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(buffer)) - 1
        response = self.http.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        response.raise_for_status()
        data = response.content
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def select_samples(dataset: Dataset, sets: list[str], per_set: int) -> list[Sample]:
    picked: list[Sample] = []
    for set_name in sets:
        pool = dataset.samples(set_name)
        stratum = (lambda s: f"{s.group}/{s.data_type}") if set_name == "pro" else (lambda s: s.data_type)
        picked.extend(stratified(pool, per_set, stratum))
    return picked


def pick_samples(dataset: Dataset, sets: list[str], per_set: int) -> list[Sample]:
    """``select_samples`` for the ScreenSpot sets; OSWorld-G is one stable pick over the whole set."""
    picked: list[Sample] = []
    for set_name in sets:
        if set_name == OSWORLD_G:
            # One stratum: taking turns by type would make refusals half of a small sample; they are 54 of 564.
            picked.extend(stratified(dataset.samples(set_name), per_set, lambda s: ""))
        else:
            picked.extend(select_samples(dataset, [set_name], per_set))
    return picked


def fetch_only(dataset: GroundingDataset, sets: list[str], per_set: int, threads: int = 4) -> int:
    """Bring the pinned files of the picked samples into ``dataset.store_dir`` (KAN-679). No model call, no key.

    Returns 1 when any file could not be fetched or did not match its pin, after trying the rest.
    """
    failures: list[str] = []
    images: dict[str, Sample] = {}
    skipped: set[str] = set()
    for set_name in sets:
        try:  # reads, and so stores, the set's annotation files
            samples = pick_samples(dataset, [set_name], per_set)
        except Exception as exc:
            failures.append(f"{set_name} annotations: {error_text(exc)}")
            continue
        for sample in samples:
            name = dataset.image_name(sample)
            if name in dataset.pins:
                images[name] = sample
            else:
                skipped.add(name)

    def fetch(item: tuple[str, Sample]) -> str | None:
        try:
            dataset.image(item[1])
        except Exception as exc:
            return f"{item[0]}: {error_text(exc)}"
        return None

    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        failures.extend(failed for failed in pool.map(fetch, images.items()) if failed)
    for failed in failures:
        print(f"::error::could not get {failed}", file=sys.stderr)
    stored = sum((dataset.store_dir / name).is_file() for name in dataset.pins)
    print(f"{stored} pinned files in {dataset.store_dir}, {len(skipped)} skipped without a pin, {len(failures)} failed")
    return 1 if failures else 0


# ---------- scoring ----------


def first_point(action: AgentAction) -> tuple[int, int] | None:
    """Where the proposed action clicks first, if it clicks at all."""
    for candidate in [action, *(action.actions or [])]:
        if candidate.x is not None and candidate.y is not None and candidate.action_type.value != "batch":
            return candidate.x, candidate.y
    return None


def score(point: tuple[int, int] | None, bbox: tuple[float, float, float, float]) -> tuple[str, float | None]:
    if point is None:
        return "no_click", None
    x, y = point
    x1, y1, x2, y2 = bbox
    distance = ((x - (x1 + x2) / 2) ** 2 + (y - (y1 + y2) / 2) ** 2) ** 0.5
    return ("hit" if x1 <= x <= x2 and y1 <= y <= y2 else "miss"), round(distance, 1)


def _in_polygon(point: tuple[int, int], polygon: tuple[float, ...]) -> bool:
    """OSWorld-G's official ray casting (evaluation/eval.py)."""
    x, y = point
    n = len(polygon) // 2
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i * 2], polygon[i * 2 + 1]
        xj, yj = polygon[j * 2], polygon[j * 2 + 1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _declined(decision: PolicyDecision) -> bool:
    """Whether the model declined by a call: give up, wait, or, only with ``OPERON_ASK_USER`` on, ask.

    Operon runs only the give_up or ask_user call of a turn, so the turn's other calls do not count.

    The action type alone cannot say: a reply in words only, a cut-off one and a screenshot request all come out as a
    wait, and a click Gemini wants confirmed comes out as a wait for the user.
    """
    action = decision.action
    if action.action_type == ActionType.STOP:  # gave up
        return True
    if decision.cut_off:
        return False
    if action.action_type == ActionType.WAIT_FOR_USER:
        return action.tool == ASK_USER  # only the model's own question names it
    # Only wait calls: the calls have intents (even ""), and the step names each call.
    return (action.action_type in (ActionType.WAIT, ActionType.BATCH) and bool(decision.call_intents)
            and all(part.split(" ")[0] in _WAIT_CALLS for part in decision.active_subgoal.split("; ")))


def score_sample(sample: Sample, decision: PolicyDecision) -> tuple[str, float | None]:
    """``score`` of the first click, by the sample's shape."""
    point = first_point(decision.action)
    if sample.shape == "refusal":
        if point is not None:
            return "miss", None
        return ("hit" if _declined(decision) else "no_click"), None
    outcome, distance = score(point, sample.bbox)
    if sample.shape == "polygon" and point is not None:
        outcome = "hit" if _in_polygon(point, sample.polygon) else "miss"
    return outcome, distance


# ---------- running ----------


class Backend(Protocol):
    async def perceive(self, screenshot: CaptureFrame, state: AgentState) -> Any: ...
    async def choose_action(self, state: AgentState, perception: Any) -> Any: ...
    def latest_debug_artifacts(self) -> Any: ...


class BackendFactory:
    """One backend per sample (fresh conversation), sharing one HTTP client."""

    def __init__(self, model: str, effort: str | None) -> None:
        require_price(model)  # KAN-513
        self.model, self.effort = model, effort
        self._client: Any = None

    def __call__(self, sample: Sample) -> Backend:
        from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
        from operon.clients.gemini_computer_use import GeminiComputerUseHttpClient
        from operon.core.paths import prompts_dir

        if self._client is None:
            self._client = GeminiComputerUseHttpClient(
                model=self.model, thinking_level=self.effort,
                # Settings' default endpoint, never the shell's GEMINI_API_BASE_URL (KAN-401).
                api_base_url=GEMINI_API_BASE_URL)
        return BrowserComputerUseBackend(
            client=self._client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt"
        )


def _image_size(data: bytes) -> tuple[int, int]:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        return image.size


async def run_sample(sample: Sample, image: bytes, make_backend, work_dir: Path) -> SampleResult:
    started = time.monotonic()
    width, height = _image_size(image)
    sample_dir = work_dir / sample.id
    sample_dir.mkdir(parents=True, exist_ok=True)
    screen = sample_dir / "screen.png"
    screen.write_bytes(image)
    state = AgentState(
        run_id=f"grounding-{sample.id}",
        intent=INTENT.format(instruction=sample.instruction),
        status=RunStatus.RUNNING,
    )
    point, detail, usage, backend = None, "", None, None
    try:
        backend = make_backend(sample)
        frame = CaptureFrame(artifact_path=str(screen), width=width, height=height)
        perception = await backend.perceive(frame, state)
        decision = await backend.choose_action(state, perception)
        artifacts = backend.latest_debug_artifacts()
        usage = getattr(artifacts, "usage", None)
        point = first_point(decision.action)
        detail = f"{decision.action.action_type.value}: {(decision.rationale or '')[:160]}"
        outcome, distance = score_sample(sample, decision)
    except Exception as exc:  # one broken sample must not end the run
        outcome, distance, detail = "error", None, error_text(exc)
        if usage is None and backend is not None:  # a failed call may still have spent (KAN-543)
            failed = getattr(backend.latest_debug_artifacts(), "usage", None)
            usage = failed if getattr(failed, "lost_calls", None) is not None else None
    return SampleResult(
        id=sample.id,
        set=sample.set,
        data_type=sample.data_type,
        source=sample.source,
        instruction=sample.instruction,
        outcome=outcome,
        x=point[0] if point else None,
        y=point[1] if point else None,
        bbox=list(sample.bbox),
        distance_px=distance,
        image_width=width,
        image_height=height,
        seconds=round(time.monotonic() - started, 2),
        cost_usd=round(getattr(usage, "estimated_cost_usd", None) or 0.0, 6),
        input_tokens=getattr(usage, "input_tokens", None),
        output_tokens=_known_sum(getattr(usage, "output_tokens", None), getattr(usage, "thoughts_tokens", None)),
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", None),
        cache_write_tokens=getattr(usage, "cache_creation_input_tokens", None),
        thoughts_tokens=getattr(usage, "thoughts_tokens", None),
        usage=call_usage(usage),
        detail=detail,
        unpriced_model=_unpriced_model(usage),
        lost_call_max_usd=getattr(usage, "lost_call_max_usd", None) or 0.0,
        shape=sample.shape,
        polygon=list(sample.polygon),
        categories=list(sample.categories),
    )


def _known_sum(*values: int | None) -> int | None:
    """The sum of the values that are known; None when none is."""
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def _unpriced_model(usage) -> str | None:
    if usage is None or getattr(usage, "estimated_cost_usd", None) is not None:
        return None
    used = getattr(usage, "input_tokens", None) or getattr(usage, "output_tokens", None)
    return (getattr(usage, "model", None) or "unknown") if used else None


async def run_samples(
    samples: list[Sample],
    dataset: Dataset,
    make_backend,
    work_dir: Path,
    *,
    concurrency: int = 4,
    max_cost_usd: float = DEFAULT_MAX_COST_USD,
    on_result=None,
) -> tuple[list[SampleResult], dict | None]:
    """Run every sample, ``concurrency`` at a time, until done or the cost cap is reached."""
    results: list[SampleResult] = []
    queue = list(samples)
    stopped: dict | None = None

    def spent() -> float:
        return round(sum(r.cost_usd for r in results), 6)

    def counted() -> float:
        # KAN-543: the cap also counts the most the lost calls can have cost.
        return spent() + sum(r.lost_call_max_usd for r in results)

    def lost() -> dict:
        return lost_stop([{"lost_call_max_usd": r.lost_call_max_usd,
                           "lost_calls": (r.usage or {}).get("lost_calls")} for r in results])

    async def worker() -> None:
        nonlocal stopped
        while queue:
            if max_cost_usd > 0 and counted() >= max_cost_usd:
                stopped = stopped or {"limit_usd": max_cost_usd, "spent_usd": spent(), "tasks_planned": len(samples)}
                return
            sample = queue.pop(0)
            try:
                image = await asyncio.to_thread(dataset.image, sample)
            except Exception as exc:
                print(f"  {sample.id}: could not fetch the screenshot: {message_text(exc)}", file=sys.stderr)
                continue
            result = await run_sample(sample, image, make_backend, work_dir)
            results.append(result)
            if on_result:
                on_result(result, len(results), len(samples))

    await asyncio.gather(*(worker() for _ in range(max(1, concurrency))))
    if stopped:
        stopped.update(spent_usd=spent(), tasks_run=len(results), **lost())
    order = {s.id: i for i, s in enumerate(samples)}
    results.sort(key=lambda r: order[r.id])
    return results, stopped


def _rate(results: list[SampleResult]) -> dict:
    counts = {outcome: sum(r.outcome == outcome for r in results) for outcome in OUTCOMES}
    scored = len(results) - counts["error"]
    return {"samples": len(results), **counts, "accuracy": round(counts["hit"] / scored, 3) if scored else 0.0}


def summarize(results: list[SampleResult]) -> dict:
    """Accuracy over all samples, per set, per set and target type, and per category where there are any.

    Errors are left out of accuracy."""
    by_set: dict[str, dict] = {}
    for set_name in dict.fromkeys(r.set for r in results):
        in_set = [r for r in results if r.set == set_name]
        by_set[set_name] = {
            **_rate(in_set),
            "by_type": {t: _rate([r for r in in_set if r.data_type == t]) for t in sorted({r.data_type for r in in_set})},
        }
        if categories := sorted({c for r in in_set for c in r.categories}):
            by_set[set_name]["by_category"] = {c: _rate([r for r in in_set if c in r.categories]) for c in categories}
    cost = round(sum(r.cost_usd for r in results), 6)
    total = len(results)
    misses = [r.distance_px for r in results if r.outcome == "miss" and r.distance_px is not None]
    return {
        **_rate(results),
        "by_set": by_set,
        "median_miss_distance_px": sorted(misses)[len(misses) // 2] if misses else None,
        "mean_seconds": round(sum(r.seconds for r in results) / total, 2) if total else 0.0,
        "cost_usd": cost,
        "cost_per_sample_usd": round(cost / total, 6) if total else 0.0,
        **{key: _known_sum(*(getattr(r, key) for r in results)) for key in
           ("input_tokens", "output_tokens", "thoughts_tokens", "cache_read_tokens", "cache_write_tokens")},
        "usage": merge_usage([r.usage for r in results]),
        # Calls with tokens but no price: counted as $0, so the dashboard flags the run.
        "unpriced_calls": sum(1 for r in results if r.unpriced_model),
        "unpriced_models": sorted({r.unpriced_model for r in results if r.unpriced_model}),
    }


def format_report(summary: dict) -> str:
    width = max([6, *(len(name) for s in summary["by_set"].values() for name in [*s["by_type"], *s.get("by_category", {})])])
    lines = [f"{'set':12} {'type':{width}} {'n':>4} {'hit':>4} {'miss':>4} {'none':>4} {'err':>4} {'accuracy':>8}"]

    def row(name: str, kind: str, s: dict) -> str:
        return (f"{name:12} {kind:{width}} {s['samples']:>4} {s['hit']:>4} {s['miss']:>4} {s['no_click']:>4} "
                f"{s['error']:>4} {s['accuracy']:>8.1%}")

    for set_name, s in summary["by_set"].items():
        # The refusal category is the refusal type's row again.
        categories = [(c, t) for c, t in s.get("by_category", {}).items() if c != "refusal"]
        for kind, t in [*s["by_type"].items(), *categories]:
            lines.append(row(set_name, kind, t))
        lines.append(row(set_name, "all", s))
    lines.append(row("all", "", summary))
    lines.append("")
    unpriced = summary.get("unpriced_calls", 0)  # one call per sample, so these are samples
    lines.append(
        f"cost {known_cost_text(summary['cost_usd'], unpriced, noun='sample')} "
        f"(${summary['cost_per_sample_usd']:.4f}{' known' if unpriced else ''} per sample) · "
        f"{summary['mean_seconds']} s per sample · median miss {summary['median_miss_distance_px']} px from the target's centre"
    )
    return "\n".join(lines)


def _default_model() -> str:
    return os.getenv("OPERON_BROWSER_MODEL") or "gemini-3.5-flash-lite"


def _max_cost_default() -> float:
    raw = os.getenv("MAX_RUN_COST_USD", "").strip()
    try:
        return usd(raw) if raw else DEFAULT_MAX_COST_USD
    except argparse.ArgumentTypeError:
        sys.exit(f"MAX_RUN_COST_USD must be a number of US dollars, not {raw!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--set", action="append", choices=ALL_SETS,
        help="sets to run (default: the three ScreenSpot sets; osworld-g runs only when named)",
    )
    parser.add_argument("--per-set", type=int, default=DEFAULT_PER_SET, help="samples per set")
    parser.add_argument("--model", help="Gemini model (default: $OPERON_BROWSER_MODEL or gemini-3.5-flash-lite)")
    parser.add_argument("--effort", help='Gemini thinking level (default: low, never the shell\'s; "" is the model\'s own)')
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--max-cost-usd", type=usd, default=_max_cost_default(),
        help="stop once the run has spent this much (default $MAX_RUN_COST_USD or 5; 0: no cap)",
    )
    parser.add_argument("--cache-dir", default=str(CACHE_DIR))
    parser.add_argument(
        "--saved-dir", default="",
        help="folder of saved copies of the dataset files, each used only when it matches its pin "
             "(default $OPERON_GROUNDING_SAVED)",
    )
    parser.add_argument(
        "--fetch-only", action="store_true",
        help="only bring the picked samples' pinned files into --saved-dir (no model call, no key); "
             "$OPERON_GROUNDING_SAVED may name a second folder to copy from",
    )
    parser.add_argument("--out-dir", default=str(BENCH_DIR))
    parser.add_argument("--keep", action="store_true", help="keep each sample's prompt and model reply under .var/grounding/")
    parser.add_argument(
        "--season", type=int, default=None,
        help="use a frozen season's grounding sets and sample count (evals/seasons/season-<n>.json); refuses on a change",
    )
    parser.add_argument(
        "--zoom", choices=("off", "dense", "always"),
        help="refine each click on a zoomed crop (KAN-82; sets OPERON_ZOOM, default: dense, never the shell's)",
    )
    parser.add_argument("--list", action="store_true", help="list the selected samples and exit (no model calls)")
    parser.add_argument("--json", action="store_true")
    return parser


def season_for(args: argparse.Namespace):
    """The checked season run for ``--season``, or None; sets ``args.set`` and
    ``args.per_set`` from the season. Exits on a mismatch."""
    if getattr(args, "season", None) is None:
        return None
    from evals.leaderboard.season import SeasonError, check, load
    from evals.leaderboard.suite import SuiteMismatchError

    try:
        manifest = load(args.season)
        suite = next((name for name, e in manifest["suites"].items() if e["runner"] == "grounding"), None)
        if suite is None:
            sys.exit(f"season {args.season} has no grounding suite")
        run = check(manifest, suite)
    except (SeasonError, SuiteMismatchError) as exc:
        sys.exit(message_text(exc))
    config = manifest["suites"][suite]["config"]
    if args.set and sorted(args.set) != sorted(config["sets"]) or args.per_set not in (DEFAULT_PER_SET, config["per_set"]):
        sys.exit("--season fixes the sets and samples per set: drop --set / --per-set")
    args.set, args.per_set = list(config["sets"]), config["per_set"]
    return run


async def run(args: argparse.Namespace, make_backend=None, dataset: Dataset | None = None) -> int:
    season_run = season_for(args)
    sets = args.set or list(SETS)
    env_saved = os.getenv("OPERON_GROUNDING_SAVED", "")
    if args.fetch_only:
        if not args.saved_dir:
            sys.exit("--fetch-only needs --saved-dir")
        dataset = dataset or GroundingDataset(
            Path(args.cache_dir), saved_dir=Path(env_saved) if env_saved else None, store_dir=Path(args.saved_dir))
        return await asyncio.to_thread(fetch_only, dataset, sets, args.per_set, args.concurrency)
    saved = args.saved_dir or env_saved
    dataset = dataset or GroundingDataset(Path(args.cache_dir), saved_dir=Path(saved) if saved else None)
    samples = pick_samples(dataset, sets, args.per_set)
    if args.list:
        for s in samples:
            print(f"{s.id:24} {s.set:10} {s.data_type:5} {s.source:28} {s.instruction}")
        return 0
    model = current_gemini_model(args.model or _default_model())
    use_shared_settings()  # KAN-638: before effort and zoom are read
    effort = (SHARED_SETTINGS["OPERON_BROWSER_THINKING"] if args.effort is None else args.effort) or None
    if args.zoom:
        os.environ["OPERON_ZOOM"] = args.zoom
    zoom = zoom_settings()
    make_backend = make_backend or BackendFactory(model, effort)
    started_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir)
    work_dir = Path(".var/grounding") / started_at

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"grounding-{started_at}.json"
    # KAN-544: the model clients write model_calls.jsonl into the log scope's folder; without one they record nothing.
    # That folder is work_dir itself: a folder under it could be a sample's, whose id comes from the dataset.
    work_dir.mkdir(parents=True, exist_ok=True)
    wall = time.time()

    def save(results: list[SampleResult], stopped: dict | None, *, complete: bool, crashed: bool = False) -> dict:
        summary = summarize(results)
        timing = task_timing(work_dir.parent, [work_dir.name], started=wall, error_at=time.time() if crashed else None)
        if not (complete or crashed):
            timing["finished_at"] = None
        # "samples", not "results": the dashboard importer takes any JSON with both
        # "summary" and "results" for a live benchmark report.
        report = {
            "kind": "grounding",
            "suite": "grounding",
            "started_at": started_at,
            "version": checkout_version(),
            "backend": BACKEND,
            "model": model,
            "effort": effort,
            "zoom": {"mode": zoom.mode, "min_side": zoom.min_side, "factor": zoom.factor},
            "per_set": args.per_set,
            "datasets": {V2_REPO: V2_REVISION, PRO_REPO: PRO_REVISION,
                         **({OSWORLD_G_REPO: OSWORLD_G_REVISION} if OSWORLD_G in sets else {})},
            "budget_stop": stopped,
            # KAN-543: saved as it goes, so a killed run keeps what it spent. Only a complete report has a score.
            "complete": complete,
            "finished_at": timing["finished_at"],
            "timing": timing,
            "samples_planned": len(samples),
            "summary": summary,
            "prices": run_prices([{"usage": summary["usage"]}], started_at),
            "samples": [asdict(r) for r in results],
        }
        if season_run is not None:
            from evals.leaderboard.season import report_block

            report["season"] = report_block(season_run)
        try:
            write_atomically(path, json.dumps(report, indent=2))
        except OSError as exc:
            if complete or crashed:  # KAN-685: the run is over, so what it paid for is printed
                print(f"::error::the report could not be saved ({type(exc).__name__}: {exc.strerror}); "
                      "what it held follows", file=sys.stderr, flush=True)
                print(json.dumps(report, indent=2) if args.json else format_report(summary), flush=True)
            raise
        return report

    done_so_far: list[SampleResult] = []
    save(done_so_far, None, complete=False)

    def progress(result: SampleResult, done: int, total: int) -> None:
        done_so_far.append(result)
        if done % SAVE_EVERY == 0:
            save(done_so_far, None, complete=False)
        if not args.json:
            print(f"[{done}/{total}] {result.id}: {result.outcome}", flush=True)

    ensure_console_tag()  # the scope's operon handler would else silence warnings in this script
    try:
        with run_log_scope("grounding", work_dir):
            results, stopped = await run_samples(
                samples, dataset, make_backend, work_dir,
                concurrency=args.concurrency, max_cost_usd=args.max_cost_usd, on_result=progress,
            )
    except BaseException:  # a crash or a cancel: the report still says when the run ended
        save(done_so_far, None, complete=False, crashed=True)
        raise
    report = save(results, stopped, complete=True)
    summary = report["summary"]
    if not args.keep:
        shutil.rmtree(work_dir, ignore_errors=True)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print()
        print(format_report(summary))
        if stopped:
            print(f"Stopped at the ${args.max_cost_usd:.2f} cost cap after {stopped['tasks_run']} of {len(samples)} samples "
                  f"(spent {known_cost_text(stopped['spent_usd'], summary['unpriced_calls'], 2, 'sample')}{lost_words(stopped)}).")
        print(f"\nsaved {path}")
    if all(r.outcome == "error" for r in results):  # also when no sample ran
        print(f"::error::{no_score_line(results, 'sample')}", file=sys.stderr)  # stderr: stdout may be the JSON
        return 1
    return BUDGET_EXIT_CODE if stopped else 0


def main(argv: list[str]) -> int:
    return asyncio.run(run(build_parser().parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
