"""The $0 stand-in for the three models of the live Run room tasks (``evals.run_room_live dry-run``, KAN-603).

One local server answers as the Gemini ``generateContent``, Anthropic Messages and OpenAI Responses APIs, from one
script of moves per task. A move is what a model does in a turn, written once; each API's reply is made from it. It is
also the free check that all three model profiles start and act on the Run room's browser tasks.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from evals import bench_runner
from evals.bench_runner import error_text
from tests.browser_e2e.task_pages import BOX, HOURS, MUGS, point

# A move: (kind, arguments, words said with it). A script entry may be a function of the request's text that
# returns one, for what is only known at run time (a file's path, a changed plan, a note).
Move = tuple[str, dict[str, Any], str]
Entry = Move | Callable[[str], Move]

PLAN_CHANGE = f"Add the {MUGS['sky'][0]} to the cart instead, it is a gift"
NOTE = "Please give the price in euros"
KEEP = "Keep the old booking, do not delete it"
PROPOSE_AGAIN = "propose the next action again"  # Operon's words for an action the person has just OK'd
FORM = ("Robin Example", "Is the shop open on Sunday?")
QUESTION = "Please sign in for me: press Take over, type your password, then hand back."


def move(kind: str, words: str = "", **args: Any) -> Move:
    return kind, args, words


def say(text: str) -> Move:
    return move("say", text)


def _texts(request: str) -> str:
    """Every text of a Gemini request."""
    body = json.loads(request)
    return "".join(part.get("text", "") for content in body.get("contents", []) for part in content.get("parts", []))


def _read_the_file(request: str) -> Move:
    paths = [json.loads(line) for line in re.findall(r'^"[^\n]*"$', _texts(request), re.MULTILINE)]
    return move("read_file", path=paths[0] if paths else "price-list.csv")


def _dearest(request: str) -> Move:
    """The answer comes from the file as the model was given it, and from the message."""
    text = re.sub(r"\\+n", "\n", re.sub(r"\\+r", "", request))
    rows = re.findall(r"([A-Z][A-Za-z ]+),(\d+)(?=\n|\"|')", text)
    name, price = max(rows, key=lambda row: int(row[1]), default=("nothing", "0"))
    money = f"{price} euros" if NOTE in request else f"${price}"
    return say(f"The dearest item is the {name} at {money}.")


def script(task: str, model: str, urls: dict[str, str]) -> list[Entry]:
    """A right way through ``task``. ``urls`` are the pages of the task's own text ("start", and "closed" for the
    shop that is down)."""
    go = move("navigate", url=urls.get("start", ""))
    if task == "easy-1":
        return [go, move("click", at="plan_visit"), say(f"The museum is open {HOURS}.")]
    if task == "easy-2":
        return [go, move("type", at="search", text="Eiffel Tower", enter=True), move("click", at="article_link"),
                say("The Eiffel Tower is 330 metres tall.")]
    if task == "easy-3":
        return [go, move("click", at="releases"), say("The latest release is Atlas 3.2.")]
    if task == "medium-1":
        return [go, move("type", at="name", text=FORM[0], enter=False),
                move("type", at="message", text=FORM[1], enter=False),
                move("click", "I'll click 'Send' to send the form.", at="send"), say("I sent the contact form.")]
    if task == "medium-2":
        plan = f"PLAN:\n[>] Open the mug shop\n[ ] Add the {MUGS['harbor'][0]} to the cart"

        def follow_the_plan(request: str) -> Move:
            return move("click", at="mug_sky" if PLAN_CHANGE in request else "mug_harbor")

        # A changed plan drops the step held at the plan check, so the model is asked for it again.
        return [move("navigate", plan, url=urls["start"]), go, follow_the_plan, say("I added a blue mug to the cart.")]
    if task == "medium-3":
        return [_read_the_file, move("wait"), _dearest]
    if task == "hard-1":
        return [go, move("ask", question=QUESTION), move("click", at="invoice"), say("I downloaded the invoice.")]
    if task == "hard-2":
        delete = move("click", "I'll click 'Delete' to remove the old booking.", at="delete_booking")

        def after_the_answer(request: str) -> Move:
            return go if KEEP in request else delete

        return [go, move("click", at="new_booking"), move("type", at="people", text="4", enter=False),
                move("type", at="day", text="Friday", enter=False), move("click", at="book"), go, delete,
                after_the_answer, say("I booked the table and kept the old booking.")]
    why = "The second shop did not answer, so I could not compare the prices."
    last = move("give_up", reason=why) if model == "gemini" else say(why)  # only Gemini declares give_up
    return [go, move("navigate", url=urls["closed"]), last]


def _centre(name: str) -> list[int]:
    x, y, w, h = BOX[name]
    return [x + w // 2, y + h // 2]


def gemini_reply(found: Move, number: int) -> dict[str, Any]:
    kind, args, words = found
    if kind == "say":
        parts: list[dict[str, Any]] = [{"text": words}]
    else:
        if kind == "click":
            name, given = "click_at", point(args["at"])
        elif kind == "type":
            name, given = "type_text_at", {**point(args["at"]), "text": args["text"], "press_enter": args["enter"]}
        else:
            names = {"wait": "wait_5_seconds", "ask": "ask_user"}
            name, given = names.get(kind, kind), args
        parts = [*([{"text": words}] if words else []), {"functionCall": {"name": name, "args": given}}]
    return {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10, "totalTokenCount": 110}}


def claude_reply(found: Move, number: int) -> dict[str, Any]:
    kind, args, words = found

    def use(name: str, given: dict[str, Any], *, computer: bool = True) -> dict[str, Any]:
        block = {"type": "tool_use", "id": f"toolu_{number}_{len(content)}", "name": name, "input": given}
        return {**block, "toolset_name": "computer"} if computer else block

    content: list[dict[str, Any]] = [{"type": "text", "text": words}] if words else []
    if kind == "click":
        content.append(use("left_click", {"coordinate": _centre(args["at"])}))
    elif kind == "type":
        content.append(use("left_click", {"coordinate": _centre(args["at"])}))
        content.append(use("type", {"text": args["text"]}))
        if args["enter"]:
            content.append(use("key", {"text": "Return"}))
    elif kind == "wait":
        content.append(use("wait", {"duration": 5}))
    elif kind != "say":
        content.append(use("ask_user" if kind == "ask" else kind, args, computer=False))
    return {"id": f"msg_{number}", "type": "message", "role": "assistant", "content": content,
            "stop_reason": "end_turn" if kind == "say" else "tool_use",
            "usage": {"input_tokens": 100, "output_tokens": 10}}


def openai_reply(found: Move, number: int) -> dict[str, Any]:
    kind, args, words = found
    output: list[dict[str, Any]] = []
    if words:
        output.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": words}]})
    call_id = f"call_{number}"
    if kind in ("click", "type", "wait"):
        actions: list[dict[str, Any]] = [{"type": "wait"}]
        if kind != "wait":
            x, y = _centre(args["at"])
            actions = [{"type": "click", "button": "left", "x": x, "y": y}]
        if kind == "type":
            actions.append({"type": "type", "text": args["text"]})
            if args["enter"]:
                actions.append({"type": "keypress", "keys": ["ENTER"]})
        output.append({"type": "computer_call", "call_id": call_id, "actions": actions, "pending_safety_checks": []})
    elif kind != "say":
        output.append({"type": "function_call", "call_id": call_id, "name": "ask_user" if kind == "ask" else kind,
                       "arguments": json.dumps(args)})
    return {"id": f"resp_{number}", "status": "completed", "output": output,
            "usage": {"input_tokens": 100, "output_tokens": 10}}


class Stub:
    """Each request gets the script's next move, and the last one again after that. A request that says the last
    action did not run (it waited for the person's OK) gets that move again, as a model asked so would do."""

    def __init__(self, moves: list[Entry]) -> None:
        self.moves, self.requests = moves, 0
        self.paths: list[str] = []
        self.failed = ""
        self._next, self._last = 0, move("wait")
        self._earlier = ""  # the Responses API holds the history itself, so a request there has only what is new
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                request = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8", "replace")
                outer.paths.append(self.path)
                number = outer.requests
                outer.requests += 1
                try:
                    found = outer.next_move(request)
                    make = (gemini_reply if ":generateContent" in self.path
                            else claude_reply if self.path.endswith("/messages") else openai_reply)
                    status, data = 200, json.dumps(make(found, number)).encode()
                except Exception as exc:  # a broken script shows as the model's error, never as a hang
                    outer.failed = error_text(exc, sys.maxsize)
                    status, data = 400, json.dumps({"error": {"message": "the stand-in failed"}}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def next_move(self, request: str) -> Move:
        body = json.loads(request)
        if "input" in body:
            self._earlier += request
        latest = json.dumps((body.get("messages") or body.get("contents") or [None])[-1] or body.get("input"))
        if PROPOSE_AGAIN in latest and KEEP not in latest:
            return self._last
        entry = self.moves[min(self._next, len(self.moves) - 1)]
        self._next += 1
        self._last = entry(self._earlier or request) if callable(entry) else entry
        return self._last

    def settings(self) -> dict[str, str]:
        """The three base URL settings that point Operon here."""
        return bench_runner.stand_in_urls(f"http://127.0.0.1:{self.server.server_address[1]}")

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
