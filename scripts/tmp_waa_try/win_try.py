"""One-off free try on a Windows runner (KAN-184): real Chrome, default profile, the cookies task's own setup and check steps.

argv: path of WAA's task file. Runs each step as WAA's server does; the two Amazon pages are swapped for a local page that sets a cookie."""
import http.client
import http.server
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())
from evals import waa  # noqa: E402

COOKIES = Path(os.environ["LOCALAPPDATA"]) / "Google/Chrome/User Data/Default/Network/Cookies"
seen = []


class Page(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        seen.append(self.path)
        self.send_response(200)
        self.send_header("Set-Cookie", "session-id=1; Max-Age=9999999")
        self.end_headers()
        self.wfile.write(b"<title>shop</title>")

    def log_message(self, *args):
        pass


def port_answers():
    try:
        conn = http.client.HTTPConnection("127.0.0.1", 1337, timeout=5)
        conn.request("GET", "/json/version")
        return conn.getresponse().status
    except OSError as exc:
        return f"no answer ({type(exc).__name__})"


def step(s):  # as WAA's setup controller and server do
    p = s["parameters"]
    if s["type"] == "sleep":
        time.sleep(p["seconds"])
    elif s["type"] == "launch":
        cmd = ["chrome" if c == "google-chrome" else c for c in p["command"]]
        if cmd[0] != "socat":
            subprocess.Popen(cmd, shell=True)
    elif s["type"] == "execute":
        done = subprocess.run(p["command"], capture_output=True, text=True, timeout=120)
        print("  ", p["command"], "->", done.returncode)


def cookies():
    try:
        shutil.copyfile(COOKIES, "copy.db")
    except OSError as exc:
        return f"cannot read the file: {exc}"
    conn = sqlite3.connect("copy.db")
    rows = conn.execute("SELECT host_key, name FROM cookies").fetchall()
    conn.close()
    return rows


server = http.server.ThreadingHTTPServer(("127.0.0.1", 8123), Page)
threading.Thread(target=server.serve_forever, daemon=True).start()
task_file = Path(sys.argv[1])
original = json.loads(task_file.read_text(encoding="utf-8"))

print("1. the task's own launch step, as in the failed run")
step(original["config"][0])
time.sleep(20)
print("   debug port:", port_answers())
subprocess.run(["taskkill", "/IM", "chrome.exe", "/F"], capture_output=True)
time.sleep(3)

print("2. the adjusted setup")
repo = task_file.parents[6]
config = waa.task_config(repo, {"domain": "chrome", "id": task_file.stem})
text = json.dumps(config["config"]).replace("https://www.amazon.com", "http://127.0.0.1:8123")
config["config"] = json.loads(text)
for s in config["config"]:
    print("  ", json.dumps(s))
    step(s)
print("   pages opened:", [p for p in seen if "favicon" not in p])

print("3. cookie file while Chrome runs:", cookies())
print("4. the steps before the check")
for s in config["evaluator"]["postconfig"]:
    step(s)
found = cookies()
print("   cookie file after them:", found)
ok = len([p for p in seen if "favicon" not in p]) == 2 and ("127.0.0.1", "session-id") in found
print("RESULT:", "ok" if ok else "FAILED")
sys.exit(0 if ok else 1)
