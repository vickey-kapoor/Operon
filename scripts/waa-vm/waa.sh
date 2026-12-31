#!/usr/bin/env bash
# Windows Agent Arena on the OSWorld VM, operon-osworld on Google Cloud (KAN-184). The "Run Windows Agent Arena test
# tasks (own VM)" workflow (waa-bench.yml, KAN-511) calls it on the VM's one-job runner, as the runner user, with
# task=build-image or run.
#
#   waa.sh build-image   one-time: download Microsoft's Windows 11 Enterprise evaluation ISO (pinned URL, size and
#                        sha256), then let WAA's own container install Windows and WAA's apps into a golden image
#                        (upstream says about 20 minutes; not measured on this VM)
#   waa.sh start         copy the golden image (tasks change the disk, and WAA's reset does not revert it), boot it
#                        in WAA's container and wait for WAA's server inside the Windows VM
#   waa.sh run ARGS...   install Operon in the container and run `python -m evals.waa ARGS...` there; ARGS are the
#                        workflow's checked inputs. The model keys pass by name (docker exec -e NAME), never by value.
#   waa.sh cleanup       stop the container, give the workspace back to the runner user, delete the run's disk copy
#
# Layout under $HOME:
#   WindowsAgentArena/   WAA checkout at WAA_COMMIT (task files, desktop_env, evaluators), mounted read-only at /waa
#   waa-data/golden/     the golden Windows image (/storage of WAA's container); .operon-golden marks a finished build
#   waa-data/run/        this run's copy of it, deleted by cleanup
#   waa-data/iso/        the ISO while the image is built, deleted after a good build
#   waa-operon/          uv, Python 3.14 and Operon's venv for the container, mounted at /opt/operon (kept between runs)
# The workspace (this Operon checkout) is mounted at /operon; reports go to its .var/bench.
#
# Everything WAA runs as root in its container, so files it writes are copied and deleted through that container.
# No port is published: WAA's server (20.20.20.21:5000) is reached from inside the container only.
set -euo pipefail

# WAA commit the 25-task subset (evals/waa_subset.json) was chosen from.
WAA_COMMIT=eb220c4dcf64babefc1bfc287edda91ab04132ed
# windowsarena/winarena 0.0.5 (= latest on 2026-12-21), built from WAA's last container change (2024-11-18).
WAA_IMAGE=windowsarena/winarena@sha256:869afffe384f0e0356dbfcdf78486611e31d62e692544cbfd9a6c08606f07440
# Windows 11 Enterprise evaluation, 26H2, en-US, x64: where Microsoft's Evaluation Center link (LinkId=2382600)
# pointed on 2026-12-21. Size and sha256 measured on that day by streaming the file once.
ISO_URL=https://software-static.download.prss.microsoft.com/dbazure/26300.9457.260913-1737.26h2_ge_release_svc_refresh_CLIENTENTERPRISEEVAL_OEMRET_x64FRE_en-us.iso
ISO_SIZE=8225329152
ISO_SHA256=bc3f24086ebadc94489066b5ad78089e2cf5c3491e90e790bb81a2b199c10e38
UV_VERSION=0.11.32
# WAA's setup downloads LibreOffice 24.8.2 from mirrors listed in its /oem/tools_config.json. Every one of them
# returned 404 on 2026-12-21 (the stable/24.8.2 links), and setup.ps1 skips a failed download, so LibreOffice would
# be missing. Same version, from The Document Foundation's archive (HTTP 200 on that day).
LIBREOFFICE_URL=https://downloadarchive.documentfoundation.org/libreoffice/old/24.8.2.1/win/x86_64/LibreOffice_24.8.2.1_Win_x86-64.msi
# WAA's setup.ps1 installs pywinauto unpinned, which pulls the newest pywin32. pywin32 312 (on PyPI 2026-06-04)
# no longer bundles mfc140u.dll (311 and earlier do, checked in the PyPI wheels on 2026-12-23), the bare Windows in
# the VM has no MFC runtime, so `import win32ui` failed and WAA's server crashed at start (server.log of run 51339960890). setup.ps1
# then installs WAA's server/requirements.txt, so our copy of that file with this pin puts 311 back.
PYWIN32_PIN=pywin32==311
# While the image builds, a screenshot of the Windows VM every SHOT_EVERY seconds (at most 30), so a build that
# hangs shows where. Tests set SHOT_EVERY small.
SHOT_EVERY="${SHOT_EVERY:-600}"
# A build still running after DIAG_AFTER seconds (60 minutes; in run 51085641610 WAA's setup had finished at about 43)
# and whose server does not answer once asks Windows itself for its logs (windows_diag). If the server is still silent
# GIVE_UP_AFTER_DIAG seconds after that time, the build is stopped: about 85 minutes (about $0.30 of VM time at about
# $0.20 an hour) instead of the 170-minute limit (about $0.60). Tests set these small.
# What this costs a good build: one whose server first answers later than about 85 minutes is now stopped (setup had
# finished at about 43, so the margin is about 2x). Keys are typed into Windows at 60 minutes, so a setup that is still
# installing could be disturbed. And a build where the diagnostics ran is never installed as the golden image.
DIAG_AFTER="${DIAG_AFTER:-3600}"
GIVE_UP_AFTER_DIAG="${GIVE_UP_AFTER_DIAG:-1500}"
REMOVE_RECHECK="${REMOVE_RECHECK:-10}"   # giving up: how long before asking again whether the container is gone
DIAG_PRINT_LINES="${DIAG_PRINT_LINES:-400}"   # a diagnosed build: how many lines of each diag file go into the job log
DIAG_SETTLE="${DIAG_SETTLE:-2}"          # wait after the receiver starts, before the first key
DIAG_REPLY_WAIT="${DIAG_REPLY_WAIT:-60}" # wait after each typed command for Windows to post its files
# Pause after each typed key, on top of a floor the snippet adds itself: QEMU holds every press and release for 30 ms
# and drops key events once 1024 are queued (qmp_send_key), so each send-key is followed by at least
# keys x 2 x 0.03 s + DIAG_KEY_DELAY.
DIAG_KEY_DELAY="${DIAG_KEY_DELAY:-0.05}"
DIAG_RUN_WAIT="${DIAG_RUN_WAIT:-8}"      # how long Win+R gets to open the Run box before the first character
# start(): how long WAA's server gets to answer, and how often it is asked (tests set both small).
START_WAIT="${START_WAIT:-1200}"
START_POLL="${START_POLL:-10}"
# The Windows VM inside WAA's container: 4 cores (operon-osworld is an n2-standard-4) and 8 GB of its 16 GB.
CPU_CORES=4
RAM_SIZE=8G
CONTAINER=operon-waa
BUILD_CONTAINER=operon-waa-build
SERVER=20.20.20.21:5000
# Free space (GB) each step needs. Pull and build are estimates: the image is 17 GB to download and larger unpacked,
# the ISO is 8 GB. The golden image is a 30 GB disk that really takes 17 GB (run 52899424021), and the run's copy is
# sparse, so a run needs those 17 GB plus about 8 GB for what the tasks write and Operon's install (an estimate).
NEED_GB_PULL=60
NEED_GB_BUILD=45
NEED_GB_RUN=25

WORKSPACE="${GITHUB_WORKSPACE:-$PWD}"
DATA="$HOME/waa-data"
REPO="$HOME/WindowsAgentArena"
TOOLS="$HOME/waa-operon"

die() { echo "::error::$*" >&2; exit 1; }

need_space() {  # need_space GB WHAT
  local free
  free="$(df --output=avail -B1G "$HOME" | tail -n 1 | tr -d ' ')"
  echo "free disk: ${free} GB (needs $1 GB for $2)"
  [ "$free" -ge "$1" ] || die "only ${free} GB free on the VM, $2 needs about $1 GB: nothing was started"
}

# Run a command as root inside WAA's image with these host folders mounted (used for root-owned files).
as_root() {  # as_root [-i] HOST:CONTAINER cmd args...
  local opts=(--rm)
  if [ "$1" = -i ]; then opts+=(-i); shift; fi
  opts+=(-v "$1"); shift
  docker run "${opts[@]}" --entrypoint "$1" "$WAA_IMAGE" "${@:2}"
}

prepare() {
  command -v docker >/dev/null || die "Docker is missing on the VM (infra/gcp/startup.sh installs it)"
  # WAA_KVM_DEVICE only changes which path is checked (the offline test has no KVM); docker always gets /dev/kvm.
  [ -e "${WAA_KVM_DEVICE:-/dev/kvm}" ] || die "/dev/kvm is missing: WAA's Windows VM needs nested virtualization"
  if [ ! -d "$REPO/.git" ]; then
    git clone --filter=blob:none --no-checkout https://github.com/microsoft/WindowsAgentArena "$REPO"
  fi
  if [ "$(git -C "$REPO" rev-parse HEAD 2>/dev/null || true)" != "$WAA_COMMIT" ]; then
    git -C "$REPO" fetch --quiet origin "$WAA_COMMIT"
  fi
  # Always, not only when HEAD differs: right after the clone above HEAD can already be the pinned commit (it was WAA's
  # main on 2026-12-31, by git ls-remote) with no file written yet. Run 53007019224 found no desktop_env, worked out
  # from its log to be this. --force also puts back a missing file.
  git -C "$REPO" checkout --quiet --force --detach "$WAA_COMMIT"
  echo "WAA commit: $(git -C "$REPO" rev-parse HEAD)"
  if ! docker image inspect "$WAA_IMAGE" >/dev/null 2>&1; then
    need_space "$NEED_GB_PULL" "pulling WAA's container image"
    docker pull --quiet "$WAA_IMAGE"
  fi
  mkdir -p "$DATA" "$TOOLS"
}

# The python run inside WAA's container to take one screenshot of the Windows VM through QEMU's QMP (tcp 7200).
# Every QMP line is appended to /shots/qmp.log, so a failed shot leaves a trace. If the png screendump errors, it
# tries once more with QEMU's default format (PPM, file name .ppm). Python 3.9 compatible (the image's python3).
read -r -d '' QMP_SHOT <<'PY' || true
import json, socket, sys
base = sys.argv[1]
log = open("/shots/qmp.log", "a", encoding="utf-8")
def note(line):
    log.write(line if line else "(no reply)\n")
    log.flush()
try:
    s = socket.create_connection(("127.0.0.1", 7200), 20)
    s.settimeout(20)
    f = s.makefile("rw")
    note(f.readline())
    def ask(cmd):
        f.write(json.dumps(cmd) + "\n")
        f.flush()
        while True:
            line = f.readline()
            note(line)
            if not line or '"return"' in line or '"error"' in line:
                return line
    ask({"execute": "qmp_capabilities"})
    reply = ask({"execute": "screendump", "arguments": {"filename": base + ".png", "format": "png"}})
    if '"error"' in reply:
        ask({"execute": "screendump", "arguments": {"filename": base + ".ppm"}})
except Exception as exc:
    note("error: " + repr(exc) + "\n")
PY

# The python run inside WAA's container to type one command into Windows' Run box (Esc, then Win+R) through QMP send-key, one
# key at a time on a US layout. argv: the command, then the pause between keys and the wait for the Run box (seconds).
# A character with no key in the table stops it before any key is sent. Every QMP reply goes to /shots/qmp.log.
# Python 3.9 compatible.
read -r -d '' QMP_TYPE <<'PY' || true
import json, socket, sys, time
command = sys.argv[1]
key_delay = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
run_wait = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
log = open("/shots/qmp.log", "a", encoding="utf-8")
def note(line):
    log.write(line if line else "(no reply)\n")
    log.flush()
PLAIN = {" ": "spc", "-": "minus", "=": "equal", ";": "semicolon", "'": "apostrophe", "\\": "backslash",
         "/": "slash", ".": "dot", ",": "comma", "[": "bracket_left", "]": "bracket_right"}
SHIFTED = {"_": "minus", "+": "equal", ":": "semicolon", '"': "apostrophe", "|": "backslash", "$": "4", "(": "9",
           ")": "0", "?": "slash", "{": "bracket_left", "}": "bracket_right", "*": "8"}
def keys_for(ch):
    if "a" <= ch <= "z" or "0" <= ch <= "9":
        return [ch]
    if "A" <= ch <= "Z":
        return ["shift", ch.lower()]
    if ch in PLAIN:
        return [PLAIN[ch]]
    if ch in SHIFTED:
        return ["shift", SHIFTED[ch]]
    return None
plan = [keys_for(ch) for ch in command]
for ch, keys in zip(command, plan):
    if keys is None:
        note("error: no key for " + repr(ch) + ": nothing was typed\n")
        sys.exit(0)
try:
    s = socket.create_connection(("127.0.0.1", 7200), 20)
    s.settimeout(20)
    f = s.makefile("rw")
    note(f.readline())
    def ask(cmd):
        f.write(json.dumps(cmd) + "\n")
        f.flush()
        while True:
            line = f.readline()
            note(line)
            if not line or '"return"' in line or '"error"' in line:
                return line
    def press(keys):
        ask({"execute": "send-key", "arguments": {"keys": [{"type": "qcode", "data": k} for k in keys], "hold-time": 30}})
    ask({"execute": "qmp_capabilities"})
    press(["esc"])  # closes a Run box or an error dialog an earlier try left open, which would swallow the text
    time.sleep(1.0)
    press(["meta_l", "r"])
    time.sleep(run_wait)
    for keys in plan:
        press(keys)
        time.sleep(len(keys) * 2 * 0.03 + key_delay)  # the queue holds each key 60 ms (press and release)
    press(["ret"])
except Exception as exc:
    note("error: " + repr(exc) + "\n")
PY

# The command typed into Windows' Run box (limit 259 characters; irm, not iwr, so it needs no -UseBasicParsing). The log is read with gc, not sent with -InFile:
# install.bat still has it open for writing while setup.ps1 hangs, and -InFile refuses a file that is open for writing. It posts WAA's own setup log, the open ports and
# the logon task that starts WAA's server to the receiver below, which the guest reaches at the container's address.
read -r -d '' DIAG_COMMAND <<'CMD' || true
powershell -c "$u='http://20.20.20.1:8099/';irm -Me Post -Body (gc C:\oem\ps_script_log.txt -Raw) ($u+'log');irm -Me Post -Body (netstat -ano|Out-String) ($u+'net');irm -Me Post -Body (Get-ScheduledTaskInfo WindowsArena_OnLogon|fl|Out-String) ($u+'task')"
CMD

# The second command: the server's own log (WAA's main.py writes server.log, uncaught errors too, in the task's working
# folder C:\oem) and the file the logon task's catch writes. The brackets keep the body non-empty when a file is
# missing, so the receiver (which needs a Content-Length) still writes a file that says so.
read -r -d '' DIAG_COMMAND2 <<'CMD' || true
powershell -c "$u='http://20.20.20.1:8099/';irm -Me Post -Body ('['+(gc C:\oem\server.log -Raw -ea 0)+']') ($u+'srv');irm -Me Post -Body ('['+(gc C:\oem\WindowsArena_OnLogon_Log.txt -Raw -ea 0)+']') ($u+'tasklog')"
CMD

# The third command: which python a PowerShell with the profile loaded runs, the python processes, and then one start of
# the logon task (a second one if the retry types the commands again). That restart is deliberate: if another start
# of the server answers, the cause is the first start's timing. The following screenshots and probes show which it is;
# the build may then finish, but its image is not installed (build_image). -ep Bypass, as WAA's logon task runs: a
# client's default execution policy refuses to load the profile, where WAA's `Set-Alias python` is.
read -r -d '' DIAG_COMMAND3 <<'CMD' || true
powershell -ep Bypass -c "$u='http://20.20.20.1:8099/';irm -Me Post -Body ('['+(Get-Command python -ea 0|fl|Out-String)+(Get-Process python -ea 0|fl Id,Path|Out-String)+']') ($u+'py');Start-ScheduledTask WindowsArena_OnLogon"
CMD

# The python run inside WAA's container (docker exec -d): a tiny HTTP receiver for what the commands above post.
# POST /log, /net, /task, /srv, /tasklog and /py only (anything else is 404), a body of at most 5 MB with a Content-Length (413 above
# that, 411 without), written to <folder>/diag-<name>.txt. A path posted again (the retry's commands) goes to
# diag-<name>-2.txt and keeps the first; a third time is refused (409). Stops by itself after 600 s: longer than typing the three
# commands takes (about 5 minutes) and gone before the retry's receiver starts (at least one SHOT_EVERY later).
# Optional argv: port, folder, seconds. Python 3.9 compatible, standard library only.
read -r -d '' DIAG_RECEIVER <<'PY' || true
import http.server, os, sys, threading
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8099
folder = sys.argv[2] if len(sys.argv) > 2 else "/shots"
lifetime = float(sys.argv[3]) if len(sys.argv) > 3 else 600.0
NAMES = {"/log": "diag-log.txt", "/net": "diag-net.txt", "/task": "diag-task.txt", "/srv": "diag-srv.txt",
         "/tasklog": "diag-tasklog.txt", "/py": "diag-py.txt"}
LIMIT = 5 * 1024 * 1024
class Handler(http.server.BaseHTTPRequestHandler):
    timeout = 30
    def reply(self, code):
        print("%s %s content-length=%s -> %d" % (self.command, repr(self.path[:200]), self.headers.get("Content-Length"), code),
              flush=True)
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()
    def do_POST(self):
        name = NAMES.get(self.path)
        if name is None:
            return self.reply(404)
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.reply(411)
        if size < 0:
            return self.reply(400)
        if size > LIMIT:
            return self.reply(413)
        body = self.rfile.read(size)
        for target in (name, name.replace(".txt", "-2.txt")):
            try:
                with open(os.path.join(folder, target), "xb") as out:
                    out.write(body)
            except FileExistsError:
                continue
            return self.reply(200)
        self.reply(409)
    def do_GET(self):
        self.reply(404)
    do_PUT = do_DELETE = do_HEAD = do_PATCH = do_GET
    def log_message(self, *args):
        pass
server = http.server.HTTPServer(("0.0.0.0", port), Handler)
print("diag receiver listening on 0.0.0.0:%d, writing to %s" % (port, folder), flush=True)
threading.Timer(lifetime, server.shutdown).start()
server.serve_forever()
PY

# qmp_shot CONTAINER LOGFILE: one screenshot (/shots/<UTC time>.png in the container). Never fails. The docker exec's own
# output and a dated line with its exit status are appended to LOGFILE (on the host), so a shot that never got as far
# as QMP (container gone, python3 missing) still leaves a trace.
qmp_shot() {
  local status=0
  docker exec "$1" python3 -c "$QMP_SHOT" "/shots/$(date -u +%H%M%S)" >>"$2" 2>&1 || status=$?
  echo "$(date -u +%FT%TZ) screenshot in $1: exit $status" >>"$2" 2>&1 || true
}

# probe_server CONTAINER LOGFILE: asks WAA's server on the Windows VM for /probe from inside CONTAINER and appends one
# line to LOGFILE: curl's exit status (7 refused, 28 timed out) and the http code. Sets PROBE_CODE to the code (empty
# when docker exec printed none). Never fails.
probe_server() {
  local status=0
  PROBE_CODE="$(docker exec "$1" curl -s -m 10 -o /dev/null -w '%{http_code}' "http://$SERVER/probe" 2>/dev/null)" || status=$?
  echo "$(date -u +%FT%TZ) probe $SERVER from $1: curl exit $status, http ${PROBE_CODE:-none}" >>"$2" 2>&1 || true
}

# windows_diag CONTAINER SHOTSDIR: a build that is far past its install time but whose server never answers: start the
# receiver in the container, type the three DIAG_COMMANDs into Windows' Run box through QMP, waiting after each, take a
# last screenshot and list which diag-*.txt files arrived (in SHOTSDIR, the host side of /shots). Never fails.
windows_diag() {
  local log="$2/shots.log" command
  echo "$(date -u +%FT%TZ) windows diagnostics: starting the receiver and typing the commands" >>"$log" 2>&1 || true
  # Its own output (the listening line, or why it could not start) goes to /shots/diag-receiver.log.
  docker exec -d "$1" sh -c 'exec python3 -c "$1" >>/shots/diag-receiver.log 2>&1' sh "$DIAG_RECEIVER" >>"$log" 2>&1 || true
  sleep "$DIAG_SETTLE" || true
  for command in "$DIAG_COMMAND" "$DIAG_COMMAND2" "$DIAG_COMMAND3"; do
    docker exec "$1" python3 -c "$QMP_TYPE" "$command" "$DIAG_KEY_DELAY" "$DIAG_RUN_WAIT" >>"$log" 2>&1 || true
    # Also keeps a PowerShell window that opens late from taking the focus off the next command's Run box.
    sleep "$DIAG_REPLY_WAIT" || true
  done
  qmp_shot "$1" "$log"
  { echo "$(date -u +%FT%TZ) diag files in $1:"; docker exec "$1" sh -c 'ls -la /shots/diag-* 2>&1'; } >>"$log" 2>&1 || true
}

# Empty one screenshot folder under $DATA (its files are root-owned), so an upload never holds an earlier run's shots.
# Without the image the root delete cannot run; then the runner user tries. That fails, silently, only when root
# created the folder itself (runs before the runner user made it), so old shots can then survive.
fresh_shots() {  # fresh_shots NAME
  local name="${1:?fresh_shots needs a folder name}"
  # Made first by the runner user: a missing $DATA would otherwise be created root-owned by docker's -v.
  mkdir -p "$DATA"
  if docker image inspect "$WAA_IMAGE" >/dev/null 2>&1; then
    as_root "$DATA:/data" rm -rf "/data/$name"
  else
    rm -rf "${DATA:?}/$name" 2>/dev/null || true
  fi
  mkdir -p "$DATA/$name"
}

# Background loop of build_image: a screenshot of the Windows VM every SHOT_EVERY seconds, at most 30. A failed shot
# never stops the build or the loop. Its own output is dropped (see the call), so a sleep left behind never holds the
# step's output open; qmp_shot writes to shots.log itself. A server still silent GIVE_UP_AFTER_DIAG after DIAG_AFTER
# ends the build: the marker build-shots/gave-up is written, then the container is removed, so `docker run` returns.
take_shots() {
  local n=0 begun=$SECONDS diagnosed=no answered=no stuck=no log="$DATA/build-shots/shots.log" reason
  while [ "$n" -lt 30 ]; do
    sleep "$SHOT_EVERY"
    qmp_shot "$BUILD_CONTAINER" "$log"
    probe_server "$BUILD_CONTAINER" "$log"
    if [ "$n" -eq 0 ]; then  # once: how the container is wired, to compare with where Windows is
      { docker exec "$BUILD_CONTAINER" ip -br addr; docker exec "$BUILD_CONTAINER" ip route; } >>"$log" 2>&1 || true
    fi
    # Once the server has answered, entry.sh shuts Windows down, so later probes fail on a good build too. A shot can
    # miss that short window: entry_setup.sh's own line in the container's log counts as an answer as well.
    if [ "$PROBE_CODE" = 200 ] || docker logs "$BUILD_CONTAINER" 2>/dev/null | grep 'Server is ready to use' >/dev/null; then
      answered=yes
    fi
    if [ "$answered" = no ] && [ "$diagnosed" = no ] && [ $((SECONDS - begun)) -ge "$DIAG_AFTER" ]; then
      diagnosed=yes
      windows_diag "$BUILD_CONTAINER" "$DATA/build-shots" || true
    elif [ "$answered" = no ] && [ "$stuck" = no ] && [ $((SECONDS - begun)) -ge $((DIAG_AFTER + GIVE_UP_AFTER_DIAG)) ]; then
      reason="gave up: WAA's server stayed silent for $((SECONDS - begun)) s of the build"
      echo "$reason" >"$DATA/build-shots/gave-up" || true
      echo "$(date -u +%FT%TZ) $reason: removing $BUILD_CONTAINER" >>"$log" 2>&1 || true
      # The marker goes first, so it is there when docker run returns. If the container cannot be removed, the build runs
      # on to its 170-minute limit, so the marker is taken back, that limit's own message stays true, and the loop goes on
      # taking screenshots until then. Whether it is still there decides, not rm's exit status: rm can fail ("removal
      # already in progress") while it is being killed.
      docker rm -f -v "$BUILD_CONTAINER" >>"$log" 2>&1 || true
      if docker container inspect "$BUILD_CONTAINER" >/dev/null 2>&1; then
        sleep "$REMOVE_RECHECK" || true
        if docker container inspect "$BUILD_CONTAINER" >/dev/null 2>&1; then
          rm -f "$DATA/build-shots/gave-up" || true
          echo "$(date -u +%FT%TZ) could not remove $BUILD_CONTAINER; the 170-minute limit will stop it" >>"$log" 2>&1 || true
          stuck=yes
        fi
      fi
      if [ "$stuck" = no ]; then
        return 0
      fi
    elif [ "$answered" = no ] && [ "$diagnosed" = yes ] && [ ! -e "$DATA/build-shots/diag-task.txt" ]; then
      # The command was typed but its last file never arrived (a slow Run box, a typo): one more try, once. The first
      # receiver may still be listening (then the new one fails to bind, and says so in diag-receiver.log).
      diagnosed=retried
      windows_diag "$BUILD_CONTAINER" "$DATA/build-shots" || true
    fi
    n=$((n + 1))
  done
}

# print_diag SHOTSDIR: shots.log and every diag-*.txt, into the job log. A carriage return becomes a space (the runner
# also ends a line at a lone \r, which would start a new line without the prefix), each line gets a prefix and "##["
# is broken up, so text from inside Windows is never read as a GitHub workflow command. Only the last DIAG_PRINT_LINES
# lines of each file are printed (the receiver takes up to 5 MB a file); the whole files are in the uploaded artifact.
# Never fails.
print_diag() {
  local file lines
  for file in "$1/shots.log" "$1"/diag-*.txt; do
    [ -f "$file" ] || continue
    lines=$(wc -l <"$file" 2>/dev/null || echo 0)
    if [ "$lines" -gt "$DIAG_PRINT_LINES" ]; then
      echo "----- ${file##*/} (last $DIAG_PRINT_LINES of $lines lines; the whole file is in the artifact)"
    else
      echo "----- ${file##*/}"
    fi
    tail -n "$DIAG_PRINT_LINES" "$file" | awk '{ gsub(/\r/, " "); gsub(/##\[/, "## ["); print "| " $0 }' || true
  done
}

# start(): one last screenshot before giving up, only if the container is still up, readable for the upload step.
keep_start_shot() {
  if docker ps -q --filter "name=^$CONTAINER\$" | grep -q .; then
    qmp_shot "$CONTAINER" "$DATA/run-shots/shots.log"
    probe_server "$CONTAINER" "$DATA/run-shots/shots.log"
  fi
  as_root "$DATA:/data" chmod -R a+rX /data/run-shots || true
}

# WAA's setup.ps1 skips a download that fails and carries on, so a dead link would only show as a missing app after
# hours of build. Every mirror of every tool in the patched list is checked from here, before the ISO is fetched;
# a tool with no working mirror stops the build.
check_mirrors() {
  local list name url tool dead=""
  declare -A seen=() alive=()
  list="$(as_root -i "$DATA:/data" python3 - /data/oem-tools_config.json <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    cfg = json.load(f)
for name, tool in cfg.items():
    if isinstance(tool, dict) and "mirrors" in tool:
        urls = [u for u in tool["mirrors"] if isinstance(u, str)]
        for url in urls or [""]:
            print(name + "\t" + url)
PY
)" || die "could not list the download links of WAA's tools: nothing was built"
  while IFS=$'\t' read -r name url; do
    [ -n "$name" ] || continue
    seen[$name]=1
    if [ -n "$url" ] && { curl --proto '=https' -fsSL -r 0-0 -o /dev/null --max-time 60 "$url" \
        || curl --proto '=https' -fsSLI -o /dev/null --max-time 20 "$url"; } 2>/dev/null; then
      echo "download link ok: $name: $url"
      alive[$name]=1
    else
      echo "download link dead: $name: ${url:-(none listed)}"
    fi
  done <<< "$list"
  for tool in "${!seen[@]}"; do
    [ -n "${alive[$tool]:-}" ] || dead="$dead [$tool]"
  done
  [ -n "$dead" ] || return 0
  die "no working download link for:$dead (WAA's setup would skip them): the ISO was not downloaded and nothing was built"
}

build_image() {
  fresh_shots build-shots   # first: whatever fails below, an upload never holds an earlier run's shots
  prepare
  fresh_shots build-shots   # again: the image may only have been pulled just now
  need_space "$NEED_GB_BUILD" "the ISO and the golden image"
  # WAA's pinned setup list with LibreOffice pointed at the working link. Built from the image's own file, so every
  # other tool in it stays as upstream has it.
  as_root "$DATA:/data" rm -f /data/oem-tools_config.json
  as_root -i "$DATA:/data" python3 - /oem/tools_config.json /data/oem-tools_config.json "$LIBREOFFICE_URL" <<'PY' \
    || die "could not make the tools_config.json with the LibreOffice link: nothing was built"
import json, sys
src, dst, url = sys.argv[1:4]
with open(src, encoding="utf-8") as f:
    cfg = json.load(f)
office = cfg.get("LibreOffice") if isinstance(cfg, dict) else None
if not isinstance(office, dict) or not isinstance(office.get("mirrors"), list):
    raise SystemExit("WAA's tools_config.json has no LibreOffice entry with a mirrors list")
office["mirrors"] = [url]
with open(dst, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
PY
  # WAA's server/requirements.txt with pywin32 pinned (PYWIN32_PIN). Built from the image's own file; any pywin32 line
  # in it is replaced, every other line stays as upstream has it.
  as_root "$DATA:/data" rm -f /data/oem-requirements.txt
  as_root -i "$DATA:/data" python3 - /oem/server/requirements.txt /data/oem-requirements.txt "$PYWIN32_PIN" <<'PY' \
    || die "could not make the requirements.txt with the pywin32 pin: nothing was built"
import re, sys
src, dst, pin = sys.argv[1:4]
with open(src, encoding="utf-8") as f:
    lines = f.read().splitlines()
# pip joins a line ending in a backslash with the next one, so a pywin32 entry is dropped with its continued lines,
# and a line that continues another entry is never read as the start of a pywin32 entry.
keep, drop, cont = [], False, False
for line in lines:
    starts = not cont and re.match(r"\s*pywin32\s*($|[=<>!~;\[#@\\])", line, re.IGNORECASE)
    if starts:
        drop = True
    if not drop:
        keep.append(line)
    cont = line.endswith("\\")
    if not cont:
        drop = False
# A backslash on the last kept line would join that entry with the pin.
if keep and keep[-1].endswith("\\"):
    keep[-1] = keep[-1][:-1]
with open(dst, "w", encoding="utf-8") as f:
    f.write("\n".join(keep + [pin]) + "\n")
PY
  check_mirrors
  local iso="$DATA/iso/setup.iso"
  mkdir -p "$DATA/iso"
  if [ ! -f "$iso" ]; then
    echo "Downloading the Windows 11 evaluation ISO (about 8 GB)"
    curl --proto '=https' --tlsv1.2 -fsSL --retry 3 -o "$iso.part" "$ISO_URL"
    mv -f "$iso.part" "$iso"
  fi
  local size sum
  size="$(stat -c %s "$iso")"
  sum="$(sha256sum "$iso" | cut -d' ' -f1)"
  if [ "$size" != "$ISO_SIZE" ] || [ "$sum" != "$ISO_SHA256" ]; then
    rm -f "$iso"
    die "the ISO is not the pinned one (size $size, sha256 $sum): deleted, nothing was built"
  fi
  echo "ISO checked: $ISO_SIZE bytes, sha256 $ISO_SHA256"
  # Build into golden.new and swap it in only once it is done, so a failed build never touches a good image.
  as_root "$DATA:/data" rm -rf /data/golden.new
  mkdir -p "$DATA/golden.new"
  docker rm -f -v "$BUILD_CONTAINER" >/dev/null 2>&1 || true
  # WAA's scripts/run.sh --prepare-image true, with six differences: no published ports, no /shared or /client
  # mounts from the repo (those are run.sh's dev-mode mounts; this pinned image is an azure-mode build that carries
  # WAA's setup in /oem and the client in /client, Dockerfile-WinArena at the pinned commit), /shots for screenshots
  # of the Windows VM, our tools_config.json over /oem/tools_config.json (working LibreOffice link) and our
  # requirements.txt over /oem/server/requirements.txt (pywin32 pinned). The ISO is mounted
  # read-write as upstream does; it was checked above and is deleted after the build. entry.sh installs Windows from
  # the ISO, waits for WAA's server, shuts Windows down and waits 180 s for it to save.
  # --sig-proxy=false: the time limit stops the docker client (a signal sent on to the container's bash, its PID 1,
  # would be ignored), and the container is then removed below.
  local status=0 shots_pid
  take_shots >/dev/null 2>&1 </dev/null &
  shots_pid=$!
  timeout -k 2m 170m docker run --rm --sig-proxy=false --name "$BUILD_CONTAINER" --platform linux/amd64 --device=/dev/kvm \
    -e RAM_SIZE="$RAM_SIZE" -e CPU_CORES="$CPU_CORES" \
    --mount "type=bind,source=$iso,target=/custom.iso" -v "$DATA/golden.new:/storage" \
    -v "$DATA/build-shots:/shots" \
    --mount "type=bind,source=$DATA/oem-tools_config.json,target=/oem/tools_config.json,readonly" \
    --mount "type=bind,source=$DATA/oem-requirements.txt,target=/oem/server/requirements.txt,readonly" \
    --cap-add NET_ADMIN --stop-timeout 120 --entrypoint /bin/bash "$WAA_IMAGE" \
    -c './entry.sh --prepare-image true --start-client false' || status=$?
  kill "$shots_pid" 2>/dev/null || true
  wait "$shots_pid" 2>/dev/null || true
  docker rm -f -v "$BUILD_CONTAINER" >/dev/null 2>&1 || true
  # QEMU wrote the screenshots as root; make them readable for the workflow's upload step.
  as_root "$DATA:/data" chmod -R a+rX /data/build-shots || true
  echo "image build container ended with status $status; golden.new holds:"
  ls -la "$DATA/golden.new"
  echo "build screenshots:"
  ls -la "$DATA/build-shots"
  # Upstream entry.sh ends with `wait -n` while it has no child of its own (the VM is a child of entry_setup.sh), so
  # even a good build exits 127, and it also carries on when the shutdown request fails. So 0 and 127 are allowed,
  # a time-limit stop (124 or 137) and every other status fail, and what the build leaves decides: windows.boot,
  # which upstream names as the sign that the install was saved.
  # Where the diagnostics ran, their evidence goes to the job log before anything can stop this: the screenshots
  # artifact is uploaded only when the job fails.
  local diagnosed=no
  if grep -q 'windows diagnostics' "$DATA/build-shots/shots.log" 2>/dev/null \
      || compgen -G "$DATA/build-shots/diag-*.txt" >/dev/null; then
    diagnosed=yes
    print_diag "$DATA/build-shots"
  fi
  # First: a build take_shots gave up on also ends with 137 (its container was removed). A build that finished anyway
  # (0 or 127) while the give-up was racing it was not given up on.
  if [ -e "$DATA/build-shots/gave-up" ] && [ "$status" -ne 0 ] && [ "$status" -ne 127 ]; then
    die "gave up: WAA's server stayed silent $(( (GIVE_UP_AFTER_DIAG + 59) / 60 )) minutes after the diagnostics; see the diag files; the old golden image, if any, is untouched"
  fi
  if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
    die "the image build hit its 170-minute limit; the old golden image, if any, is untouched"
  fi
  if [ "$status" -ne 0 ] && [ "$status" -ne 127 ]; then
    die "the image build did not finish (status $status); the old golden image, if any, is untouched"
  fi
  # Keys were typed into Windows and its server's logon task may have been started again: never install that silently.
  if [ "$diagnosed" = yes ]; then
    die "the build ended (status $status) only after the diagnostics were run in Windows (they type into it and restart its logon task); this image is not installed, see the diag files above; the old golden image, if any, is untouched"
  fi
  [ -f "$DATA/golden.new/windows.boot" ] || die "the build (status $status) left no windows.boot: not a finished WAA image; the old golden image, if any, is untouched"
  as_root "$DATA:/data" bash -c 'rm -rf /data/golden.old; if [ -d /data/golden ]; then mv /data/golden /data/golden.old; fi; mv /data/golden.new /data/golden; rm -rf /data/golden.old'
  printf 'waa_commit=%s\niso_sha256=%s\nbuilt=%s\n' "$WAA_COMMIT" "$ISO_SHA256" "$(date -u +%FT%TZ)" \
    | as_root -i "$DATA:/data" tee /data/golden/.operon-golden >/dev/null
  rm -f "$iso"
  echo "Golden image ready in $DATA/golden"
}

HOW_TO_BUILD="waa-bench.yml task=build-image"

start() {
  fresh_shots run-shots
  prepare
  fresh_shots run-shots
  [ -f "$DATA/golden/.operon-golden" ] || die "no golden WAA image on the VM: build the WAA image once first ($HOW_TO_BUILD)"
  cat "$DATA/golden/.operon-golden"
  # The image is Windows' 90-day evaluation: past that, Windows shuts itself down every hour and every task would fail
  # after the model calls were paid for. Refuse it a few days early, before anything else starts.
  local built built_s age_days
  built="$(sed -n 's/^built=//p' "$DATA/golden/.operon-golden")"
  [ -n "$built" ] || die "the golden image has no readable build date: build the WAA image again ($HOW_TO_BUILD)"
  built_s="$(date -u -d "$built" +%s 2>/dev/null)" || die "the golden image has no readable build date: build the WAA image again ($HOW_TO_BUILD)"
  age_days=$(( ($(date -u +%s) - built_s) / 86400 ))
  [ "$age_days" -le 85 ] || die "the golden image is $age_days days old and Windows' 90-day evaluation ends soon: build the WAA image again ($HOW_TO_BUILD)"
  need_space "$NEED_GB_RUN" "this run's copy of the golden image"
  as_root "$DATA:/data" bash -c 'rm -rf /data/run && cp -a --sparse=always /data/golden /data/run'
  docker rm -f -v "$CONTAINER" >/dev/null 2>&1 || true
  # As WAA's scripts/run.sh --start-client false: boot Windows, wait for the server, then keep the container up.
  docker run -d --name "$CONTAINER" --platform linux/amd64 --device=/dev/kvm \
    -e RAM_SIZE="$RAM_SIZE" -e CPU_CORES="$CPU_CORES" -v "$DATA/run:/storage" -v "$DATA/run-shots:/shots" \
    -v "$REPO:/waa:ro" -v "$WORKSPACE:/operon" -v "$TOOLS:/opt/operon" \
    --cap-add NET_ADMIN --stop-timeout 120 --entrypoint /bin/bash "$WAA_IMAGE" \
    -c './entry.sh --prepare-image false --start-client false' >/dev/null
  local deadline=$((SECONDS + START_WAIT)) code
  while :; do
    code="$(docker exec "$CONTAINER" curl -s -o /dev/null -m 10 -w '%{http_code}' "$SERVER/probe" || true)"
    [ "$code" = 200 ] && break
    if ! docker ps -q --filter "name=^$CONTAINER\$" | grep -q .; then
      docker logs --tail 80 "$CONTAINER" || true
      keep_start_shot
      die "WAA's container stopped before its server answered"
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      docker logs --tail 80 "$CONTAINER" || true
      # Past the wait with the container still up: the guest's own setup log, before the last screenshot (never fails).
      if docker ps -q --filter "name=^$CONTAINER\$" | grep -q .; then windows_diag "$CONTAINER" "$DATA/run-shots" || true; fi
      keep_start_shot
      die "WAA's server did not answer within $(( (START_WAIT + 59) / 60 )) minutes"
    fi
    sleep "$START_POLL"
  done
  echo "WAA's Windows VM is up and its server answers"
}

run() {
  docker ps -q --filter "name=^$CONTAINER\$" | grep -q . || die "WAA's container is not running (start failed?)"
  # Operon needs Python 3.14; WAA's client is Python 3.9. uv installs both Python and Operon into /opt/operon,
  # which the VM keeps between runs.
  docker exec -e UV_VERSION="$UV_VERSION" "$CONTAINER" bash -euc '
    if [ ! -x /opt/operon/uv/bin/uv ] || [ "$(/opt/operon/uv/bin/uv --version | cut -d" " -f2)" != "$UV_VERSION" ]; then
      rm -rf /opt/operon/uv && python -m pip install -q --target /opt/operon/uv "uv==$UV_VERSION"
    fi
    export UV_PYTHON_INSTALL_DIR=/opt/operon/python UV_CACHE_DIR=/opt/operon/cache
    PYTHONPATH=/opt/operon/uv /opt/operon/uv/bin/uv venv -q --allow-existing --python 3.14 /opt/operon/venv
    PYTHONPATH=/opt/operon/uv /opt/operon/uv/bin/uv pip install -q --python /opt/operon/venv/bin/python -e /operon
    /opt/operon/venv/bin/python -c "import operon.cli, operon.api.frontdoor, operon.api.run_usage, operon.environments.osworld, operon.executor.tools"'
  # The checkout belongs to the runner user and the container runs as root, so git needs safe.directory to tell
  # evals.waa the commit (the report's git_sha).
  docker exec -w /operon -e GEMINI_API_KEY -e ANTHROPIC_API_KEY -e OPENAI_API_KEY -e OPERON_TEST_SAFE_MODE=false \
    -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/operon \
    "$CONTAINER" python -m evals.waa --waa-repo /waa --operon-python /opt/operon/venv/bin/python \
    --out /operon/.var/bench "$@"
}

cleanup() {
  docker rm -f -v "$CONTAINER" "$BUILD_CONTAINER" >/dev/null 2>&1 || true
  if docker image inspect "$WAA_IMAGE" >/dev/null 2>&1; then
    as_root "$WORKSPACE:/operon" chown -R "$(id -u):$(id -g)" /operon || true
    # This run's disk copy, and what a failed or stopped image build leaves (about 38 GB together).
    if [ -d "$DATA" ]; then as_root "$DATA:/data" rm -rf /data/run /data/golden.new /data/iso /data/oem-tools_config.json /data/oem-requirements.txt || true; fi
  fi
}

case "${1:-}" in
  build-image) build_image ;;
  start) start ;;
  run) shift; run "$@" ;;
  cleanup) cleanup ;;
  *) die "usage: waa.sh build-image|start|run ARGS...|cleanup" ;;
esac
