#!/usr/bin/env bash
# Install what an OSWorld 2.0 run (KAN-497) needs: on the OSWorld VM (operon-osworld, run by the
# "Run OSWorld 2.0 test tasks (own VM)" workflow, osworld-v2-bench.yml) and on the free job's runner. Safe to repeat.
#
# Usage: setup-v2.sh REPO_DIR        (the Operon checkout to install)
#   OSW2_PYTHON_ONLY=1   only install OSWorld 2.0's Python code and Operon and check that both load: needs no Docker
#                        or /dev/kvm, and downloads no image (the free Debian job)
#   OSW2_FFMPEG_BACKUP=1 take ffmpeg from the backup address from the first try, so a run proves that it works (the free
#                        Debian job); without it the backup is added only after a failed try
#
# Layout under $HOME:
#   OSWorld-V2/        OSWorld-V2 at the one commit evals/osworld_v2.py names
#   osw2-venv/         Python 3.12 with that checkout's locked dependencies (no extras)
#   operon-venv/       Python 3.14 with Operon
#   osworld-v2-data/   the public VM image, unpacked (OSW2_DATA_DIR moves it)
# It reads no key and no token.
set -euo pipefail

REPO_DIR=$(cd "${1:?usage: setup-v2.sh REPO_DIR}" && pwd)
DATA_DIR="${OSW2_DATA_DIR:-$HOME/osworld-v2-data}"
CHECKOUT="$HOME/OSWorld-V2"
VENV="$HOME/osw2-venv"
UV_VERSION=0.11.32
# The headless OpenCV installed below: the version of "opencv-python" in the checkout's uv.lock, and its wheel's hash.
OPENCV_VERSION=4.8.1.78
OPENCV_SHA256=58e70d2f0915fe23e02c6e405588276c9397844a47d38b9c87fac5f7f9ba2dcc

fail() {
  echo "::error::$1" >&2
  exit 1
}

if [ "${OSW2_PYTHON_ONLY:-}" != 1 ]; then
  command -v docker >/dev/null || fail "Docker is missing on this machine."
  [ -e "${OSW2_KVM:-/dev/kvm}" ] || fail "/dev/kvm is missing: this machine has no nested virtualization."
fi

# The pins live in evals/osworld_v2.py only. They are read as plain KEY=VALUE lines, never evaluated.
CODE_COMMIT="" IMAGE_URL="" IMAGE_BYTES="" IMAGE_SHA256="" IMAGE_FILE="" MIN_FREE_GB="" MIN_RUN_FREE_GB=""
pins=$(cd "$REPO_DIR" && python3 -m evals.osworld_v2 --pins) || fail "the pins could not be read."
while IFS='=' read -r key value; do
  case "$key" in
    CODE_COMMIT) CODE_COMMIT=$value ;;
    IMAGE_URL) IMAGE_URL=$value ;;
    IMAGE_BYTES) IMAGE_BYTES=$value ;;
    IMAGE_SHA256) IMAGE_SHA256=$value ;;
    IMAGE_FILE) IMAGE_FILE=$value ;;
    MIN_FREE_GB) MIN_FREE_GB=$value ;;
    MIN_RUN_FREE_GB) MIN_RUN_FREE_GB=$value ;;
    *) fail "an unknown pin was printed." ;;
  esac
done <<<"$pins"
[[ $CODE_COMMIT =~ ^[0-9a-f]{40}$ ]] || fail "the code commit pin is not a full commit."
[[ $IMAGE_SHA256 =~ ^[0-9a-f]{64}$ ]] || fail "the image checksum pin is not a sha256."
# The free job's demo downloads no assets, so it asks for less.
MIN_RUN_FREE_GB="${OSW2_MIN_RUN_FREE_GB:-$MIN_RUN_FREE_GB}"
[[ $IMAGE_BYTES =~ ^[0-9]+$ && $MIN_FREE_GB =~ ^[0-9]+$ && $MIN_RUN_FREE_GB =~ ^[0-9]+$ ]] || fail "a size pin is not a number."
[[ $IMAGE_FILE =~ ^[A-Za-z0-9._-]+\.qcow2$ ]] || fail "the image file pin is not a plain file name."
[[ $IMAGE_URL == https://huggingface.co/datasets/xlangai/* ]] || fail "the image URL pin is not the OSWorld dataset."

# uv: the one on PATH, the one setup.sh installed for OSWorld, or one of our own.
UV=$(command -v uv || true)
if [ -z "$UV" ] && [ -x "$HOME/osw-venv/bin/uv" ]; then UV="$HOME/osw-venv/bin/uv"; fi
if [ -z "$UV" ]; then
  [ -x "$HOME/uv-venv/bin/uv" ] || { python3 -m venv "$HOME/uv-venv" && "$HOME/uv-venv/bin/pip" install -q "uv==$UV_VERSION"; }
  UV="$HOME/uv-venv/bin/uv"
fi

if [ ! -d "$CHECKOUT/.git" ]; then
  git init -q "$CHECKOUT"
fi
if [ "$(git -C "$CHECKOUT" rev-parse --verify -q HEAD || true)" != "$CODE_COMMIT" ]; then
  git -C "$CHECKOUT" fetch -q --depth 1 https://github.com/xlang-ai/OSWorld-V2 "$CODE_COMMIT"
  git -C "$CHECKOUT" checkout -q --force --detach "$CODE_COMMIT"
fi
# An earlier run's task code ran as this user: put the checkout back to the commit.
git -C "$CHECKOUT" reset -q --hard "$CODE_COMMIT"
git -C "$CHECKOUT" clean -q -ffdx
[ "$(git -C "$CHECKOUT" rev-parse HEAD)" = "$CODE_COMMIT" ] || fail "the OSWorld-V2 checkout is not at the pinned commit."
locked=$(awk 'prev == "name = \"opencv-python\"" { print } { prev = $0 }' "$CHECKOUT/uv.lock" |
  sed -n 's/^version = "\(.*\)"$/\1/p') || locked=""
[ "$locked" = "$OPENCV_VERSION" ] ||
  fail "uv.lock: opencv-python ${locked:-(none)}, not $OPENCV_VERSION. In $0 update OPENCV_VERSION and OPENCV_SHA256."

# The same ffmpeg archive as OSWorld-V2's own, on Hugging Face at one commit (KAN-525). The sha256 is the one
# OSWorld-V2's builds.json names, and its setup.py checks it whichever address answered.
FFMPEG_BACKUP_URL=https://huggingface.co/espnet/ci_tools/resolve/28caafa16f031ab94bcef5fa2f842cf04d888891/ffmpeg-release-amd64-static.tar.xz
FFMPEG_SHA256=abda8d77ce8309141f83ab8edf0596834087c52467f6badf376a6a2a4c87cf67
FFMPEG_BUILDS=packages/osworld-ffmpeg/builds.json

# Makes the backup the main address in the checkout's builds.json: "keep" leaves the original behind it as the one
# fallback, "only" drops it. First, because setup.py asks a fallback only after an error, not after a web page answered
# 200. uv rebuilds the package when that file's time changes, so this runs only when the backup is needed. The run after
# a rescued one downloads ffmpeg once more, because uv sees a changed file time.
# If the backup itself answers 200 with other bytes, the sha256 check stops that try and the original is not asked.
# Returns 1, and changes nothing, if builds.json cannot be read or no longer names the one archive the backup holds.
use_ffmpeg_backup() {
  python3 -I - "$CHECKOUT/$FFMPEG_BUILDS" "$FFMPEG_BACKUP_URL" "$FFMPEG_SHA256" "$1" <<'PY' ||
import json, os, sys
path, url, sha256, mode = sys.argv[1:]
with open(path, encoding="utf-8") as source:
    builds = json.load(source)
artifacts = builds["linux-x86_64"]["artifacts"]
if len(artifacts) != 1 or artifacts[0]["sha256"] != sha256:
    sys.exit(1)
if mode == "keep":
    artifacts[0]["fallback_urls"] = [artifacts[0]["url"]]
artifacts[0]["url"] = url
with open(path + ".new", "w", encoding="utf-8") as out:
    json.dump(builds, out, indent=2)
    out.write("\n")
os.replace(path + ".new", path)
PY
    return 1
  builds_changed=1
}

# The checkout's own lock file, without extras; --locked stops if it no longer matches pyproject.toml.
# The sync is tried again because building OSWorld-V2's osworld-ffmpeg package downloads ffmpeg from johnvansickle.com,
# which now and then answers HTTP 415 (for example Actions run 51716030185). After a failed try the backup address goes
# first, and the file is put back once the sync works.
NO_BACKUP="the ffmpeg backup address cannot be used: OSWorld-V2's builds.json could not be changed, or no longer names the one archive it holds."
builds_changed=""
[ "${OSW2_FFMPEG_BACKUP:-}" != 1 ] || use_ffmpeg_backup only || fail "$NO_BACKUP"
backup_tried=$builds_changed
SYNC_TRIES=4
for ((try = 1; ; try++)); do
  if UV_PROJECT_ENVIRONMENT="$VENV" "$UV" sync -q --locked --no-dev --no-install-project --python 3.12 --project "$CHECKOUT" \
    --no-install-package opencv-python --no-install-package opencv-python-headless; then
    break
  fi
  [ "$try" -lt "$SYNC_TRIES" ] || fail "OSWorld 2.0's Python packages did not install in $SYNC_TRIES tries (see the errors above)."
  if [ -z "$backup_tried" ]; then
    backup_tried=1
    use_ffmpeg_backup keep || echo "::warning::$NO_BACKUP Trying again without it."
  fi
  echo "Installing OSWorld 2.0's Python packages failed (try $try of $SYNC_TRIES); trying again in $((try * 20)) s."
  sleep $((try * 20))
done
[ -z "$builds_changed" ] || git -C "$CHECKOUT" checkout -q -- "$FFMPEG_BUILDS"
# Without extras the lock brings opencv-python, which needs libGL, and nothing in the VM's package list brings it.
# So we install the same version of the headless build instead. The headless package is in the lock's "full" extra
# only, which we never install, so naming both here is harmless. The uninstall also repairs a venv that has both.
"$UV" pip uninstall -q --python "$VENV/bin/python" opencv-python opencv-python-headless
"$UV" pip install -q --python "$VENV/bin/python" --no-deps --require-hashes -r - \
  <<<"opencv-python-headless==$OPENCV_VERSION --hash=sha256:$OPENCV_SHA256"
# Load the desktop code once now, so a machine that cannot run it stops here and not in a paid task.
(cd "$CHECKOUT" && "$VENV/bin/python" -B -c "import desktop_env.desktop_env, desktop_env.providers.docker.manager, desktop_env.providers.docker.provider, task_loader") ||
  fail "OSWorld 2.0's desktop code does not load on this machine (see the error above), so no task could start."
git -C "$CHECKOUT" clean -q -ffdx

[ -x "$HOME/operon-venv/bin/python" ] || "$UV" venv -q --python 3.14 "$HOME/operon-venv"
"$UV" pip install -q --python "$HOME/operon-venv/bin/python" -e "$REPO_DIR"
# Each task runs "operon run --desktop --env osworld" from this venv, so load once what that command imports only when
# it runs: the front door (with the loop, the backends and the model clients), the OSWorld executor and the run's cost
# summary. Nothing is started and no key is needed.
"$HOME/operon-venv/bin/python" -c "import operon.cli, operon.api.frontdoor, operon.api.run_usage, operon.environments.osworld, operon.executor.tools" ||
  fail "Operon does not load on this machine (see the error above), so no task could start."
if [ "${OSW2_PYTHON_ONLY:-}" = 1 ]; then
  echo "OSWorld 2.0's Python code and Operon are installed and load: code $CODE_COMMIT (no image: OSW2_PYTHON_ONLY=1)"
  exit 0
fi

# The image is mounted read-only by OSWorld's provider, so one download serves every run.
mkdir -p "$DATA_DIR"
image="$DATA_DIR/$IMAGE_FILE"
marker="$image.ok"
if [ -f "$image" ] && [ -f "$marker" ] && [ "$(cat "$marker")" = "$IMAGE_SHA256 $(stat -c %s "$image")" ]; then
  echo "The OSWorld 2.0 image is already here."
else
  rm -f "$marker" "$image" "$image.part"
  zip="$DATA_DIR/$IMAGE_FILE.zip"
  free=$(df --output=avail -B1 "$DATA_DIR" | tail -n 1 | tr -d ' ')
  have=0
  [ ! -f "$zip" ] || have=$(stat -c %s "$zip")
  [ $((free + have)) -ge $((MIN_FREE_GB * 1000000000)) ] || fail "less than $MIN_FREE_GB GB is free for the OSWorld 2.0 image; free some disk space."
  # curl continues where a dropped download stopped; a resume against a finished file fails, which
  # the size and checksum checks below then settle.
  for _ in 1 2 3 4 5; do
    curl -fL --retry 5 --retry-all-errors --connect-timeout 30 -C - -sS -o "$zip" "$IMAGE_URL" || true
    [ -f "$zip" ] && [ "$(stat -c %s "$zip")" = "$IMAGE_BYTES" ] && break
    sleep 10
  done
  [ -f "$zip" ] && [ "$(stat -c %s "$zip")" = "$IMAGE_BYTES" ] || fail "the image download did not reach $IMAGE_BYTES bytes."
  if ! echo "$IMAGE_SHA256  $zip" | sha256sum --check --quiet; then
    rm -f "$zip"
    fail "the downloaded image does not match its checksum."
  fi
  # Only the one named file leaves the archive (python: the VM may have no unzip).
  python3 -I - "$zip" "$IMAGE_FILE" "$image.part" <<'PY'
import shutil, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as archive, archive.open(sys.argv[2]) as source, open(sys.argv[3], "wb") as out:
    shutil.copyfileobj(source, out, 1 << 20)
PY
  mv "$image.part" "$image"
  rm -f "$zip"
  echo "$IMAGE_SHA256 $(stat -c %s "$image")" > "$marker"
fi
ls -l "$image"
# Checked with the image already there too: the task files and the task machine still need room.
free=$(df --output=avail -B1 "$HOME" | tail -n 1 | tr -d ' ')
[ "$free" -ge $((MIN_RUN_FREE_GB * 1000000000)) ] || fail "less than $MIN_RUN_FREE_GB GB is free for the task files and machines; free some disk space."
echo "OSWorld 2.0 is ready: code $CODE_COMMIT"
