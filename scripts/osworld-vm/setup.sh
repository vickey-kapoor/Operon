#!/usr/bin/env bash
# One-time (and safe to repeat) setup of the OSWorld benchmark VM, operon-osworld on Google Cloud (KAN-169, KAN-224).
# Run it on the VM as the runner user (infra/gcp/startup.sh installs Docker, Python and git and makes that user). The "Run OSWorld test tasks (own VM)" workflow calls it before each run
# (and setup-full.sh calls it too) so a fresh VM or a changed requirements file is handled; a second run finds
# everything in place.
#
#   OSW_PYTHON_ONLY=1   only install OSWorld's Python code and Operon and check that both load: needs no Docker or
#                       /dev/kvm and makes no data folder (the free Debian job)
#
# Layout under $HOME:
#   OSWorld/        OSWorld checkout (task files, desktop_env, evaluators)
#   osw-venv/       Python 3.11 with OSWorld's requirements (torch is pinned < 3.14)
#   operon-venv/    Python 3.14 with Operon (uv installs the interpreter); the Claude and GPT model adapters (KAN-168) need only httpx, already an Operon dependency
#   osworld-data/   OSWorld's task image (about 11 GB, downloaded once)
set -euo pipefail

REPO_DIR="${1:-$PWD}"   # the Operon checkout to install

fail() {
  echo "::error::$1" >&2
  exit 1
}

if [ "${OSW_PYTHON_ONLY:-}" != 1 ]; then
  command -v docker >/dev/null ||
    fail "Docker is missing: sudo apt-get install -y docker.io && sudo usermod -aG docker,kvm \$USER"
  [ -e /dev/kvm ] || fail "/dev/kvm is missing: this VM size has no nested virtualization"
fi

[ -d "$HOME/OSWorld/.git" ] || git clone --depth 1 https://github.com/xlang-ai/OSWorld "$HOME/OSWorld"

if [ ! -x "$HOME/osw-venv/bin/python" ]; then
  python3 -m venv "$HOME/osw-venv"
  "$HOME/osw-venv/bin/pip" install -q --upgrade pip uv
fi
"$HOME/osw-venv/bin/uv" pip install -q --python "$HOME/osw-venv/bin/python" -r "$HOME/OSWorld/requirements.txt"

if [ ! -x "$HOME/operon-venv/bin/python" ]; then
  "$HOME/osw-venv/bin/uv" venv --python 3.14 "$HOME/operon-venv"
fi
"$HOME/osw-venv/bin/uv" pip install -q --python "$HOME/operon-venv/bin/python" -e "$REPO_DIR"

# Load once what a run imports, so a machine that cannot run it stops here and not in a paid task. The code is read
# from the OSWorld checkout, which is kept between runs, so the load runs in an empty folder and writes no bytecode.
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
(cd "$scratch" && PYTHONPATH="$HOME/OSWorld" "$HOME/osw-venv/bin/python" -B \
  -c "import desktop_env.desktop_env, desktop_env.providers.docker.manager, desktop_env.providers.docker.provider") ||
  fail "OSWorld's desktop code does not load on this machine (see the error above), so no task could start."
# Each task runs "operon run --desktop --env osworld" from operon-venv, so load what that command imports only when
# it runs (the same modules as setup-v2.sh). Nothing is started and no key is needed.
(cd "$scratch" && "$HOME/operon-venv/bin/python" -B \
  -c "import operon.cli, operon.api.frontdoor, operon.api.run_usage, operon.environments.osworld, operon.executor.tools") \
  || fail "Operon does not load on this machine (see the error above), so no task could start."
if [ "${OSW_PYTHON_ONLY:-}" = 1 ]; then
  echo "OSWorld's Python code and Operon are installed and load (OSW_PYTHON_ONLY=1)"
  exit 0
fi

mkdir -p "$HOME/osworld-data"
echo "OSWorld commit: $(git -C "$HOME/OSWorld" rev-parse --short HEAD)"
