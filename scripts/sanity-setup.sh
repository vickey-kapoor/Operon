#!/usr/bin/env bash
# Set up a free GitHub runner (ubuntu-latest) for the sanity test (KAN-526; evals/sanity.py), for both
# .github/workflows/sanity.yml and sanity-free.yml. The steps are those of osworld-free.yml's probe job.
# Everything is downloaded here, so nothing is installed or pulled in a step that holds a model key.
# It needs uv on PATH. Under $RUNNER_TEMP it leaves:
#   OSWorld/          OSWorld at the pinned commit
#   osw-venv/         Python 3.11 with OSWorld's requirements (CPU-only torch)
#   operon-venv/      Python 3.14 with Operon, the exact versions of uv.lock
#   docker_vm_data/   OSWorld's desktop image (run evals from $RUNNER_TEMP to use it)
set -euo pipefail

for key in GEMINI_API_KEY ANTHROPIC_API_KEY OPENAI_API_KEY; do
  if [ -n "${!key:-}" ]; then echo "::error::the setup must run with no model key, but $key is set."; exit 1; fi
done
: "${RUNNER_TEMP:?RUNNER_TEMP is not set: run this in a GitHub Actions job}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
# The same commit as osworld-free.yml. Bump it on purpose.
osworld_commit=824274da89357f35f0be3d2dcb5c1f568c0ebf80
osworld="$RUNNER_TEMP/OSWorld"

# KVM for every user.
echo 'KERNEL=="kvm", GROUP="kvm", MODE="0666", OPTIONS+="static_node=kvm"' | sudo tee /etc/udev/rules.d/99-kvm4all.rules
sudo udevadm control --reload-rules
sudo udevadm trigger --name-match=kvm
[ -e /dev/kvm ] || { echo "::error::/dev/kvm is missing: this runner has no nested virtualization"; exit 1; }

# The desktop container forwards the guest's ports with iptables NAT. GitHub's runner does not load those modules,
# so the container falls back to usermode networking and the screenshot port is never reachable.
sudo modprobe ip_tables
sudo modprobe iptable_nat
lsmod | grep -E '^(ip_tables|iptable_nat)' || { echo "::error::NAT modules did not load"; exit 1; }

sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc
df -h /

git init -q "$osworld"
git -C "$osworld" fetch -q --depth 1 https://github.com/xlang-ai/OSWorld "$osworld_commit"
git -C "$osworld" checkout -q FETCH_HEAD
echo "OSWorld commit: $(git -C "$osworld" rev-parse HEAD)"

uv venv --python 3.11 "$RUNNER_TEMP/osw-venv"
# Requirements from the CPU-only index too, so torch does not pull CUDA wheels (several GB).
uv pip install --python "$RUNNER_TEMP/osw-venv/bin/python" \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  -r "$osworld/requirements.txt"

(cd "$repo" && UV_PROJECT_ENVIRONMENT="$RUNNER_TEMP/operon-venv" uv sync --locked --python 3.14)
# Load what "operon run" imports only when it runs, before any step holds a key (bench_runner.OPERON_IMPORTS).
(cd "$RUNNER_TEMP" && "$RUNNER_TEMP/operon-venv/bin/python" -B \
  -c "import operon.cli, operon.api.frontdoor, operon.api.run_usage, operon.environments.osworld, operon.executor.tools") \
  || { echo "::error::Operon does not load on this runner (see the error above), so no task could start."; exit 1; }

# The desktop container: the digest evals/osworld_free.py pins, under the name OSWorld's provider asks for.
image="$(cd "$repo" && "$RUNNER_TEMP/osw-venv/bin/python" -c 'from evals import osworld_free; print(osworld_free.IMAGE)')"
docker pull -q "$image"
docker tag "$image" happysixd/osworld-docker:latest

# The desktop's disk image (about 11 GB), with OSWorld's own download helper.
(cd "$RUNNER_TEMP" && PYTHONPATH="$repo" "$RUNNER_TEMP/osw-venv/bin/python" -c \
  'import sys; from pathlib import Path; from evals import osworld_free; print(osworld_free.ensure_vm_image(Path(sys.argv[1])))' \
  "$osworld")
df -h /
echo "setup done"
