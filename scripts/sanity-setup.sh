#!/usr/bin/env bash
# Set up a free GitHub runner (ubuntu-latest) for the free check of the sanity tasks (KAN-526;
# .github/workflows/sanity-free.yml). The paid test (sanity.yml) runs on the Google Cloud VM and uses
# scripts/osworld-vm/setup.sh (KAN-605). The steps are those of osworld-free.yml's probe job.
# Everything is downloaded here, so nothing is installed or pulled in a step that holds a key.
# It needs uv on PATH. Under $RUNNER_TEMP it leaves:
#   OSWorld/          OSWorld at the pinned commit
#   osw-venv/         Python 3.11 with OSWorld's requirements (CPU-only torch), pinned by sanity-osworld.lock
#                     and sanity-build.lock
#   operon-venv/      Python 3.14 with Operon, the exact versions of uv.lock
#   docker_vm_data/   OSWorld's desktop image (run evals from $RUNNER_TEMP to use it)
# OSWORLD_SAVED: a saved copy of OSWorld's code, used before the download (scripts/fetch-commit.sh, KAN-679).
# SANITY_APP_ONLY=1 stops after operon-venv and its Chromium: the browser tasks run through the app and need no
# OSWorld, Docker or KVM.
set -euo pipefail

for key in GEMINI_API_KEY ANTHROPIC_API_KEY OPENAI_API_KEY; do
  if [ -n "${!key:-}" ]; then echo "::error::the setup must run with no model key, but $key is set."; exit 1; fi
done
: "${RUNNER_TEMP:?RUNNER_TEMP is not set: run this in a GitHub Actions job}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
# The same commit as osworld-free.yml. Bump it on purpose, and remake sanity-osworld.lock with it (its header says how).
osworld_commit=824274da89357f35f0be3d2dcb5c1f568c0ebf80
osworld="$RUNNER_TEMP/OSWorld"

# Operon's venv, and the Chromium of its locked Playwright (the browser tasks drive the app with it).
operon_venv() {
  (cd "$repo" && UV_PROJECT_ENVIRONMENT="$RUNNER_TEMP/operon-venv" uv sync --locked --python 3.14)
  "$RUNNER_TEMP/operon-venv/bin/python" -m playwright install --with-deps chromium
}
if [ "${SANITY_APP_ONLY:-}" = 1 ]; then
  operon_venv
  echo "setup done (the app tasks only)"
  exit 0
fi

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

"$repo/scripts/fetch-commit.sh" https://github.com/xlang-ai/OSWorld "$osworld_commit" "$osworld" ${OSWORLD_SAVED:+"$OSWORLD_SAVED"}
echo "OSWorld commit: $(git -C "$osworld" rev-parse HEAD)"

uv venv --python 3.11 "$RUNNER_TEMP/osw-venv"
osw_python="$RUNNER_TEMP/osw-venv/bin/python"
# The venv is later run with keys in the environment (fake ones here), so nothing goes in by name alone, and each install asks one index only.
# torch and torchvision: the CPU-only builds, so torch does not pull CUDA wheels (several GB). Exact versions, with
# no hash, because this index cannot be read where the lock is made.
uv pip install --no-config --python "$osw_python" --no-deps --only-binary :all: \
  --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu torchvision==0.20.1+cpu
# Everything else: the exact files in the lock, from PyPI, checked by hash. Wheels only, but for the packages below,
# which ship source only; uv builds those with the build tools sanity-build.lock pins (its header says more).
source_only=(alibabacloud-endpoint-util alibabacloud-tea alibabacloud-tea-openapi alibabacloud-tea-xml evdev fastdtw
  func-timeout mouseinfo odfpy pyautogui pydrive pygetwindow pyrect pyscreeze python3-xlib pytweening)
uv pip install --no-config --python "$osw_python" --require-hashes --no-deps \
  --only-binary :all: "${source_only[@]/#/--no-binary=}" --build-constraints "$repo/scripts/sanity-build.lock" \
  --index-url https://pypi.org/simple -r "$repo/scripts/sanity-osworld.lock"
# Nothing OSWorld's requirements.txt asks for may be missing or at another version. --offline asks no index. uv can
# exit 0 when its cache could fill a gap, so what it says counts too.
if ! check="$(uv pip install --no-config --python "$osw_python" --offline --dry-run -r "$osworld/requirements.txt" 2>&1)" \
  || ! grep -q "Would make no changes" <<<"$check"; then
  printf '%s\n' "$check" | tail -n 40
  echo "::error::scripts/sanity-osworld.lock does not give OSWorld's requirements.txt what it asks for: remake the lock."
  exit 1
fi

operon_venv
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
