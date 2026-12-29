#!/usr/bin/env bash
# Make a free GitHub ubuntu-latest runner ready for setup-full.sh (KAN-579): what our VM already has and a hosted runner
# lacks. Needs uv on PATH. The split jobs of the "Run OSWorld full list" workflow call it, and so does a free job of
# osworld-free.yml. It changes the whole machine, so run it only on a runner that is thrown away.
set -euo pipefail

# The task machine needs KVM, and the runner's user is not in the kvm group.
echo 'KERNEL=="kvm", GROUP="kvm", MODE="0666", OPTIONS+="static_node=kvm"' | sudo tee /etc/udev/rules.d/99-kvm4all.rules
sudo udevadm control --reload-rules
sudo udevadm trigger --name-match=kvm
sudo udevadm settle
[ -r /dev/kvm ] && [ -w /dev/kvm ] || { echo "::error::/dev/kvm does not open read-write"; exit 1; }
# Without these the desktop container cannot forward the screenshot port (osworld-free.yml).
sudo modprobe ip_tables
sudo modprobe iptable_nat
# Room for OSWorld's task image (about 11 GB zipped).
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc
df -h /

# setup.sh keeps an osw-venv it finds: OSWorld runs on Python 3.11, as on the VM, not the runner's own Python.
uv venv --python 3.11 "$HOME/osw-venv"
uv pip install -q --python "$HOME/osw-venv/bin/python" uv
# The CPU-only torch wheels: the default ones pull several GB of CUDA.
{
  echo "UV_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu"
  echo "UV_INDEX_STRATEGY=unsafe-best-match"
} >> "$GITHUB_ENV"
