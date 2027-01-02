#!/usr/bin/env bash
# Gets the paid VM (operon-osworld) ready for a browser benchmark (KAN-717): uv, Operon from uv.lock, Chromium and an
# ffmpeg for the run videos. No root, no model call, no key. Safe to repeat.
#
#   scripts/osworld-vm/setup-bench.sh [REPO_DIR]      BENCH_MIN_FREE_GB: refuse below this much free disk (default 10)
#
# What the setup downloads and installs goes under $HOME/operon-bench (Docker's data is Docker's own), so the
# operon-venv of OSWorld and the sanity test is left alone:
#   uv/             uv itself
#   operon-venv/    Operon and the dev extra, exactly as uv.lock has them
#   chromium-libs/  Chromium's libraries and fonts (setup-app.sh, run with HOME set to this folder)
#   browsers/       Playwright's Chromium
#   ffmpeg-venv/    a pinned static ffmpeg with H.264: the VM has none, and without it run videos do not play in browsers
#   uv-python/      the Pythons uv downloads
#   uv-cache/, pip-cache/   their download caches
# Later steps of the job get `uv`, `python` and `ffmpeg` on PATH, and `uv sync` / `uv run` use that venv ($GITHUB_ENV,
# $GITHUB_PATH). Cleanup of a run's containers and images: cleanup-bench.sh.
set -euo pipefail

repo="$(cd "${1:-$PWD}" && pwd)"
here="$(cd "$(dirname "$0")" && pwd)"
bench="$HOME/operon-bench"
min_gb="${BENCH_MIN_FREE_GB:-10}"
[[ "$min_gb" =~ ^[0-9]+$ ]] || { echo "::error::BENCH_MIN_FREE_GB must be a whole number, not '$min_gb'"; exit 1; }

# Before anything is installed, so a full disk stops the job here and not in the middle of paid tasks.
check_disk() {   # PATH, what is true on this VM when it fails
  local kb
  kb="$(df -Pk "$1" | awk 'NR == 2 { print $4 }')"
  [[ "$kb" =~ ^[0-9]+$ ]] || { echo "::error::could not read the free disk space of $1"; exit 1; }
  echo "Free disk space at $1: $((kb / 1048576)) GB (at least $min_gb GB needed)"
  if [ "$kb" -lt $((min_gb * 1048576)) ]; then
    echo "::error::only $((kb / 1048576)) GB free at $1, and $min_gb GB are needed. $2"
    exit 1
  fi
}
untouched="Nothing was set up or run."
check_disk "$HOME" "$untouched"
if command -v docker >/dev/null && docker_dir="$(docker info -f '{{.DockerRootDir}}' 2>/dev/null)" && [ -d "$docker_dir" ]; then
  check_disk "$docker_dir" "$untouched"
fi

mkdir -p "$bench/bin"
# Their defaults are under ~/.cache and ~/.local: someone freeing disk looks in one folder.
export UV_CACHE_DIR="$bench/uv-cache" UV_PYTHON_INSTALL_DIR="$bench/uv-python" PIP_CACHE_DIR="$bench/pip-cache"
[ -x "$bench/uv/bin/pip" ] || python3 -m venv "$bench/uv"
"$bench/uv/bin/pip" install -q uv==0.14.0
ln -sfn "$bench/uv/bin/uv" "$bench/bin/uv"

export UV_PROJECT_ENVIRONMENT="$bench/operon-venv"
(cd "$repo" && "$bench/bin/uv" sync -q --locked --extra dev --python 3.14)

export PLAYWRIGHT_BROWSERS_PATH="$bench/browsers"
HOME="$bench" "$here/setup-app.sh"

[ -x "$bench/ffmpeg-venv/bin/pip" ] || python3 -m venv "$bench/ffmpeg-venv"
cat > "$bench/ffmpeg-requirements.txt" <<'REQ'
imageio-ffmpeg==0.8.2 --hash=sha256:4749aa8d7c46c0c194373e97d0dba0b8cee66cd1c4fcea84a91ac37d46f79dc1
REQ
"$bench/ffmpeg-venv/bin/pip" install -q --require-hashes --only-binary :all: --no-deps -r "$bench/ffmpeg-requirements.txt"
ffmpeg="$("$bench/ffmpeg-venv/bin/python" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
ln -sfn "$ffmpeg" "$bench/bin/ffmpeg"
encoders="$("$bench/bin/ffmpeg" -hide_banner -encoders)"
[[ "$encoders" == *libx264* ]] || { echo "::error::this ffmpeg has no H.264 encoder (libx264)"; exit 1; }

if [ -n "${GITHUB_ENV:-}" ]; then
  printf '%s\n' "UV_PROJECT_ENVIRONMENT=$UV_PROJECT_ENVIRONMENT" "PLAYWRIGHT_BROWSERS_PATH=$PLAYWRIGHT_BROWSERS_PATH" \
    "UV_CACHE_DIR=$UV_CACHE_DIR" "UV_PYTHON_INSTALL_DIR=$UV_PYTHON_INSTALL_DIR" "PIP_CACHE_DIR=$PIP_CACHE_DIR" >> "$GITHUB_ENV"
fi
if [ -n "${GITHUB_PATH:-}" ]; then
  # The last line is looked up first.
  printf '%s\n' "$UV_PROJECT_ENVIRONMENT/bin" "$bench/bin" >> "$GITHUB_PATH"
fi
check_disk "$HOME" "The setup is in $bench, but no task was started."
echo "Ready for a browser benchmark: $bench"
