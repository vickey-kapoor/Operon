#!/usr/bin/env bash
# Setup of the benchmark VM for the OSWorld full list (KAN-524): setup.sh, then an OSWorld checkout of its own at the
# commit the list was made from. $HOME/OSWorld, which the 25-task run uses, is left as setup.sh leaves it. Safe to
# repeat: a checkout at another commit or with changed files is put back. The "Run OSWorld full list, one part (own VM)"
# workflow calls it before each run. OSW_PYTHON_ONLY=1 (see setup.sh) works here too: the free Debian job.
# OSWORLD_SAVED: a saved copy of OSWorld's code, used before the download (scripts/fetch-commit.sh, KAN-679).
set -euo pipefail

REPO_DIR="${1:-$PWD}"   # the Operon checkout to install

commit="$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["osworld_commit"])' "$REPO_DIR/evals/osworld_full.json")"
[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || { echo "evals/osworld_full.json holds no OSWorld commit" >&2; exit 1; }
fetch_commit="$(dirname "${BASH_SOURCE[0]}")/../fetch-commit.sh"

# A fresh runner with a saved copy: fill setup.sh's checkout from it, or its `git clone` would still need the server.
if [ -n "${OSWORLD_SAVED:-}" ] && [ -f "$OSWORLD_SAVED" ] && [ ! -d "$HOME/OSWorld/.git" ]; then
  "$fetch_commit" https://github.com/xlang-ai/OSWorld "$commit" "$HOME/OSWorld" "$OSWORLD_SAVED"
fi

"$(dirname "${BASH_SOURCE[0]}")/setup.sh" "$REPO_DIR"

full="$HOME/OSWorld-full"
[ -d "$full/.git" ] || git init -q "$full"
if [ "$(git -C "$full" rev-parse --verify -q HEAD || true)" != "$commit" ]; then
  "$fetch_commit" https://github.com/xlang-ai/OSWorld "$commit" "$full" ${OSWORLD_SAVED:+"$OSWORLD_SAVED"}
fi
git -C "$full" reset -q --hard "$commit"
git -C "$full" clean -q -ffdx
head="$(git -C "$full" rev-parse HEAD)"
changed="$(git -C "$full" status --porcelain)"
if [ "$head" != "$commit" ] || [ -n "$changed" ]; then
  echo "$full is not a clean checkout of OSWorld at $commit (it is at $head)" >&2
  exit 1
fi

"$HOME/osw-venv/bin/uv" pip install -q --python "$HOME/osw-venv/bin/python" -r "$full/requirements.txt"
# setup.sh loaded $HOME/OSWorld; load this checkout's code the same way, with its requirements installed.
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
(cd "$scratch" && PYTHONPATH="$full" "$HOME/osw-venv/bin/python" -B \
  -c "import desktop_env.desktop_env, desktop_env.providers.docker.manager, desktop_env.providers.docker.provider") || {
  echo "::error::The full list's OSWorld desktop code does not load on this machine (see the error above), so no task could start." >&2
  exit 1
}
echo "OSWorld full list commit: $head"
