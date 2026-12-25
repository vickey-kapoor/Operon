#!/usr/bin/env bash
# Setup of the benchmark VM for the OSWorld full list (KAN-524): setup.sh, then an OSWorld checkout of its own at the
# commit the list was made from. $HOME/OSWorld, which the 25-task run uses, is left as setup.sh leaves it. Safe to
# repeat: a checkout at another commit or with changed files is put back. The "Run OSWorld full list, one part (own VM)"
# workflow calls it before each run.
set -euo pipefail

REPO_DIR="${1:-$PWD}"   # the Operon checkout to install

"$(dirname "${BASH_SOURCE[0]}")/setup.sh" "$REPO_DIR"

commit="$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["osworld_commit"])' "$REPO_DIR/evals/osworld_full.json")"
[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || { echo "evals/osworld_full.json holds no OSWorld commit" >&2; exit 1; }

full="$HOME/OSWorld-full"
git init -q "$full"
git -C "$full" fetch -q --depth 1 https://github.com/xlang-ai/OSWorld "$commit"
git -C "$full" checkout -q --detach --force "$commit"
git -C "$full" clean -q -ffdx
head="$(git -C "$full" rev-parse HEAD)"
changed="$(git -C "$full" status --porcelain)"
if [ "$head" != "$commit" ] || [ -n "$changed" ]; then
  echo "$full is not a clean checkout of OSWorld at $commit (it is at $head)" >&2
  exit 1
fi

"$HOME/osw-venv/bin/uv" pip install -q --python "$HOME/osw-venv/bin/python" -r "$full/requirements.txt"
echo "OSWorld full list commit: $head"
