#!/usr/bin/env bash
# fetch-commit.sh URL COMMIT DEST [SAVED_FILE]: DEST holds exactly COMMIT of URL, checked out (KAN-679).
# A busy server must not end a run, so SAVED_FILE is used first and the download is the fallback; a download fills it.
# SAVED_FILE is one git pack, not a saved repository: a repository brings its own config, which git would obey, while
# git names every object in a pack from its content, so a pack that holds COMMIT and all below it is that commit.
set -euo pipefail

url=$1 commit=$2 dest=$3 saved=${4:-}
[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || { echo "not a full commit id: $commit" >&2; exit 2; }
export GIT_TERMINAL_PROMPT=0
# Answers that another try cannot change (evals/webgames.py FETCH_FINAL).
final='returned error: 4(0[0-79]|2[0-8]|[13-9][0-9])|certificate|not our ref|repository not found|no space left'
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# One chain of &&: inside an `if`, set -e does not stop at a failure. No --strict: it fails on a shallow pack.
from_saved() {
  git init -q --bare "$tmp/saved" &&
    git -C "$tmp/saved" index-pack --stdin <"$saved" >/dev/null &&
    echo "$commit" >"$tmp/saved/shallow" &&
    git -C "$tmp/saved" rev-list --objects --quiet "$commit"
}

source=""
if [ -n "$saved" ] && [ -f "$saved" ]; then
  if from_saved; then
    source="$tmp/saved"
    echo "using the saved copy of $commit"
  else
    echo "warning: the saved copy $saved is not a good copy of $commit, downloading" >&2
    rm -rf "$tmp/saved"
  fi
fi

if [ -z "$source" ]; then
  read -ra waits <<<"${FETCH_WAITS-5 15}"
  for ((try = 0; ; try++)); do
    # A new folder each time: git killed halfway leaves shallow.lock behind.
    git init -q --bare "$tmp/try$try"
    if timeout 120 git -C "$tmp/try$try" fetch -q --depth 1 "$url" "$commit" 2>"$tmp/error"; then
      source="$tmp/try$try"
      break
    fi
    cat "$tmp/error" >&2
    if [ "$try" -ge "${#waits[@]}" ] || grep -qiE "$final" "$tmp/error"; then
      echo "could not download $commit from $url" >&2
      exit 1
    fi
    echo "trying again in ${waits[$try]} s" >&2
    sleep "${waits[$try]}"
  done
  if [ -n "$saved" ] && ! { mkdir -p "$(dirname "$saved")" &&
    echo "$commit" | git -C "$source" pack-objects -q --revs --stdout >"$saved.new" && mv "$saved.new" "$saved"; }; then
    rm -f "$saved.new"
    echo "warning: could not save a copy in $saved" >&2
  fi
fi

[ -d "$dest/.git" ] || git init -q "$dest"
git -C "$dest" fetch -q --depth 1 "$source" "$commit"
git -C "$dest" checkout -q --detach --force "$commit"
