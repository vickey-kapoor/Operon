#!/usr/bin/env bash
# KAN-669: tells the heavy ci.yml jobs that a pull request changes only docs, so they skip their steps and pass.
# Called as `bash tests/docs_only.sh BASE_SHA`. Anything uncertain, a git error included, runs everything.
# Not docs here: README.md (the docker image and the package build read it), a folder's CLAUDE.md, and anything
# under .claude/ or .github/ (agent rules and CI itself, which tests read).
set -u

base="${1-}"

docs_only() {
  [ -n "$base" ] || return 1
  git diff --quiet --no-renames "$base" HEAD -- . \
    ':(exclude)docs/*.md' ':(exclude)docs/*.png' ':(exclude)docs/*.gif' ':(exclude)docs/*.svg' \
    ':(exclude)CLAUDE.md' ':(exclude)AGENTS.md' ':(exclude)CHANGELOG.md' \
    ':(exclude)CODE_OF_CONDUCT.md' ':(exclude)CONTRIBUTING.md' ':(exclude)SECURITY.md' || return 1
  # git's * crosses /, so the excludes above also match a dot folder such as docs/x/.claude/.
  git diff --quiet --no-renames "$base" HEAD -- 'docs/.*' 'docs/*/.*' || return 1
  # Exit 1 is "there is a difference": an empty diff (0) and a git error both run everything.
  git diff --quiet --no-renames "$base" HEAD --
  [ "$?" -eq 1 ]
}

if docs_only; then
  echo "only=true" >> "${GITHUB_OUTPUT:-/dev/null}"
  echo "Docs-only change: the steps after this one are skipped."
else
  echo "Not a docs-only change (or it cannot be told): every step runs."
fi
exit 0
