# Releasing Operon

Document control: created 2026-12-17 · approver: Vickey · status: draft for her merge · version 1 (KAN-259).

The version is in one place: `version` in `pyproject.toml`. `operon --version`, `operon.__version__`, the API's
`/docs` page and each run's `settings.json` (`operon_version`) read the installed package metadata, which an
editable install freezes at install time, so after a version bump reinstall (step 2) or they show the old number.
The `version` field in benchmark reports (OSWorld, OSWorld 2.0, Online-Mind2Web, WebArena, WebGames, grounding) reads `pyproject.toml` at the checked-out commit, so it is
always current. Never type the number anywhere else.

Each run's `settings.json` also holds `code_commit` (the full sha, or null when unknown) and `code_modified` (whether
`src/` had uncommitted or untracked changes; null when unknown), read once when the process starts.

## Who cuts a release

Tags and GitHub releases are created by Vickey, or by an agent only on her explicit OK for that release. A merged
version bump does not create either. Agents never create a tag or release on their own.

## Steps

1. Pick the number (Semantic Versioning, 0.x while the interface may change): a fix is `0.N.(x+1)`, new features
   or a changed default is `0.(N+1).0`.
2. In one PR: set `version` in `pyproject.toml`, run `uv lock` (never edit `uv.lock` by hand), and in
   `CHANGELOG.md` move the "Unreleased" entries under a new `## [X.Y.Z] - date` heading and update the compare links
   at the bottom. Then reinstall so the package metadata matches: `uv sync --locked --extra dev` (or
   `.venv\Scripts\python -m pip install -e ".[dev]"`).
3. Merge the PR the normal way (checks, Codex, gate).
4. On her OK, tag the merge commit and push the tag: `git tag -a vX.Y.Z <sha> -m "Operon X.Y.Z"` then
   `git push origin vX.Y.Z`.
5. On her OK, create the GitHub release for that tag with the notes copied from that version's section of
   `CHANGELOG.md` (`gh release create vX.Y.Z --title "Operon X.Y.Z" --notes-file <that section>`).
6. Benchmark results made after the bump carry the new version next to the commit, so a score can be tied to a release.

## Run videos and GitHub releases

Today GitHub "releases" are only benchmark run-video uploads (OSWorld and WebArena, kept as prereleases; older ones also hold Online-Mind2Web), which clutters the release list
that real versions will use. The videos should move off GitHub releases, for example to workflow artifacts or
object storage. That is a workflow change (`.github/workflows`), so it is left for Vickey; it is not part of KAN-259's
code change.
