# Local setup checklist (Claude Code on the Windows PC)

Document control: created 2026-12-11 · approver: Vickey · status: draft for her merge · version 1.

All coding runs in Claude Code in the cloud (claude.ai/code), not on the PC (Vickey, 2026-12-18). This checklist is only
for when you work in your own checkout on the PC.

Do these once, in order. Each line says what it is for. Nothing here needs a paid account beyond what you already have.
No secrets go in the repo: keys stay in `.env`, the Windows Credential Manager (`operon keys set NAME`) or GitHub secrets.

## 1. Install
- [ ] **Git** (with `git config --global core.longpaths true`, helps worktrees on Windows).
- [ ] **Python 3.14** (the only Python needed). Then, in the repo: `py -3.14 -m venv .venv`, then
      `.venv\Scripts\python.exe -m pip install -e ".[dev]"` and `.venv\Scripts\python.exe -m playwright install chromium`.
      Use `python.exe -m pip`, because Smart App Control can block `pip.exe`.
- [ ] **GitHub CLI (`gh`)**, then `gh auth login` (GitHub.com, HTTPS, your own account). Check: `gh auth status`.
      The gate, CI dispatch and PR comments all run through it. Once Vickey has made the agent account (KAN-343 step 1),
      Claude Code's GitHub CLI signs in as that account, not hers.
- [ ] **uv** (for the lint, workflow-lint and audit commands that use `uvx`): `winget install astral-sh.uv`.
- [ ] **Node.js** only if you touch `dashboard/` (the `npm audit` check).
- [ ] Optional: **gitleaks** (`winget install gitleaks`) to run `gitleaks git --no-banner --redact .` before a first push.
      CI runs it anyway. Skip bandit's baseline compare on Windows (needs Linux paths; CI does it).
- [ ] Not needed and not wanted on this 8 GB PC: Docker, Windows Sandbox runs, Terraform (she runs `terraform apply` only when asked), local models.

## 2. Claude Code in VS Code
- [ ] Open `C:\Users\vicke\GitHub\Operon` and run `git pull` yourself (cloud sessions never touch it). Claude Code then
      reads `CLAUDE.md`, which points to the rules reference and this playbook (`docs/local-playbook.md`).
- [ ] Check these load: the `pipeline` skill (`/pipeline <task>`), and the pipeline agents `scanner` (Haiku), `coder` (Sonnet),
      `verifier` (Opus), `lookalike` (finds other places doing the same thing), `reviewer` (Fable 5.2). Ask Claude to list them if unsure.
- [ ] Use the repo venv in every command: `.venv\Scripts\python.exe`. Set the fake key per terminal:
      `$env:GEMINI_API_KEY = "fake-test-key"` (any real key makes a run paid).
- [ ] Permissions (a personal file, not committed): in `.claude/settings.local.json` allow the read-only and free
      commands you use all day (`git status`, `git diff`, `git log`, `gh pr view`, `gh run list`, `gh run view`, `ruff`, `mypy`, `pytest`). Keep
      prompts on for `git push`, `gh pr create`, `gh pr merge`, `gh workflow run` and anything under `.claude/`.
      Claude tells you what a prompt asks and why before you approve.

## 3. Connections
- [ ] **Atlassian connector** (Jira project KAN, Confluence space OPERON): add it in Claude Code with `claude mcp add`
      (Atlassian's current remote server address is on its docs page), or from the `/mcp` menu, then sign in when asked.
      In a session run its site lookup once to learn your cloudId and account id; do not write either into the repo.
- [ ] **Codex review** needs nothing on the PC. It is a GitHub app: `codex-review-trigger.yml` asks for it on every
      ready PR and you can comment `@codex review` for another round. Check your Codex/ChatGPT account is linked to the repo.
- [ ] **Fable 5.2** for `reviewer`: make sure your Claude Code plan lets you pick it. If not, use the `verifier`
      agent with the newest top model, and say so in the "Who did what" line.
- [ ] Not needed locally: Vercel, Neon, Azure and Google Cloud logins (only for dashboard or infra work you ask for);
      the repo secret `CODEX_TRIGGER_TOKEN` and the `paid-runs` environment keys stay in GitHub. Never add a model key as a repo secret and never approve a waiting `paid-runs` run from a session.

## 4. First-day test (all free)
- [ ] `git status` is clean on `main`, then `git pull`.
- [ ] `$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python.exe -m pytest tests/test_invariants.py -q`
- [ ] `.venv\Scripts\ruff.exe check src tests evals --select E,F,W,I --ignore E501`
- [ ] `.venv\Scripts\mypy.exe`
- [ ] `gh workflow run ci.yml --ref main` then `gh run list --workflow ci.yml --limit 1` (checks `gh` can start free CI).
- [ ] Ask Claude: "show the open `auto-work-paused` issues and the newest CI result on main". It should use `gh` only.

## 5. Daily habit
`git pull`, check main is green, pick an approved story, run `/pipeline <task>`, follow `docs/local-playbook.md`.
Say "pause" in the cloud project to stop the gate from merging; "resume" restarts it.
