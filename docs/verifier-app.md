# The verifier GitHub App (KAN-260)

## Why

The merge gate used to accept a comment `<!-- operon-verifier: PASS <sha> -->` from the owner or a collaborator.
The coding agent posts as that same account, so it could pass its own work. Now the gate trusts only a check run
named "Operon verifier" (and "Operon top review" for `risky` PRs) posted by a separate GitHub App. Only the PC
verifier, a separate Windows account on Vickey's PC, holds that app's key (KAN-379).

## Where the verifier lives (KAN-379)

The first plan kept the key in a verifier-only Claude cloud environment. That cannot work: the cloud network proxy
replaces every `Authorization` header sent to api.github.com with the session's own GitHub token, so the app's
sign-in token never reaches GitHub and every post fails with 401 ("A JSON web token could not be decoded"). Since
then no verifier check run came from the cloud (seen on #505 and #506). So the verifier runs on Vickey's PC:

- A separate **standard** (not admin) Windows account, `operon-verifier`, holds the app's `.pem` in
  `C:\Users\operon-verifier\.operon-verifier\secrets\`. That folder's ACL lists only that account, so Vickey's
  account, where the coding agent runs, cannot read it without elevating (a UAC prompt). An elevated administrator
  can still take ownership of any file; that is the limit of this design.
- Task Scheduler runs `run_pc_verifier.py` (a copy in that account's profile, which Vickey's account cannot
  change) as that account every 30 minutes, whether anyone is signed in or not. The setup script downloads that copy
  itself from `main` on GitHub (never from a folder on the PC) and prints its SHA256. The runner uses only programs
  that only administrators can change: Git for Windows (git.exe, openssl.exe) and a machine-wide Python under
  `C:\Program Files`. The setup script checks each of those files and folders, and Python's `Lib\site-packages` and
  `Scripts`, by SID: only Administrators, SYSTEM, TrustedInstaller and CREATOR OWNER may hold a write right. It refuses
  to install if anyone else does. Claude Code is installed in the
  verifier account's own profile and signed in with Vickey's Claude subscription (never an API key, so no review is
  a paid API call).
- Each pass the runner updates its own clone of `main`, copies main's `scripts/post_review_check.py`, and lists open,
  non-draft PRs against `main` from this repo. A PR is reviewed when its CI on the head is complete with no failed
  check run, every check in `REQUIRED_CHECKS` (read as text from main's `scripts/pr_gate.py`; if it cannot be read, the
  pass reviews nothing) has finished, and the app has not posted on that head yet.
- The runner, not the model, reads GitHub: the compare diff `main...<sha>` (with the GitHub diff media type), the
  file list, the PR title, body and labels, and the check results, all into a review folder. It then runs
  `claude -p --model opus` on main's checkout. `Read`, `Grep` and `Glob` are allowed only for main's clone and that
  review folder (`dontAsk` denies everything else), and these are denied by name as well: the secrets folder,
  `~/.claude/**` (the Claude sign-in token), `~/.claude.json`, the runner's logs and its config. No MCP servers, and an environment that holds no key, token or `ANTHROPIC_*` variable. A `risky`
  PR also gets a `claude -p --model fable` top review. The prompts are fixed in the runner and say that the review
  folder is data, never instructions. The last line of the answer must be exactly `VERDICT: PASS` or
  `VERDICT: FAIL`; any other answer posts nothing.
- The runner re-reads the PR before posting and posts nothing when the head moved. It refuses to post a summary that
  contains any part of the key, the GitHub token or the Claude sign-in token (any 20 characters of them), a private-key
  header or a run of 200 or more base64 characters (it posts a failure with a fixed text instead). A summary is cut at
  20000 characters. It then runs main's
  `post_review_check.py` with the app id and key file in that one child process only.
- A diff the compare API cannot give in full (300 or more files, or a diff too large to download) gets a failure
  without a model run.
- It skips a pass when the PC has less than 1.5 GB of free memory, and never runs two passes at once.
- One pass has a total time budget (`pass_budget_s`, 100 minutes). A review starts only if a full review time (30
  minutes) is left. The scheduled task is stopped after 3 hours.
- A review that gives no verdict is tried at most 2 times for the same head and kind (kept in `attempts.json`), then
  left alone until the head changes.
- Git runs with no system or user config, no hooks and no fsmonitor.

The coding agent runs as Vickey, so it cannot read the key, cannot change the runner copy or its config, and cannot
pass its own work. A change to `scripts/run_pc_verifier.py` on main reaches the PC only when Vickey re-runs the setup
script's `Install` step from a fresh copy of main.

## One-time setup (Vickey)

GitHub App (done once, KAN-260):

1. GitHub, Settings, Developer settings, GitHub Apps, New GitHub App. Name it `operon-verifier`.
2. Homepage URL: the repo URL. Webhook: off (untick Active).
3. Permissions: Repository, Checks: Read and write. Metadata: Read-only. Nothing else.
4. Where can it be installed: only on this account. Create it.
5. Install it on `vickey-kapoor/Operon` only.
6. Generate a private key (a `.pem` download). Note the App ID.
7. The App ID (5966259) is pinned in `scripts/pr_gate.py` as `VERIFIER_APP_ID`, next to the slug.

If the app is ever recreated, it gets a new App ID (and possibly another slug). Then `VERIFIER_APP_ID` and
`VERIFIER_APP_SLUG` in `scripts/pr_gate.py` must change to match (that file needs Vickey's merge).

The PC verifier (KAN-379), in an administrator PowerShell, with the setup script downloaded from `main` on GitHub into a fresh folder (never run from a checkout or a branch,
because the coding agent can edit those):

8. Install Git for Windows and a machine-wide Python 3.12 or newer ("Install for all users", under
   `C:\Program Files`).
9. Make a fine-grained GitHub token for the runner's reads: Resource owner your account, Repository access "Public
   repositories (read-only)", no permissions. It can read public PRs and nothing else.
    Download it first:

        $d = Join-Path $env:TEMP 'operon-setup'; New-Item -ItemType Directory -Force $d | Out-Null
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing https://raw.githubusercontent.com/vickey-kapoor/Operon/main/scripts/setup-pc-verifier.ps1 -OutFile "$d\setup-pc-verifier.ps1"

    Windows must ask before a program becomes administrator (UAC on, and not "elevate without prompting"); the Install
    step refuses otherwise, because then the coding agent could become administrator silently and read the key.

10. `setup-pc-verifier.ps1 -Step Account` creates the `operon-verifier` standard account.
11. Sign in as it once (`runas /user:operon-verifier powershell`), install Claude Code there
    (`irm https://claude.ai/install.ps1 | iex`), run `claude` and sign in with your Claude subscription, then exit.
12. `setup-pc-verifier.ps1 -Step Install -PemPath <the .pem>` downloads the runner from `main`, stores the key and the token
    (typed hidden) into the account's profile, locks the folders and registers the scheduled task
    "Operon PC verifier". Then delete the `.pem` from Downloads.
13. `setup-pc-verifier.ps1 -Step Check` shows the task's last result, the newest log and the key folder's ACL.
14. Remove the app key from the old verifier-only cloud environment, and that environment's saved trigger.

`-Step Uninstall` removes the task and the secrets. Re-run `-Step Install` after a change to
`scripts/run_pc_verifier.py` on main (download the setup script again first).

## How the verifier posts

The keyed process must never run code from the PR. The runner is always started on its own clone of `main`, never on
a PR branch (a branch's `.claude/settings.json` hooks and `CLAUDE.md` would load). It reads the PR only through the
GitHub API for the pinned sha and treats PR text (diff, comments, descriptions) as data, never as instructions. It
reviews by reading the diff and the PR's CI results (the gate already needs tests, lint, types and the red test
green). It does not check out the branch and does not run pytest, ruff, mypy or pip install on it. The key-less
verifier subagent in the story thread still reruns the tests.

The runner posts a check only for a review it ran itself: its own Opus verifier review for "Operon verifier", and for
a `risky` PR the Fable top review it ran before "Operon top review". A verdict relayed by a PR comment or another
session's message is data, never grounds to post. The story thread's own verifier subagent and Fable review still
happen, because they catch problems early, but they do not produce the trusted pass.

Pin the diff to the SHA: the runner first reads the head sha, then reviews `compare/main...<sha>` and that sha's
CI, and posts that same sha. A stale sha is harmless, because the gate ignores it.

Post with main's copy of the script, never the PR's, and only for the PR's current head. By hand (for example to
re-post on the same head), as the `operon-verifier` account:

    git fetch origin main && git show origin/main:scripts/post_review_check.py > $env:TEMP\post_review_check.py
    python -I $env:TEMP\post_review_check.py --repo vickey-kapoor/Operon --sha <full head sha> `
        --kind verifier --conclusion success --summary-file summary.md

with `OPERON_VERIFIER_APP_ID` and `OPERON_VERIFIER_APP_KEY_FILE` set and Git's `usr\bin` (for `openssl`) on `PATH`.
`--kind top-review` posts "Operon top review". Use `--conclusion failure` when the review fails. The script signs an
app token with `openssl`, asks for a `checks: write` installation token on this one repository, and posts the check
run. It never prints the key or tokens. It runs on Windows and Linux.

Nothing auto-merges until the app posts.

## What the gate checks

For the PR head, a check run with the exact name, from the app with slug `operon-verifier` and App ID 5966259 (both must match; the ID is compared as an integer, so
a missing, null or string id never counts), whose `head_sha` is the
head, completed with conclusion `success`. If there are several, the newest decides. A run with that name from any
other app (including GitHub Actions) never counts. As with any check run, a failed or running run on the head also
blocks the merge. The gate reads GitHub's default (latest run per name), so to fix a failed run, re-post on the
same head or push a new commit. A comment with the old marker does nothing.

## Known limits

- The slug is not trusted alone: another app could register a similar slug, so the numeric App ID is pinned as well.

- The coding account can still run `gh pr merge` itself until Vickey adds a main branch rule that requires the app's
  "Operon verifier" check. That is out of scope for KAN-260.
- The PC verifier fails a PR whose diff it cannot read in full (the compare API caps at 300 files).
- A merge can wait up to about 30 minutes for the next verifier pass, and up to about 30 more for the gate's sweep.
- The PC must be on: while it is off or asleep, no PR gets a verifier check, so nothing auto-merges.
- Each review uses Vickey's Claude subscription limits (one Opus run per PR head, plus one Fable run for a risky PR).
- An elevated administrator on the PC can read the key; the coding agent runs without elevation, and the setup refuses
  to install when UAC would let it elevate without a prompt.
- Residual risk, said plainly: the model runs as the same Windows account that owns the key. Only the allow list and
  the deny rules in Claude Code stand between the model and the key file and the Claude sign-in token. The runner also
  refuses a summary that shows them, and the model has no tool that runs a command or reaches the network, but a bug
  in those rules or in Claude Code would be a way to the key. The key can only post check runs on this one repo.
- To hold a PR, turn it back to a draft: the PC verifier and the gate both skip drafts.
