# Changelog

All notable changes to Operon are written here, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the version follows
[Semantic Versioning](https://semver.org/). The version lives in `pyproject.toml`; `operon --version` and
`operon.__version__` read it from the installed package, so there is no second copy to keep in step.

This file was seeded in KAN-259 from the merged pull requests in the git history (#292 onward). It groups them by
theme and does not list every commit. How to cut a release is in [docs/releasing.md](docs/releasing.md).

## [Unreleased]

### Changed
- OSWorld benchmark runs now tell Operon the test machine's public password after the task text, as OSWorld's own
  agents are told (KAN-540). Their scores are not compared with earlier runs, and an earlier full-list run cannot be
  resumed.
- Operon now asks before clicks such as "Delete all" and "Send" by default (`OPERON_TRUST_CATEGORIES`, KAN-551).
  It also reads the words Gemini gives with each click and button names written without quotes. Set it to `off` to
  stop the questions. Benchmark runs keep it off: start the server with `OPERON_BENCHMARK=on` for the live benchmarks.
- The browser refuses local and private addresses (also through redirects, links and page scripts) unless
  `OPERON_BROWSER_ALLOW_PRIVATE` is on; cloud-metadata addresses are always refused (KAN-356).

### Added
- Windows Agent Arena runs are now imported and shown on the dashboard's Results page, and its cookies task can be set up
  and scored with today's Chrome (KAN-184).
- A Windows Agent Arena task that opens the Clock app now waits, up to about 5 minutes, for Clock's first-start update
  (KAN-184).
- VPI-Bench can now be run as a paid benchmark: its own workflow and `vpibench` batch cells (default cap $3), and its
  runs on the dashboard with results by site. It is our own scoring of 25 VPI-Bench cases, not the official score
  (KAN-484).
- A switch that tells the model to do exactly what the task asks and nothing more (`OPERON_EXACT_TASK`, off by
  default; OSWorld runs: `--exact-task on`) (KAN-671).
- The Linux desktop container can be started with no internet, on Linux hosts, for tests that show it harmful web
  pages (`LinuxContainerProvider(no_internet=True)`; no setting turns it on) (KAN-484).
- `OPERON_FRESH_LOOK=watch` takes the look before each click but never skips it: the run report says how many actions
  would have been skipped and how much time the look added. Benchmarks now run this way (KAN-537).
- The API compares two ended runs side by side (answer, steps, time, cost, what was changed and where the steps
  differ) and downloads the comparison with both runs' cleaned files. An ended task in the Run room has a
  Compare button that opens it as a page (KAN-640).
- "Run again with changes" on that page starts an ended task once more with another model, "Ask me" or tools, and
  compares the two when it ends (KAN-640).
- The API and schedules can switch Operon's abilities on or off for one task (`abilities`), without changing the
  server's settings (KAN-639).
- **Tools** on the Run room home page lists those abilities with a switch for each; the choice is kept on that device,
  and a task's page and report name what it had on (KAN-639).
- A task can run on a Claude or GPT model, picked in the Run room, the API, a schedule or `operon run --model`. A company
  without a saved key is greyed out and the page says how to add it. Claude and GPT work from the screen only, and a
  chosen Claude model is never swapped for another (KAN-626).

### Fixed
- Claude Sonnet 5.5 cache reads are priced at $0.10 per million tokens, Anthropic's price since 2026-10-07; they were
  counted at $0.20 (KAN-651).
- A stored secret no longer stays half readable in the text of a failed check of the model's action, and is now
  masked in JSON written inside JSON when it holds a quote, a backslash, a line break or non-English letters.
  `operon runs` masks the task text it prints (KAN-504).
- A native file upload types the path only into the run's own browser's file window, and only while it is in front;
  another program's file window is never used. It works on Windows only (KAN-548).
- A failed, stopped or timed-out call of a Gemini or open-weight model now leaves a gap mark on the run's cost and
  counts towards the dollar limit, including one cut off by the step's time limit (KAN-637, KAN-596).
- A second task can no longer start on this PC's desktop while another desktop task has not ended. The Run room
  says so and links to that task (KAN-645).
- A stored secret that the model wrote with markdown marks inside it is now masked where the marks are taken off (KAN-634).
- The dollar limit counts Claude calls that timed out, dropped, were declined, cancelled or unreadable, or reported no
  usage, and the higher rate of the Sol and Astra GPT models over 272K input tokens. A Claude reply is priced by the
  model that answered, and a model service's error text no longer carries an API key (KAN-626).

### Removed
- Five features that were off by default and unused (KAN-568): the one-time plan (`OPERON_PLANNER`), the task
  note sent with each step (`OPERON_TASK_NOTE`), the expected-change check (`OPERON_EXPECT_CHECK`), the Windows 365
  environment (`OPERON_ENVIRONMENT=windows365`) and the revisit progress rule (`OPERON_PROGRESS_REVISIT`). Their
  settings are now ignored (`windows365` is refused as an unknown environment); runs saved before still load,
  and their costs still count. If you saved `W365_GRAPH_TOKEN` or `W365_GUEST_TOKEN`, delete them yourself: Operon no
  longer masks or manages them, and `operon keys` no longer knows the names. Remove them from your `.env`, and delete
  any saved in the OS credential store (service `operon`) with Windows Credential Manager or Keychain. New runs record
  a different `prompt_fingerprint` although the default prompts did not change. `OPERON_TASK_NOTE_MAX_ITEMS` is gone
  (the limit is always 8).

### Changed
- A task that couldn't finish says what happened and what to do, in the Run room, on the phone and in
  `operon run`. It gives the model's reason for giving up. When the AI model was the trouble, it says which: the key was
  not accepted, there were too many requests or a limit was used up, the service was not working, or the model could not
  be reached or did not answer in time. At a step, time or dollar limit it names the plan step the run was on (KAN-635).
- Home in the Run room looks like a chat: one task box with "+" for files or a folder, Options and the model, three
  suggestions under it, and your tasks listed by day (KAN-628).
- The Run room has a new light look: your tasks are listed down the left, and Home shows the task box, with the
  other choices under Options and the server's real "Ask me" setting (KAN-581).
- You stay signed in to websites between tasks: browser runs, the chat page and app window included, now use
  Operon's own browser profile by default. Sign in once with `operon browser-profile open`. A kept sign-in
  means a task tricked by a web page could act as you there; `OPERON_BROWSER_PROFILE=off` turns it off. The
  model's file tools cannot open the profile folder (KAN-573).

### Added
- With `OPERON_WAIT_BEFORE_GIVING_UP=on` (off by default), a task Operon gives up on waits up to 15 minutes for you
  before it ends: take over the same screen and hand back, say what to try, or end it (KAN-634).
- With `OPERON_ASK_USER=on`, Operon's question can come with 2 to 4 ready-made answers, one button each; you can
  still type something else, and a picked answer approves no action (KAN-633).
- A new switch, `OPERON_SMART_CAPTURE` (off by default), waits for a still screen and sends the model small
  frames of what moved and a sharp close-up of what changed (KAN-571).
- Start and follow browser tasks from your phone, off by default (`OPERON_REMOTE`): a second loopback port for
  a paired phone behind `tailscale serve`, `operon remote pair`, and no file or shell tools for those tasks.
  Typing a saved secret is approved on the PC only. See [docs/remote.md](docs/remote.md) (KAN-557).
- Schedule a task to run later or every week: `operon schedule add`, or tick **Run it later** under Options in the Run room. It runs
  while Operon is running, always with a dollar limit (KAN-556).
- A notice on your phone when a task finishes, fails or needs you: set `OPERON_PHONE_NOTIFY_URL` to an ntfy
  topic address. Off by default (KAN-555).
- Give a task files or a folder: with `OPERON_TASK_FILES=on` the Run room has "Add files" and "Use a
  folder" under the "+" in the task box, the model reads them with its file tools (PDFs as text) and the file guard keeps it to them. Uploaded
  files are left out of the cleaned run download. Off by default (KAN-397).
- See and edit the model's plan before a run starts: the "Show me the plan first" box in the Run room,
  `operon run --review-plan`, or `review_plan` in the API. OKing a plan approves no action (KAN-393).
- Shorter requests on long runs: with `OPERON_SHORT_CONTEXT=on` the model is sent the task, a short record of
  the older turns and only the latest turns whole, and what you told the run is kept. Off by default (KAN-395).
- WebArena-Verified (shop admin site) and OSWorld 2.0 benchmarks, scored by their official checkers (KAN-496,
  KAN-497).
- WebGames benchmark: 52 browser puzzles, each passed only by naming the password the solved page shows (KAN-483).
- An optional planner model over the screen model, off by default (KAN-396).
- OSWorld runs can switch the free proof check of the model's done on (`--done-proof on`, batch word `doneproof`);
  it is off otherwise, whatever the machine has set, and such a run is named "done proof" (KAN-541).
- The whole OSWorld list (360 tasks, no Google Drive) can be run in parts by hand, also from GitHub, never paying
  for a task twice,
  and Claude and GPT can be told how to give up (`OPERON_GIVE_UP_LINE`, off by default) (KAN-524).

### Changed
- Operon moves to each lab's newest cheap model: Gemini 3.5 Flash-Lite is the default for runs, the done check and
  the intent check; the planner model defaults to Claude Haiku 5.5; benchmarks and the sanity test offer Claude Haiku
  5.5 and GPT-6 Luna. Their long-prompt prices are counted per request. Graders are unchanged (KAN-546).
- The default Gemini model is named `gemini-3.6-flash`, with its own price (KAN-510).

### Security
- Stored secrets are masked in more places: run answers, run lists and artifacts, the saved run history, the
  model-call files and model service errors (KAN-422, KAN-424, KAN-426, KAN-433, KAN-450).

### Removed
- The `/bench` PR comment and the OSWorld 2.0 task-list workflow (`osworld-v2-tasks.yml`). Run the task check
  by hand with `python -m evals.osworld_v2_tasks`.

## [0.2.0] - 2026-12-17

The first versioned entry. Version 0.1.0 never had a changelog, so this one covers everything merged so far.

### Added
- Hybrid agent (KAN-269, 270 to 275): the model can read the controls on screen and act on them by id, next to
  pixels, behind `OPERON_TOOLS`. Backends for the browser, Linux accessibility tree, Windows UI Automation and the
  OSWorld VM; per-step counts of which way the model acted (#463 to #469, #464, #466, #467, #465).
- OSWorld: run environment, 25-task subset runner, Claude and GPT through the model adapter, a Google Cloud VM
  built with Terraform, one-job runners, a hybrid switch, newest-model option, captioned MP4 run videos
  (#304, #341, #344, #386, #471, #504).
- Run environments for desktop runs: dockur-windows, Azure VM and Windows 365, with billed and throwaway
  providers (KAN-80, #508).
- Safer, cheaper runs (KAN-77 batch 1, #507): safe run downloads, fewer screenshots and calls, a stuck-loop flag,
  faster Windows capture.
- Honest claims (KAN-330, #496): a done is checked against the run log, behind `OPERON_DONE_PROOF` (off), and a
  separate done check behind `OPERON_DONE_CHECK` (#363); unproven dones are reported in saved runs (#481).
- Model and key handling: Windows Credential Manager for API keys (KAN-186), secrets vault, Gemini can give up
  on a task, stop after replies of words only, fresh look before a click, settle detection
  (#353, #375, #378, #380, #381).
- Free evaluation phase (KAN-245, #498): scorecard, better or worse line, dashboard chart, OSWorld replays and
  Claude and GPT replays; free end-to-end tests for past bug classes (#365).
- Dashboard API route tests run in CI (KAN-261, #502); a look-alike reviewer agent (KAN-242, #499).
- Failures: one failure cause per failed run, grouped in benchmark summaries (KAN-175, #357); run id in every log
  line and failed starts fail the run (KAN-199, #509).
- The Operon version is recorded in each run's `settings.json` and in OSWorld and grounding reports and their
  dashboard config, next to the commit (KAN-259).
- `OPERON_BENCHMARK` setting: marks a run as a benchmark run, as the OSWorld VM already is, so the real-PC click
  safety defaults stay off for benchmarks (KAN-235).
- OCR click text: the words under a click (or a drag's start) with no element name are judged by the risk
  categories as well as the deny and confirm phrases (KAN-235).
- Drop flag: an OSWorld or grounding run that falls 8 (OSWorld) or 5 (grounding) points against the last good run
  is flagged in its summary, in the Slack alert and in the `/bench` comment; `--drop-points` or
  `OPERON_BENCH_DROP_POINTS` sets the threshold, 0 turns it off (KAN-258).
- One front door for starting runs: `/run-task`, `/desktop/run-task`, `operon run` and the front door's routes all
  start a run through one function (KAN-200).
- Every module is type-checked: the mypy baseline list is empty (KAN-159, KAN-256).

### Changed
- The thin harness is the only harness; the Full harness was removed (KAN-183, #338, #339).
- Paid runs are limited to the OSWorld and grounding public benchmarks (KAN-184, #342).
- The built-in browser, SDK, MCP server, YAML task files, task page UI and PyPI release workflow were removed to
  focus on the test bench (#330 to #332).
- Workflows trimmed and renamed in plain words; one benchmark entry point (#301, #303, #318, #401).
- Pull requests are labelled `low-risk`, `risky` or `needs-vickey`, and the gate merges the first two itself once
  checks, a real $0 check run and Codex pass (KAN-216, 298, 319, 337;
  #369, #393, #429, #472, #489). The operon-verifier app checks are not required. Paid runs wait for Vickey's approval in the `paid-runs` environment (KAN-282, #391).
- Code shared by seven copied patterns was merged into shared helpers (KAN-199, #501, #503).
- Coding moved to Claude Code on the Windows PC; the local playbook and setup guide were added (#475, #483).

### Fixed
- Safety: `http_get` private-address block, clean environment for shells and launched apps, loopback-only serve,
  keys never printed, no wildcard CORS, http and https only for NAVIGATE, alt+F4 blocked however it is spelled,
  allowlist hosts read the way Chrome reads them (KAN-180, 181, 187, 191, 209, 315; #352, #356, #359, #419, #470, #474).
- Input: scroll in wheel clicks, held shift and ctrl on Claude and GPT clicks, "<" on Linux, lock, print and
  xdotool key names, OSWorld typing of dashes, accents, empty fields, long text and Calc clearing
  (KAN-171, 292, 293, 301, 312, 323, 324, 326, 327; #346, #392, #405, #407, #425, #441, #443, #447, #453, #456).
- Runs: rate limits and 5xx survive, a paused run keeps its question across a restart, browser close waits, a
  crashed desktop step is marked failed, an event loop stays free for the dashboard
  (KAN-173, 189, 192, 193, 226; #348, #376, #476, #478, #479).
- The merge gate and red-test check: stale or unread proof refused, placeholder words in "Who did what", behind
  branches updated, Codex reviews carried across a main merge, process groups killed on timeout
  (KAN-281, 284, 309, 338; #433, #436, #460, #473, #492, #493, #494).

### Security
- A dependency and workflow security scan runs on every PR (KAN-34, #349); checkout tokens are not kept
  (#351); the cloud VM's key file is root-only (#336).

[Unreleased]: https://github.com/vickey-kapoor/Operon/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/vickey-kapoor/Operon/commits/main

<!-- These compare links work once `v0.2.0` is tagged (docs/releasing.md); until then `[Unreleased]` points at a tag
that does not exist yet. -->
