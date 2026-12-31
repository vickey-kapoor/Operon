# Switched-off features (KAN-568, first step)

Every feature that is off with default settings, read from `src/operon/core/settings.py` on 2026-12-29 (main at
`24ef7c2`). Vickey's picks are below; the switches they marked for deletion are gone from the tables. Nothing here
approves a paid run.

Every name below starts with `OPERON_`. `docs/configuration.md` has the full description of each. Empty names, keys,
paths and addresses that only fill in a value are not listed.

`TRUST_CATEGORIES` (asks before a click that means pay, send, delete and the like) is on by default since KAN-551, so
it is no longer listed. A benchmark run still has it off.

## Vickey's picks (2026-12-29)

| Group | Pick | Where it goes |
|---|---|---|
| Safety: the first six switches | Keep. Test them on their PC, then turn on those that work (`TRUST_CATEGORIES` is on since KAN-551) | KAN-551, KAN-559, KAN-629 |
| Safety: your own lists and work folder | Keep | Yours to fill in |
| Finish-task helpers | Keep and test. `RUNNING_PLAN` and `SUBTASK_PLANNER` stay until KAN-398 | KAN-630, KAN-398 |
| `KEEP_SCREENSHOTS` and `SHORT_CONTEXT` | Test both and keep one | KAN-631 |
| Extra abilities | As suggested below: keep `TASK_FILES`, `SECRETS` and `STRUCTURE` with tests; `TOOLS=all` stays off | KAN-632 |
| `PLANNER`, `TASK_NOTE`, `EXPECT_CHECK`, `W365_*`, `PROGRESS_REVISIT` | Delete | Deleted (KAN-568) |
| `CHANGE_NOTE` | Delete only if `SMART_CAPTURE` is kept after its test | KAN-630 |

The paid tests are not approved: each one needs Vickey's own OK for that run and its cost.

## What a test costs (estimates, not measured)

| Mark | Test | Cost |
|---|---|---|
| **Free** | No model call: the free tests, or a check by hand | $0 |
| **PC** | One or two short tasks on your PC with your own key, with the switch on | a few cents |
| **15** | Our 15 own tasks (`sanity.yml`), Gemini only, with the switch on | about $0.20 of model credit (up to double from January) plus $0.50 to $1 of machine time |
| **25** | 25 OSWorld-Verified tasks, switch on against switch off | about $1.30 to $2.60 of model credit for each side, plus machine time |

Basis: Gemini's 15 tasks cost $0.18 on 2026-12-28 (run 52356994653, switches off); machine time from `docs/cost.md`.

- `sanity.yml` cannot turn these switches on yet (it offers only a model, a planner and a cost cap). A small free
  change is needed before any **15** test.
- One run of each side shows whether a switch breaks things, not whether it helps a little.
- Test one switch per run, or you can't tell which one made the difference.
- Every paid test needs your OK and your Approve click.

## Safety (suggest testing these first)

| Switch | What it does | How to test | Cost | Suggestion |
|---|---|---|---|---|
| `CLICK_TEXT` | Reads the words under a click, so the safety check knows what is being pressed. Needs the `ocr` extra | Time it and try it on a Windows machine (KAN-235); time it per click | PC | **Keep, test, turn on** |
| `INTENT_CHECK` | In auto mode, a cheap model checks that a risky action fits what you asked | Auto mode tasks, one fitting and one not | PC | **Keep, test** |
| `FRESH_LOOK` | Skips a click if the screen changed while the model was thinking. `watch` only counts what it would skip | A page that moves under the pointer; the benchmarks count in `watch` (KAN-537) | PC | **Keep, test** |
| `FOCUS_GUARD` | Windows: does not type or click if another program jumped in front | Open a pop-up window during a run | PC | **Keep, test, turn on** |
| `DPI_AWARE` | Windows: clicks land right on scaled screens | A click run on a screen set to 150% | PC | **Keep, test, turn on** |
| `TRUST_DENY`, `TRUST_ALLOW_DOMAINS` | Your own list of blocked words, and of the only sites allowed (empty) | Free tests cover them | Free | **Keep** (your choice to fill in) |
| `WORK_FOLDER` | Keeps file actions inside one folder (empty) | Free tests cover it | Free | **Keep** (your choice to fill in) |

## Helps finish tasks

| Switch | What it does | How to test | Cost | Suggestion |
|---|---|---|---|---|
| `SETTLE_DETECT` | Waits until the screen stops moving, not a fixed time | 15 tasks; compare passes and time | 15 | **Keep, test** |
| `SMART_CAPTURE` | The same wait, plus small pictures of what moved and a close-up of what changed (adds tokens) | 15 tasks; compare passes and cost | 15 | **Keep, test** |
| `CHANGE_NOTE` | One line of text about what flashed past | Covered by the `SMART_CAPTURE` test | Free | **Delete** if `SMART_CAPTURE` is kept after its test |
| `UNCHANGED_NOTE` | Tells the model when its action changed nothing on screen (KAN-613) | 15 tasks; compare passes | 15 | **Keep, test** |
| `DONE_CHECK` | A second model checks "done" from the last screen | 15 tasks; count wrong "done" | 15 | **Test against `DONE_PROOF`, keep one** |
| `DONE_PROOF` | "Done" must point to the steps that prove it (no extra call) | 15 tasks; count wrong "done" | 15 | **Test against `DONE_CHECK`, keep one** |
| `STUCK_MODEL` | A stronger model for one step when a run goes wrong (never tried on real Gemini, RFC 0006) | A task known to get stuck | PC | **Keep, test** |
| `LOOP_FLAG` | Notes a loop and tells the model once | 15 tasks | 15 | **Keep, test** |
| `ASK_USER` | The model can ask you a question and wait | A task with a sign-in page | PC | **Keep, test** (daily use) |
| `LESSONS` | A failed run leaves a lesson for later runs | Fail a task, run it again | PC | **Keep, test** |
| `RUNNING_PLAN` | The model keeps its own short plan. Already on for a run you start with "Show me the plan first" | KAN-398 (already planned, needs a new date and OK) | 25 | **Keep until KAN-398** |
| `SUBTASK_PLANNER` | A Claude model hands the screen model one subtask at a time. Needs an Anthropic key | KAN-398, or 15 tasks with `sanity.yml`'s planner box ($4 to $7 for all three models, over its $2 cap) | 25 | **Keep until KAN-398** |
| `BATCH_HINT` | Tells the model it may send several actions at once | 15 tasks; compare steps and cost | 15 | **Keep, test** |
| `GIVE_UP_LINE` | Tells Claude and GPT how to say "this can't be done" | 15 tasks with Claude or GPT | 15 | **Keep, test** |
| `EXACT_TASK` | Tells the model to do exactly what the task asks, and nothing more | The 14 OSWorld tasks it is meant to fix plus about 10 that passed, GPT-6.3 Astra, switch on, once. No workflow can run a chosen list of tasks yet, so a small free change is needed first. Needs your OK for that run and its cost | About 24 OSWorld tasks on a top-tier model; about $4 (estimate from KAN-671: about 24 tasks at $0.15 each, that run's average) | **Keep, test.** Keep it on only if more of the 14 pass and none of the 10 breaks for this reason |

## Cheaper long runs

Short tasks never reach these limits, so the 15 tasks would not show much. Use long tasks.

| Switch | What it does | How to test | Cost | Suggestion |
|---|---|---|---|---|
| `KEEP_SCREENSHOTS` (0, keep all) | Sends only the last few screenshots | 25 tasks; compare passes and cost | 25 | **Test against `SHORT_CONTEXT`, keep one** |
| `SHORT_CONTEXT` | Sends a short record of older turns, not all of them | 25 tasks; compare passes and cost | 25 | **Test against `KEEP_SCREENSHOTS`, keep one** |

## Extra abilities (off on purpose: you turn them on when you want them)

| Switch | What it does | How to test | Cost | Suggestion |
|---|---|---|---|---|
| `REMOTE` | Start tasks from your phone | `docs/remote.md` setup, one task | PC | **Keep** |
| `PHONE_NOTIFY_URL`, `HITL_WEBHOOK_URL` (empty) | A notice on your phone, or to a web address, when a run needs you | Set it, finish one task | PC | **Keep** |
| `TASK_FILES` | Give a task files or a folder | Add a file in the Run room and ask about it | PC | **Keep, test, turn on** |
| `STRUCTURE`, `STRUCTURE_READ` | Read the controls on screen, and act on them by name | Run once inside the 2026-12-15 hybrid run (18/25 against 19/25, with shell tools on too) | 25 | **Keep, test alone** |
| `TOOLS=all` | Adds running shell commands (the file tools are already on) | Same hybrid run | 25 | **Keep off** by default |
| `SECRETS` | The model types a saved password without seeing it | A sign-in on a test page | PC | **Keep, test** |
| `PARALLEL_RUNS` (1) | Several browser runs at once | Start two hidden-browser runs | PC | **Keep** |
| `MODEL_PROFILE` | Claude, GPT or another model instead of Gemini | Already run in benchmarks and the 15 tasks | Free | **Keep** |
| `CLAUDE_ZOOM` | Claude may ask for a zoomed picture. Tested: helps on tiny targets, no gain on desktop tasks and 17% more cost (`docs/reports/grounding-and-flakiness.md`) | Done | Free | **Keep off** |

## Choices and developer switches (not features; suggest leaving them alone)

- Other ways to do the same job: `ENVIRONMENT` (where desktop runs happen), `USE_VERTEX`, `CAPTURE_BACKEND=dxgi`,
  `GEMINI_SAFETY=high_only`, `BROWSER_HEADLESS`, `DOCKUR_PULL`, `KEYRING=off`, `PERMISSION_MODE` (`ask` or `auto`).
- For testing and benchmarks: `BENCHMARK`, `AUTO_CONFIRM`, `TRACE`, `STRICT_ERRORS`, `TEST_SAFE_MODE`,
  `BROWSER_HAR_DIR`, `BROWSER_EXTRA_HEADERS`.
- Keep off for safety: `ALLOW_UNAUTHENTICATED`, and the empty `CORS_ORIGINS` and `ALLOWED_HOSTS` lists.

Not checked: the two GitHub repository variables that switch automation (`OPERON_AUTO_MERGE`,
`OPERON_BLOB_AUTO_CLEANUP`); their values can't be read from a cloud session.
