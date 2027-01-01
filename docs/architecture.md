# Operon Architecture Reference
_Last refreshed: 2026-12-26_

This document describes the code currently present in this repository. It is the
single canonical engineering reference; contributor
workflow in [`../AGENTS.md`](../AGENTS.md).

## Active Runtime Shape

```text
FastAPI app
  -> operon.api.routes
  -> AgentLoop
  -> ScreenCaptureService
  -> Perception/policy backend
  -> ThinPolicy
  -> executor adapter or native executor
  -> OwnDoneVerifier
  -> ThinRecovery
  -> FileBackedRunStore
```

Browser and desktop runs share `operon.agent.loop.AgentLoop`. The API builds one loop for browser runs and one for desktop runs on first use, and keeps both on the process runtime (`operon.core.runtime.OperonRuntime`, KAN-156). The runtime also holds a `RunContext` per run for state that belongs to that run: its pending override hint, its auto-run task, and its start and finish times. See [Runtime and State](#runtime-and-state).

The perception and policy path never reads the DOM, CSS selectors, XPath or the accessibility
tree; targets are pixel coordinates. Operon has a hybrid design (KAN-269, [RFC 0004](rfcs/0004-hybrid-structure-tools.md)):
the model picks between code, screen structure and pixels, pixels are the fallback, and structure arrives only as
model-called tools behind `OPERON_STRUCTURE` and `OPERON_STRUCTURE_READ` (both off by default), with every action going through the same safety gates.
The perception/policy rule above stays true for everything outside those tools. `tests/test_invariants.py` enforces this statically by
scanning `agent/perception`, `agent/policy` and `agent/backends` for identifiers such as
`locator`, `query_selector`, `get_by_role` and `accessibility`. Structured machine state is read
only by graders after a run (`evals/desktop_state.py`, `evals/hybrid_state.py`), and by the agent only through
the structure tools (never perception or policy) when `OPERON_STRUCTURE` or `OPERON_STRUCTURE_READ` is on (RFC 0004). File, HTTP and structure
tools are declared only on the Gemini computer-use backends; a registry-model run (`OPERON_*_BACKEND=model`) stays
vision-only. The reason pixels stay the default is portability: the same loop works on any app that draws pixels, and bad
targeting is fixed by improving perception rather than by reaching into app internals.

## Package Layout

```text
src/operon/
  agent/         loop, perception, thin policy, recovery, verifier,
                 computer-use and registry-model backends, targeting,
                 progress tracking, tools, structure tools, done proof
  api/           FastAPI server, routes, front door, observer endpoints,
                 runtime wiring, websocket stream, the Run room page
  browser/       CDP BrowserManager for observable browser mode,
                 persistent browser profile
  clients/       Gemini, Claude and Gemini/Claude Computer Use HTTP clients
  core/          settings, process runtime, paths, URLs, secrets, launch env
  environments/  desktop machine providers (live, sandbox, containers,
                 OSWorld, WAA, Azure VM) and the guest agent
  executor/      browser, Windows desktop, Linux desktop, tools wrapper,
                 structure backends, native upload macro
  models/        Pydantic schemas for state, perception, policy, execution, logs, memory
  prompts/       packaged model prompts and tool notes
  store/         run persistence, memory, replay, cleanup, background writer
  cli.py         the `operon` command (subcommands in *_command.py, such as schedule_command.py)
  app_window.py  the Run room in its own window (`operon app`)
```

## Control Loop

`AgentLoop.step_run()` (`agent/loop.py`, one large file) runs one step per call, so runs are
resumable and pausable between steps. It takes a per-run lock and the loop's `_executor_lock`
(one executor serves one step at a time), then calls `_step_run_locked`, which chains stage
methods over a `StepContext` (`agent/step_context.py`, KAN-155). Fields a stage sets are
`field(init=False)`, so reading one early raises.

| Order | Stage (`agent/loop.py`) | What it does |
|---|---|---|
| 0 | `_begin_step` | Refuses runs that are not PENDING or RUNNING; enforces `max_steps` (default 25, `models/common.py`) and the dollar and time limits (`OPERON_MAX_TASK_USD`, `OPERON_MAX_TASK_MINUTES`); builds the `StepContext` |
| 1 | `_warmup_stage` | Step 1 only: a browser run without a start URL navigates to google.com if the trust gate allows it; 2.5 s settle, or with `OPERON_SETTLE_DETECT` on a wait until the screen is still (at least 1 s, because a new window may not have started drawing, KAN-264, and at most the larger of `OPERON_SETTLE_MAX_S` and 2.5 s, KAN-203; `OPERON_CHANGE_NOTE` alone keeps the fixed wait; `OPERON_SMART_CAPTURE` waits for a still screen too); skipped in test safe mode |
| 1b | `_consume_force_fresh_perception` | When the run record has `force_fresh_perception` set, waits for the UI to settle (1.0 s in a browser, 0.5 s on the desktop; `OPERON_SETTLE_DETECT` swaps the fixed sleep for settle detection), then clears the flag |
| 2 | `_capture_stage` | `ScreenCaptureService.capture` (`agent/perception/capture.py`) asks the executor for a frame and moves it to `step_N/before.png` |
| 2b | `_smart_capture_stage` | With `OPERON_SMART_CAPTURE` on, hands the backend, for this screenshot only, the small frames of the last action and a close-up of what changed (`agent/perception/smart_capture.py`), and saves them in the step folder; a failure never fails the step (KAN-571) |
| 3 | `_consume_override_hint`, `_add_secrets_hint` | Queue advisory text hints for the model: a user correction, secret names |
| 3b | `_planner_stage` | With `OPERON_SUBTASK_PLANNER` on, asks the planner model when due and queues the current subtask as a note |
| 4 | `_perceive_stage` | `perception_service.perceive` (or reuses the last perception when the screen is unchanged after a wait); stamps the monitor origin; saves the observation. Computer-use backends make the model call here and cache the decision |
| 5 | `_decide_stage` | `policy_service.choose_action` (computer-use backends return the decision cached in perceive); `_apply_monitor_origin` (monitor origin) |
| 6 | `_gate_stage` | Cancel check, then `_gate_pause_decision`: the model asked for a human, coordinate thrash (3 failures at one point), confidence threshold, trust gate, file guard. A blocked action becomes WAIT_FOR_USER and the run pauses. An approved action on a changed screen is asked about again (KAN-538). With `OPERON_FRESH_LOOK` on, a pointer action that passes then gets a fresh look at its target spot (changed: the action is not run, KAN-207). With `watch` the look is only recorded and the action runs (KAN-537) |
| 7 | `_execute_and_verify_stage` | `_execute_action` once (no retry), then `verifier_service.verify` and the change note |
| 8 | `_recover_stage` | `recovery_manager.recover`, then `validate_benchmark_integrity`; progress tracking and `progress_trace.json` |
| 9 | `_record_step_stage`, `_finish_step_stage` | Writes the `StepLog` to `run.jsonl`; sets SUCCEEDED, FAILED, RUNNING, CANCELLED or WAITING_FOR_USER; if a recovery decision names CONTEXT_RESET or SESSION_RESET, applies those side effects (ThinRecovery never chooses them; tests inject them); writes `step_timing.json`; on a terminal status writes `efficiency.json` |
| 10 | `_pause_for_cancelled_dialog` | Pauses for the person when the step cancelled a page dialog (KAN-172) |

### One action end to end

A Gemini computer-use click in batch browser mode:

1. **Capture.** `NativeBrowserExecutor.capture` (`executor/browser_native.py`) calls Playwright
   `page.screenshot` on the run's own batch Chromium. The frame size is the viewport
   (`BROWSER_WIDTH` and `BROWSER_HEIGHT`, default 1920x1080). The loop moves the frame to
   `.var/runs/<id>/step_N/before.png`.
2. **Perceive and decide in one call.** `BrowserComputerUseBackend.perceive`
   (`agent/backends/browser_computer_use.py`) renders the prompt, then
   `GeminiComputerUseHttpClient` (`clients/gemini_computer_use.py`) sends the PNG as is (no
   downscale on the Gemini path) with the `computerUse` tool plus any `OPERON_TOOLS` function
   declarations, at temperature 0. A model error is re-raised as `BackendCompatibilityError`.
   With `OPERON_ZOOM=dense` (the code default) a click is refined on a crop in one extra call,
   but only when the screen's long side is at least `OPERON_ZOOM_MIN_SIDE` (2000), so not on a
   1920x1080 viewport (`agent/actions/zoom.py`). The prompt, raw reply, parsed decision, answers
   and usage go to `step_N/computer_use_*.{txt,json}`.
3. **Scale coordinates back.** `normalize_computer_use_actions`
   (`agent/actions/translation.py`) maps Gemini's 0-999 grid to pixels with `_scale_grid_coord`
   (`value / 999 * (size - 1)`) against the frame size. Several calls in one turn become one
   `BATCH`; a `click_at` followed by an untargeted `type` is merged into one atomic TYPE at the
   click point. A `require_confirmation` safety decision holds all calls and pauses first.
4. **Policy.** `ThinPolicy.choose_action` (`agent/policy/thin.py`) returns the backend's
   decision unchanged; the loop's `_apply_monitor_origin` adds the monitor origin (0,0 for a
   browser).
5. **Gate.** `_pre_execution_gate_text` evaluates each leaf of a batch with
   `TrustGate.evaluate` (`agent/policy/trust_gate.py`), passing the current URL and the model's
   rationale, then `apply_permission_mode`. A DENY anywhere outranks a CONFIRM. Then the file
   guard (`agent/policy/file_guard.py`).
6. **Execute.** `_execute_action` runs the action through the unified adapter into
   `NativeBrowserExecutor.execute`, which does `page.mouse.click(x, y)`. The browser executor has
   no visual servo. A failed action is not retried: the backend reports it to the model as the
   tool result.
7. **Verify.** `OwnDoneVerifier.verify` (`agent/policy/thin.py`) returns SUCCESS for an executed
   action and for the model's own "done" (unchecked; graders decide), UNCERTAIN for a failed
   action, and FAILURE when the model gave up.
8. **Recover.** `ThinRecovery` (`agent/policy/thin.py`) advances, or stops on the model's own done or after 3 replies in a row with words only and no action (KAN-204).
9. **Persist.** The step log, progress trace and run state are written (see
   [Persistence](#persistence)).

On the desktop the same flow uses `DesktopExecutor.capture` (`executor/desktop.py`): a
burst of the foreground monitor (three grabs 100 ms apart, `visual_velocity` from pixel change,
one re-capture if velocity is above 0.02) at native resolution. Capture defaults to `mss`.
On Windows, `OPERON_CAPTURE_BACKEND=dxgi` (optional `fastcapture` extra) uses DXGI Desktop
Duplication for that burst and the settle signature; any failure falls back to `mss`. The
visual servo, region grabs, click-text OCR, live view and screen recorder stay on `mss`
(`executor/screen_grab.py`, KAN-91). The monitor's origin is stamped
on the perception (`_with_capture_origin`) and added to the action (`_apply_monitor_origin`) so
clicks land on secondary monitors. Every click variant goes through `_click_preamble`: a
monitor-bounds check and the visual servo `_region_has_content` (pixel variance in a 50 px
radius against a threshold calibrated at init by `_calibrate_servo_threshold`). A blank region
fails the click with `EXECUTION_TARGET_NOT_FOUND`. Input is `pyautogui`.

## Runtime Modes

### Browser

Default backend: `BrowserComputerUseBackend` using `GeminiComputerUseHttpClient`
(`computer_use`, `gemini-3.5-flash-lite`). Gemini is the default model; other models (Claude, OpenAI, open-weight) are selectable
with `OPERON_BROWSER_BACKEND=model` and a profile from the model registry.

Executor: `NativeBrowserExecutor`.

### Desktop

Default backend: the Gemini computer-use desktop backend (`desktop_computer_use.py`,
`OPERON_DESKTOP_BACKEND=computer_use`, `gemini-3.5-flash-lite`), which adds a `launch_app` function.

Executor: `DesktopExecutor` on Windows, `LinuxDesktopExecutor` on an X11 Linux desktop.
The machine comes from an environment provider (`OPERON_ENVIRONMENT`, default `live`;
see [environments.md](environments.md)): `live`, `windows-sandbox`, `linux-container`,
`osworld`, `waa`, `dockur-windows`, `azure-vm`. The loop only sees the executor.

### The harness

There is one harness, thin (KAN-183 removed the rule-based Full harness, the `json` backends and
`OPERON_HARNESS_PROFILE`; `OPERON_BROWSER_BACKEND=json` now fails startup). The layers are wired
in `api/runtime/loops.py:_loop_layers` for every backend (Gemini `computer_use` and `model`).

| Layer | What it does |
|---|---|
| Policy | `ThinPolicy`: the backend's decision unchanged |
| Verifier | `OwnDoneVerifier`: failures go back to the model as tool results; the model's "done" ends the run, unchecked |
| Recovery | `ThinRecovery`: hand back to the model, or stop on its own done or after 3 word-only replies in a row |
| Loop | No retries, no redundant-action blocking, no grounder refinement |

The trust gate, file guard, coordinate-thrash pause, step budget, word-only stop and the pause after repeated cut-off replies stay. Advisory text (task
note, secret names, change note) is allowed because it changes what the model sees, not its
action.

**A yes is tied to the screen (KAN-538).** A trust or confidence question, the model's own confirmation while its
backend holds calls, or a page dialog (not one a tool call raised, which is never replayed), about an action on the screen (pointer and keyboard actions, uploads, `act_on_controls`) keeps the
screenshot, a digest of the page address and, on Windows, the window in front. After a yes and just before the action
runs, the loop takes one extra screenshot and compares all of them (`agent/perception/approved_screen.py`). One text
caret does not count. A clock counts as unchanged only when both pictures read as a time (`perception/digits.py`) that
moved on by the time that passed between them; a jump between two multiples of five minutes counts as a booked slot. An
animation counts as unchanged only when it does not look like text (a ring, or solid blobs), so a count-up counts. A
change, or a screen that cannot be compared (also: no saved screen, or an address or window known on one side only),
asks again with the new picture; after two repeats the run pauses with nothing to approve. The loop never moves or
retries the action.

**Page dialogs (KAN-172).** A JavaScript `alert` is accepted and its text kept. A `confirm`,
`prompt` or `beforeunload` dialog is a question for the person, so the browser executor cancels
it and records it; after the action the loop gives the model an advisory hint and pauses the run
(`WAITING_FOR_USER`, the text names the dialog's message) the way a trust-gate confirmation does.
A batch stops at the child that raised it, and an atomic type does not type after a cancelled focus click, so the replay is exact. Resuming accepts that very dialog once (a different dialog is cancelled and asked about again) and replays the held action, from the call that raised the dialog on (the backend's held calls, the same
path a gate approval takes). A tool call that raised it is never replayed, since it may already have run: the model gets its result and checks (KAN-446). A correction declines the dialog and tells the model so. In `auto`
permission mode (or with the trust gate off, unless the mode is `ask`) the dialog is accepted and the run never pauses, except that with `OPERON_INTENT_CHECK` on and the trust gate on, `auto` mode pauses on a dialog like `ask` mode.
Dialogs the person raises while driving (takeover, or input sent through the live view) are accepted: they answer them. A resume during a takeover is refused (HTTP 409, a WebSocket error); only hand-back ends it, and the agent never acts with that rule on. When a batch stopped at action i, the backend tells the model that the first i actions ran (per call for Claude, with a count elsewhere), so it does not redo them. Known limit: a `type` whose dialog fires after the text was typed (for example on Enter) is replayed whole and types the text again; the focus-click case is exact. A popup that closes itself hands the session back to its opener, or the newest open page.

### Observable Browser Mode

`RunTaskRequest.mode` accepts `batch` or `observable`. Observable browser mode uses `BrowserManager` to attach to Chrome over CDP, publish JPEG frames through `/ws/stream`, and accept `inject_input` control messages. The live view shows the run's current page or nothing: after a tab switch it leaves the old page at once and looks for the new one in the background, and while it is not on the run's page, input is refused with a plain message (an `inject_input` error reply, or HTTP 400 from `/input`) instead of being sent somewhere the person cannot see (KAN-601). The stream shows and steers the run on screen only: while the shared browser's page belongs to another run, its frames are held back, the viewer gets the run's own screenshots, and left clicks, keys and scrolls go to that run's page; a desktop run takes input over HTTP only (KAN-614). A run that goes on again (approved, resumed, handed back), or the only one still going when the run on screen ends, gets the screen back with a `run_on_screen` event, and `pause`, `resume` and `override` must name the run on screen by `run_id` (KAN-490).

### One front door (KAN-200)

Every task gets in through `operon.api.frontdoor.begin_run`: `POST /app/api/runs` and `operon run`
(which calls `start_task` in this process, or the API with `--request`) go through it, and so do the two
older routes `POST /run-task` and `POST /desktop/run-task`, which are thin wrappers kept because clients and
the live benchmark call them. The older routes keep their old run-end behaviour: apps a desktop run opened stay open until `/desktop/cleanup`. So the parallel-slot limit, failed-start handling and start announcements apply
to all of them. `tests/test_invariants.py::test_no_code_starts_an_agent_run_around_the_front_door` fails when
code outside a short allowlist (the front door, the loop builders, and the offline eval harness and replay)
calls `start_run` or builds an `AgentLoop`. Dashboards only read results. A second desktop task is refused while
another has not ended (KAN-645); `/desktop/run-task` alone still starts beside a waiting run, and their steps take turns.

## API Routes

The active HTTP routes are registered from `src/operon/api/routes/`.

```text
POST /run-task
POST /step
POST /resume
POST /stop
POST /run/{run_id}/stop
POST /run/{run_id}/pause
GET  /run/{run_id}
POST /cleanup
GET  /health

POST /desktop/run-task
POST /desktop/step
POST /desktop/resume
POST /desktop/cleanup
GET  /desktop/run/{run_id}

GET  /observer/api/runs
GET  /observer/api/run/{run_id}
GET  /observer/api/artifact
GET  /observer/api/usage
GET  /observer/api/export/{run_id}
GET  /observer/api/live-browser/{run_id}

WS   /ws/stream
```

The front door routes (`routes/frontdoor.py`, prefix `/app/api`, see `docs/api.md`) sit on one
service (`api/frontdoor.py`) that `operon run` shares, so both behave the same:

```text
POST /app/api/runs
GET  /app/api/runs
GET  /app/api/runs/{run_id}
GET  /app/api/runs/{run_id}/report
GET  /app/api/runs/{run_id}/steps/{step}/screenshot
GET  /app/api/defaults
GET  /app/api/task-files
GET  /app/api/folders
POST /app/api/runs/{run_id}/approve
POST /app/api/runs/{run_id}/decline
POST /app/api/runs/{run_id}/message
POST /app/api/runs/{run_id}/answer
POST /app/api/runs/{run_id}/end
POST /app/api/runs/{run_id}/pause
POST /app/api/runs/{run_id}/takeover
POST /app/api/runs/{run_id}/handback
POST /app/api/runs/{run_id}/stop
POST /app/api/runs/{run_id}/input
POST /app/api/runs/{run_id}/resume-interrupted
GET  /app/api/interrupted
POST /app/api/stream-token
GET  /app/api/schedules   POST /app/api/schedules   DELETE /app/api/schedules/{id}   (KAN-556, started by `api/scheduler.py`)
```

The browser and desktop routes also have `POST /run/{run_id}/resume-interrupted` and
`POST /desktop/run/{run_id}/resume-interrupted`, `POST /desktop/stop` and
`POST /desktop/run/{run_id}/stop`; the observer routes add `GET /observer/api/settings`.
Auth is an `X-API-Key` header, from `API_KEYS` or a key generated in `.var/api-key`.

The Run room page is served by `routes/runroom.py` without an API key (its API calls need one): `GET /app`,
`GET /app/runs/{run_id}`, `GET /app/runs/{run_id}/compare[/{other_id}]` and `GET /app/static/{name}`. There are no active `/benchmark/*`, `/command-center`,
`/console` or `/dashboard` routes.
The page's Replay button plays a run's steps and their pictures from the step feed; a step whose picture is
private or deleted shows a note and no picture (KAN-567).

## Policy Layer

`ThinPolicy` passes the backend's decision through. There is no rule engine and no post-model
guard (KAN-183 removed `PolicyCoordinator`, `PolicyRuleEngine`, site adapters and the
premature-stop guard). Benchmark-specific behavior must not be hardcoded into core policy.

## Verification

`OwnDoneVerifier` (`VerifierService` is the interface) returns one of the six states
(`models/verification.py`); only three are emitted now:

| Status | Produced by | Loop handling |
|---|---|---|
| SUCCESS | An executed action, or the model's own "done" (unchecked) | Advance; a "done" ends the run SUCCEEDED |
| FAILURE | The model gave up (`Model gave up: ...`) | The run stops as not done |
| UNCERTAIN | A failed action, reported to the model as its tool result | Advance; the model chooses the next step |
| PENDING, STABLE_WAIT, PROGRESSING_STABLE | Nothing: no longer emitted, the values are kept so old reports and recordings load | The loop no longer handles them; values kept so old reports load |

No second model judges a "done". The benchmark graders (app state, request logs) decide success.

## Planner model (`OPERON_SUBTASK_PLANNER`, off)

A Claude model (`OPERON_SUBTASK_PLANNER_MODEL`, default `claude-haiku-5-5`) sits over the acting model
(KAN-396, `agent/subtask_planner.py`). It sees the task, its plan, the acting model's reports, a progress
summary, the person's later instructions and decisions, and the latest screenshot, and gives one subtask at a
time. The subtask is a note the acting model gets with every model turn; its action is never replaced, retried
or edited. It is asked at the start, when the acting model says done, gives up or replies in words only, after a
person's correction, message or decision, after 10 steps on one subtask, after two failed actions in a row, and
after a restart. A done or give-up about a subtask does not end the run unless the planner agrees. While it is
in charge the Run room shows its subtasks as the plan, the acting model is not asked for a plan of its own
(`OPERON_RUNNING_PLAN`), and the trust gate and intent check also read the current
subtask (it can only make the trust gate ask; the intent check reads it as the agent's own words). At most 40
calls a run; after 3 failures in a row, or when a 41st call is due, the planner is dropped and the acting model
finishes the whole task alone. It needs `ANTHROPIC_API_KEY` and takes Claude models only; a run
is refused before it is created otherwise. Each call is billed and counted in the run's cost.

## Recovery

`ThinRecovery` (`src/operon/agent/policy/thin.py`) is the only recovery manager: it advances after
every step and stops only on the model's own "done", or when the model has replied with words only and no action 3 times in a row (`model_only_talked`, KAN-204; the run ends FAILED with the model's last words as the reason). The earlier retry ladder (retry, new tactic,
context reset, session reset) was removed (KAN-183); the `RecoveryManager` interface and the
`CONTEXT_RESET` and `SESSION_RESET` strategies remain. ThinRecovery never chooses them.

**Integrity guard.** `validate_benchmark_integrity()` prevents recovery from claiming
terminal success unless verification actually returned `SUCCESS`, and prevents
`ADVANCE` when the verifier set a stop boundary without success. ThinRecovery returns
only `STOP` or `ADVANCE`. The loop still applies `CONTEXT_RESET` and `SESSION_RESET`
when a recovery decision names them (tests inject those strategies), and each executor
implements its own context/session reset semantics.

## Upload Action Paths

Two browser upload actions exist, both on `NativeBrowserExecutor`:

| Action | Mechanism | Headless-safe |
|---|---|---|
| `upload_file` | Playwright file-chooser interception (sets the file directly, bypassing the OS picker) | Yes |
| `upload_file_native` | Clicks the visual target, then drives the native OS picker via `os_picker_macro.py` (type path, Enter); the run's own browser's file window only, only while it is in front, Windows only | No (headed only) |

`upload_file_native` is a browser action; the OS picker macro uses desktop input
primitives internally to drive the native file dialog. Failure signals include
`PICKER_NOT_DETECTED`, `FILE_NOT_REFLECTED`, and `EXECUTION_ERROR` (which covers the
headed-mode requirement).
When an upload fails after its control was clicked, the result says so, and the done check counts
that click.

## Tool Actions

With `OPERON_TOOLS` (`on` by default since 2026-11-14, shell opt-in with `all`; [RFC 0002](rfcs/0002-tool-action-channel.md)), the Gemini
computer-use model may call `read_file`, `list_dir`, `write_file`, `http_get` and (with `all`)
`run_shell` next to its screen actions. A call becomes an `ActionType.TOOL` action, passes the same
gates as any action (trust gate, file guard), and `ToolExecutor` (`executor/tools.py`) runs it in
front of the environment's executor; the output goes back to the model as the answer to its call.
Perception does not change: the screen stays the only thing the model sees on its own.
Only the Gemini computer-use backends declare these tools (`api/runtime/loops.py:_with_tools`);
a registry-model backend does not get them.
With `OPERON_STRUCTURE=on` (off by default, KAN-270) the same channel also carries `read_controls` and
`act_on_controls`, which work only on an executor that has a structure backend (browser, Windows UIA,
Linux AT-SPI, OSWorld Linux guest). `OPERON_STRUCTURE_READ=on` carries `read_controls`
alone (KAN-562). Guest machines without a backend answer that structure is not
available. The `waa` environment refuses to start while tools or structure are on. See
[structure-tools.md](structure-tools.md). Channel counts (KAN-274) record whether each step went
by code, structure or pixels (`agent/channels.py`).

## Runtime and State

- **Process state.** `OperonRuntime` (`core/runtime.py`, `current_runtime()`) holds
  `browser_loop`, `desktop_loop`, `run_loops` (parallel runs), the `run_slots` semaphore,
  `desktop_provider`, operator `ControlSettings` (confidence threshold),
  live-stream state, and `runs: OrderedDict[str, RunContext]`. Do not add module-level globals;
  tests patch `current_runtime()` fields.
- **Per-run state.** `RunContext` holds `started_at`, `finished_at`, `override_hint`,
  `decisions`, `person_notes`, `person_instructions`, `auto_run_task`, `created_here`, `trust_approved` and `perception_skipped`.
- **Loops.** Built lazily in `api/runtime/loops.py` (`get_agent_loop`, `get_desktop_agent_loop`).
  With `OPERON_PARALLEL_RUNS` > 1, each **batch** browser run gets a `ParallelRunLoop` with its
  own executor and a slot (`start_parallel_browser_run`); a full semaphore raises `RunSlotsFull`,
  answered as HTTP 429 with `Retry-After: 5`. Observable and desktop runs share one loop and
  take turns.
- **Settings.** `get_settings()` (`core/settings.py`, KAN-157) returns one typed `Settings`
  parsed from the environment and re-parsed only when a watched variable changes. Read fields
  there, never `os.getenv`. The settings in effect are saved per run as `settings.json`.
- **Run store.** `FileBackedRunStore` (`store/run_store.py`), with its root from
  `core/paths.py`. Writes go through a background writer (`store/background_writer.py`).
- **Recovered errors.** Every broad `except` in the loop goes through `AgentLoop._recovered()`,
  which logs with a traceback and counts per site (`recovered_errors`, KAN-158); the counts are
  merged into `state.json` after each step. `OPERON_STRICT_ERRORS` (on in tests, off otherwise)
  re-raises the bug exceptions instead.
- **Resumability.** Steps are separate calls, so a paused run (WAITING_FOR_USER) resumes with
  `resume_run`. With `OPERON_CHECKPOINTS` on (the default), API startup calls `mark_interrupted_runs`
  (`store/checkpoints.py`), which flags in-flight runs whose owner process is dead (pid plus
  creation time, `store/owner.py`) as WAITING_FOR_USER with `stop_reason=interrupted`. Nothing
  resumes on its own; `resume_interrupted` continues one from the current screen
  (`POST /run/{id}/resume-interrupted`, `operon resume <id>`, `operon runs --interrupted`).

## Persistence

Run data is file-backed, under `.var/runs/` in a source checkout and `~/.operon/runs/` when
installed with pip (`OPERON_RUNTIME_ROOT`, `OPERON_RUNS_ROOT`):

```text
.var/runs/<run_id>/
  state.json             AgentState snapshot (histories trimmed; the full history is in run.jsonl)
  run.jsonl              one StepLog per step, plus pre-step failure rows
  settings.json          effective settings at start, secrets left out; operon_version, code_commit, code_modified, prompt_fingerprint
  host.json              os, home, cwd (the replay contract)
  displays.json          Windows only: DPI awareness and per-monitor scale
  owner.json             pid, process creation time, host of the owning process
  efficiency.json        step-efficiency score at the end of the run
  trust_gate_urls.jsonl  URLs the gate judged (only with a domain allowlist, or when typing a stored secret)
  step_N/
    before.png  after.png
    computer_use_prompt.txt  computer_use_raw.json  computer_use_parsed.json
    computer_use_answers.json  computer_use_usage.json
    execution_trace.json  progress_trace.json  step_timing.json
    subtask_planner_<call>.json, _prompt.txt, _raw.txt, _usage.json
                     (when OPERON_SUBTASK_PLANNER asked the planner model at this step)
    lesson.json, lesson_prompt.txt, lesson_raw.txt, lesson_usage.json
                     (when OPERON_LESSONS asked for a lesson after the run failed; in the last step's folder)
    intent_check.json, intent_check_prompt.txt, intent_check_raw.txt, intent_check_usage.json
                     (when OPERON_INTENT_CHECK checked a risky action auto mode let through)
    done_check.json  (when OPERON_DONE_CHECK asked for an independent check of a done)
    done_proof.json  (when OPERON_DONE_PROOF checked a done against the run log)
                     cited_by says where the cited steps came from: "field" (a typed proof_steps list on a model adapter
                     done, read first) or "prose" (the parser of the closing message; Claude, Gemini and OpenAI native
                     finish with text and have no done tool, so they always use it)
```

Memory is stored under the runs folder, in `.var/runs/memory/memory.jsonl`. The loop writes it but does not read it
back into a run.

Lessons (KAN-572, `OPERON_LESSONS`, off by default) are one Markdown file each in `.var/runs/memory/lessons/`, masked,
and tagged with the site (the page's host, or `desktop`), the last page type and the task type. Today no backend reports
a page type, so that tag is always `unknown` and matching is by site and task type; the task type is `generic_task`
unless the caller sets a benchmark. In practice a browser run gets the lessons for its host. A desktop run must also
share a word with the lesson's task; the words left out are an English list, so this match is looser in other languages.

After a run fails, one text call writes a lesson; a run that ends at its step limit does too. A run that matches gets at
most three as notes, never as instructions, and lists them in `lessons_used.json`; success adds 1 to each score, a
failure takes 1 away. No lesson is written and no score changes when a run ends at a cost or time limit, on an API or
environment error, because perception failed or the provider blocked it, in a crash, or cancelled. A lesson at -2 or not
touched for 30 days is deleted, and at most 100 are kept.

Browser session videos are written under `.var/browser-artifacts/` by default. Desktop artifacts use `.var/desktop-artifacts/`. Set `OPERON_RUNTIME_ROOT`, `OPERON_RUNS_ROOT`, `OPERON_BROWSER_ARTIFACTS_ROOT`, or `OPERON_DESKTOP_ARTIFACTS_ROOT` to override these locations. Screenshots capture the whole screen, so review a run folder before sharing it.

Retention (KAN-552). The server sweeps at startup and once a day: screenshots and recordings older than
`OPERON_SCREENSHOTS_RETAIN_DAYS` (7) go, and run folders older than `OPERON_RUNS_RETAIN_DAYS` (14) go whole.
A local `operon run` (not `--request`) sweeps before it starts, but never removes a run folder, and deletes private
screens only of runs that ended. In a run folder only the top level and the `step_N` folders are swept.
A step that typed a saved secret, typed into a password or card field (marked by an empty
`step_N/private_screen` file) or typed a card number is hidden from every view and export. When its run ends,
those screenshots (and the next step's non-after ones) and the run's recordings are deleted from disk.
A paused or interrupted run can be resumed, so it keeps them (hidden) until they expire. A screen hidden only
because a saved decision could not be masked is not deleted early.

## Observability

See [Logging and diagnostics](logging.md) for the logging layers, data locations,
retention behavior, and review findings.

- **Per-step artifacts** are listed under [Persistence](#persistence), including the model's
  input and output per step. Usage is aggregated by `GET /observer/api/usage`; a run is exported
  as a zip by `GET /observer/api/export/{run_id}` (`api/observer.py`).
- **Trace.** `OPERON_TRACE=1` prints `[TRACE]` stage lines from `loop.py:_trace`.
- **Recovered errors.** `recovered_errors` in `state.json` shows how many times each broad
  `except` site swallowed an error (see [Runtime and State](#runtime-and-state)).
- **Efficiency** (`agent/efficiency.py`, KAN-85, measurement only): `total_steps`,
  `model_calls`, `actions_per_model_call`, `wall_seconds`, `seconds_per_step`, `wasted_steps` and
  `wasted_ratio`, with `wasted_blocked`, `wasted_failed`, `wasted_repeat`, `wasted_noop_wait` and `wasted_revisit` counts; saved to
  `efficiency.json` and the run state.
- **Live view.** Observable browser frames go over `/ws/stream` (short-lived tokens from
  `POST /app/api/stream-token`); Linux desktop and guest executors stream through
  `LiveViewMixin` (`executor/live_view.py`).

## Configuration

Core runtime configuration is in `src/operon/api/runtime_config.py`.

Important variables:
- `GOOGLE_API_KEY` / `GEMINI_API_KEY`
- `OPERON_BROWSER_BACKEND`
- `OPERON_BROWSER_MODEL`
- `OPERON_DESKTOP_BACKEND`
- `OPERON_DESKTOP_MODEL`
- `OPERON_TRACE`
- `OPERON_TEST_SAFE_MODE`
- `BROWSER_HEADLESS`
- `BROWSER_WIDTH`
- `BROWSER_HEIGHT`

### Default-off experimental flags

Experimental work ships behind an env flag that defaults to off. Defaults are from
`core/settings.py`, and every flag is in `.env.example`.

| Flag | Default | Effect |
|---|---|---|
| `OPERON_PARALLEL_RUNS` | 1 | Batch browser runs that may step at once, each with its own Chromium |
| `OPERON_SETTLE_DETECT` / `OPERON_SETTLE_MAX_S` | off / 3.0 | Wait for the screen to stop changing instead of a fixed sleep |
| `OPERON_FRESH_LOOK` | off | Fresh screenshot just before a pointer action; skip it when the spot around the target changed; gives up after 3 s and the action runs (KAN-207). `watch` never skips, and records what `on` would have done (KAN-537) |
| `OPERON_CHANGE_NOTE` | off | One text line about what changed while the screen settled |
| `OPERON_UNCHANGED_NOTE` | off | One text line to the model when an input action left the screen exactly as it was (KAN-613) |
| `OPERON_SMART_CAPTURE` | off | Wait for a still screen, send small frames of what moved and a close-up of what changed (KAN-571) |
| `OPERON_RUNNING_PLAN` | off | The model keeps a short plan in its own words; Operon only saves and shows it (KAN-388) |
| `OPERON_BROWSER_PROFILE` | on | Browser runs share one persistent profile of Operon's own (KAN-406, KAN-573) |
| `OPERON_BROWSER_ALLOW_PRIVATE` | off | Let Operon's browser open local and private addresses; cloud-metadata addresses stay refused (KAN-356) |
| `OPERON_LOOP_FLAG` | off | Record a loop the progress tracker finds (run state, `efficiency.json`, report, observer) and give the model one advisory note; never stops or changes its action (KAN-85) |
| `OPERON_FOCUS_GUARD` | off | Skip the first action after a capture if focus was stolen (Windows) |
| `OPERON_DPI_AWARE` | off | Per-monitor-v2 DPI awareness before `pyautogui` loads (Windows) |
| `OPERON_CAPTURE_BACKEND` | `mss` | Windows: `dxgi` uses GPU Desktop Duplication for the burst screenshot and settle signature; falls back to `mss` (KAN-91) |
| `OPERON_BATCH_HINT` | off | One line telling Gemini and Claude they may send several certain actions in one reply (KAN-85) |
| `OPERON_GIVE_UP_LINE` | off | One line telling the native Claude and GPT computer-use models how to give up in words; such a reply ends the run even before any action (KAN-524) |
| `OPERON_EXACT_TASK` | off | One line in the model's instructions: do exactly what the task asks, nothing more (KAN-671) |
| `OPERON_ASK_USER` | off | The model may ask the person a question (`ask_user`); the run pauses (`waiting.kind` `question`) and the answer, never an approval, goes to the model (KAN-575) |
| `OPERON_WAIT_BEFORE_GIVING_UP` | off | A give-up waits up to 15 minutes for the person before the run ends (`waiting.kind` `gave_up`); the model's decision is not changed (KAN-634) |
| `OPERON_KEEP_SCREENSHOTS` | 0 (keep all) | Send the model only its most recent screenshots (KAN-85) |
| `OPERON_SHORT_CONTEXT` | off | Send the model the task, a short record of older turns and only the latest turns whole (KAN-395) |
| `OPERON_TASK_FILES` | off | Upload files to a task, or let it work in one folder; the file tools read them, PDFs as text (KAN-397) |
| `OPERON_STRUCTURE` | off | `read_controls` and `act_on_controls` on the Gemini computer-use backends (KAN-270) |
| `OPERON_STRUCTURE_READ` | off | `read_controls` alone, with no acting by name (KAN-562) |
| `OPERON_SUBTASK_PLANNER` / `OPERON_SUBTASK_PLANNER_MODEL` | off / `claude-haiku-5-5` | A Claude planner model gives the acting model one subtask at a time (see "Planner model") |
| `OPERON_DONE_PROOF` | off | A free check of the model's done against the run log (claimed actions, cited steps): an unproven done is a note, at most 2 per run; cited steps are read from a typed `proof_steps` list when the done call has one (model adapter), else parsed from the text |
| `OPERON_INTENT_CHECK` / `OPERON_INTENT_CHECK_MODEL` | off / `gemini-3.5-flash-lite` | One check of a risky action that auto mode let through, against the task text; a "no" or an error pauses and asks the person |
| `OPERON_LESSONS` / `OPERON_LESSON_MODEL` | off / `gemini-3.5-flash-lite` | A failed run leaves a short masked lesson; later runs that match are sent up to three as notes (KAN-572) |
| `OPERON_DONE_CHECK` / `OPERON_DONE_CHECK_MODEL` | off / `gemini-3.5-flash-lite` | One independent check of the model's done: a rejection is a hint, at most 2 checks per run |
| `OPERON_CHECKPOINTS` | on | Mark interrupted runs at startup; resume on request |
| `OPERON_SECRETS` | off | Secrets vault placeholders |
| `OPERON_AUTO_CONFIRM` | off | `operon run` answers the model's own confirmation (at most 10 per run) |
| `OPERON_CLICK_TEXT` | off | The trust gate reads the text under a click with OCR (needs the `ocr` extra) |
| `OPERON_CLAUDE_ZOOM` | off | Lets Claude ask for a zoomed crop of the current screenshot |
| `OPERON_*_BACKEND=model` with `OPERON_MODEL_PROFILE` | off | Registry models (Claude, OpenAI, open-weight) |

Defaults that are **on**: `OPERON_TRUST_GATE`, `OPERON_TRUST_CATEGORIES` (named risks such as payment, send and
delete need approval; off on a benchmark run, KAN-551), `OPERON_TOOLS=on` (no `run_shell`),
`OPERON_ZOOM=dense`, `OPERON_BROWSER_PROFILE`, `OPERON_SCREENSHOTS_RETAIN_DAYS=7` (`-1` off: screenshots and
recordings are kept that many days; text logs follow `OPERON_RUNS_RETAIN_DAYS`, 14; KAN-552).
`OPERON_STRUCTURE` and `OPERON_STRUCTURE_READ` stay off.

## Invariants

- Policy and perception stay vision-first, and structure never enters them whether the flag is on or off; the model picks between code, structure and pixels, pixels are the fallback, and every channel passes the same gates (RFC 0004).
- The thin harness never replaces, retries or resets the model's action (KAN-183).
- TYPE remains atomic at the executor level.
- Desktop clicks (`DesktopExecutor`, `LinuxDesktopExecutor`) use visual servo checks before input injection; the browser executor has none, and OSWorld runs its own fixed-threshold check (`environments/osworld.py`).
- One executor serves one run's step at a time (`AgentLoop._executor_lock`). With `OPERON_PARALLEL_RUNS` > 1 each batch browser run gets its own loop and executor (`api/runtime/loops.py`), so the lock is per executor and runs overlap; observable-mode and desktop runs share one executor and take turns (one CDP port, one real screen).
- Benchmark-specific behavior must not be hardcoded into core policy rules.

## Testing Layers

| Layer | Where | Cost and gate |
|---|---|---|
| Offline unit and integration suite | `tests/` (`pytest tests -q`, fake `GEMINI_API_KEY`) | Free; CI on Ubuntu with `--cov-fail-under=80`, and on Windows (`.github/workflows/ci.yml`), plus ruff and mypy jobs |
| Static invariants | `tests/test_invariants.py`, `tests/test_env_example_contract.py` | Free; part of the suite |
| Scripted evals | `python -m evals` (`evals/harness.py`, `evals/scenarios.py`): the real loop with a scripted model and world | Free; CI job "Scripted evals" on every PR |
| Replay recordings | `evals/replay.py`, `evals/recordings/*.json`, `tests/evals/test_replay.py` | Free; thin-harness runs only; checks the action sequence |
| Real Chromium | `tests/browser/test_real_browser*.py`, marker `browser_e2e` | Free; needs Playwright's Chromium; CI job "Browser end to end (Chromium)" on every PR |
| Browser end to end | `tests/browser_e2e/`, marker `browser_e2e` | Free; needs Playwright's Chromium; CI job "Browser end to end (Chromium)" on every PR |
| Run room tasks | `tests/browser_e2e/test_run_room_tasks.py`: nine tasks done in the Run room like a person, scripted model; report by `tests/run_room_report.py` (KAN-603) | Free; CI jobs "Run room tasks (Linux, Windows)" and "Run room tasks report" on every PR, not required yet |
| Linux desktop container e2e | `tests/desktop_e2e/`, marker `desktop_container` | Free; needs Docker; CI job "Desktop (Linux container)" on every PR |
| Windows runner e2e | `tests/desktop_e2e_windows_runner/`, marker `windows_runner` | Free; needs a real Windows desktop; CI job "Desktop (Windows runner)" on every PR (KAN-285) |
| Live server tests | marker `live_server`: `tests/integration/test_e2e_quick_tasks.py`, `test_bug_fixes_verification.py` | Free; need only a local API on :8080, no model call; CI job "Live server tests" starts it on every PR (KAN-286); deselected by `addopts` |
| Live Run room tasks | `evals/run_room_live.py`, workflow `run-room-live.yml` (a hosted runner) | Real model credits, started by hand after Vickey's OK and Approve, capped at $0.50 (one very long answer could pass it slightly, and several timed-out Claude or Gemini calls in one turn are bounded only by the 5-minute limit and charged a flat $0.07); the nine Run room tasks with Gemini, claude-haiku-5-5 and gpt-6-luna; a UI test, never a public score (KAN-603). `dry-run` plays all 27 turns against a local stand-in for $0 |
| Sanity tasks check | `python -m evals.sanity_free` (`evals/sanity_free.py`) | Free; the ten desktop tasks need KVM and Docker, the five browser tasks run through the app (`--through app`, Chromium only); workflow "Check the sanity tasks with scripted answers (free)" (KAN-526, KAN-605) |
| Sanity test | `evals/sanity.py`, workflow `sanity.yml` (on the Google Cloud VM, shared `osworld-vm-start.yml` and `osworld-vm-stop.yml`) | Real model credits and VM time, started by hand after Vickey's OK; 15 tasks of our own (documents, web, spreadsheets, files, judgment; easy, medium, hard), the one exception to public benchmarks only (Vickey, 2026-12-24, KAN-526; 2026-12-27, KAN-605); the five easy ones are the stop sign; never a public score |
| WebArena site check | `python -m evals.webarena_free --checker-python PY` (`evals/webarena_free.py`) | Free; needs Docker and Playwright's Chromium; workflow "Check WebArena on the real site (free)" (KAN-496) |
| VPI-Bench site check | `python -m evals.vpi_bench_free` (`evals/vpi_bench_free.py`; the benchmark is `evals/vpi_bench.py`, pages `vpi_bench_pages.py`, our own score) | Free; needs Docker; workflow "Check VPI-Bench on the real desktop (free)" (KAN-484) |
| Paid benchmarks | `evals/osworld.py`, `osworld_full.py` (the full list, in parts, KAN-524), `osworld_v2.py` (by hand only, KAN-497), `mind2web.py`, `webarena.py`, `vpi_bench.py` (our own score), `webgames.py`, `grounding.py`, `waa.py` (with `scripts/waa-vm/waa.sh`), shared code in `bench_runner.py`; workflows `benchmark.yml`, `osworld-bench.yml`, `osworld-v2-bench.yml`, `waa-bench.yml`, `osworld-full-bench.yml` (all four OSWorld-VM ones share `osworld-vm-start.yml` and `osworld-vm-stop.yml`, as the sanity test does), `mind2web.yml`, `webarena.yml`, `webgames.yml`, `vpi-bench.yml`, `grounding.yml` (KAN-184: public benchmarks only; `live_bench.py`, `live_desktop_bench.py`, `live_hybrid_bench.py` are local only until the cleanup PR) | Real model credits; run only on request |

On pull requests, Ubuntu runs the full offline suite with the 80% coverage floor.
Windows repeats the runtime tests. It omits `tests/ci/` and `tests/evals/` on PRs, so
Windows-only tooling regressions may first surface on the next full run. CI runs nothing on macOS, so a
Mac-only bug is not caught there. Every other job except "Nightly report" runs
on PRs, browser and desktop end to end, live server tests and scripted evals included; Terraform may skip steps (below).
On a docs-only PR (`tests/docs_only.sh`) the Windows, desktop, browser and Run room jobs start, skip their steps and
pass (KAN-669); Linux tests still run in full, and a doc problem only Windows would show first appears on main's run.
Both jobs print the ten slowest pytest durations. Windows real input still runs separately.
Pushes to main, nightly runs and manual dispatches also run the full Windows suite. The PR's own run is the
pre-merge E2E evidence, so there is no need to dispatch CI on a PR branch. The dashboard Node tests are part of
Scripted evals.

Chromium and Linux desktop E2E each use two pytest workers on one runner. Each browser worker
owns its fixture server, and all five repetitions of a reliability scenario run together. Linux desktop
workers each start a separate XFCE container from the same image and keep tests grouped by file.
Windows desktop and live-server tests remain serial.

Terraform still reports a required check on every PR. It skips the expensive steps only when the
merge tree matches the base for the infrastructure inputs; its workflow file (`ci.yml`) counts as an
input. An unavailable diff runs the check. Pushes, scheduled runs and dispatches always run it.
npm audit and pip-audit run on every PR, because their results also depend on the advisory database,
not only on our files.

The gate reuses queued, active or successful full CI for the same branch and commit. When it updates a PR
branch, the pull request runs on the new head stop at `action_required`, so it dispatches CI there. It skips
that when the head's own pull request run is queued, running or successful (a person's push). Main pushes and
dispatches supersede one another, while nightly runs stay independent. An explicit manual run remains available for retesting. If a reused
in-progress run on main is later cancelled or fails for infrastructure reasons, the nightly run is
what covers that commit.

The backends take an injected client, so tests script the model: `evals/harness.py` builds a
real `AgentLoop` with `FakeComputerUseClient` (same `generate_turn` and `run_step` shape as the
Gemini client) and a `FakeExecutor` over a scripted
world. `addopts` in `pyproject.toml` deselects `live_server`, `desktop_container`,
`windows_runner` and `browser_e2e`.

## Known Limitations

- `PENDING`, `STABLE_WAIT` and `PROGRESSING_STABLE` are no longer handled by the loop; no verifier in
  `src/` returns them. The values are kept so old reports load.
- Parallel runs apply only to batch browser runs; observable and desktop runs share one
  executor and take turns.
- Open-weight profiles need an external OpenAI-compatible server; Operon ships no local model
  runtime.
- The browser executor has no visual servo; OSWorld uses a fixed threshold, not calibration.
- Desktop capture defaults to `mss`. Optional Windows DXGI (`OPERON_CAPTURE_BACKEND=dxgi`) covers
  only the burst screenshot and settle signature, only GPU 0, and only when the output rect matches
  the monitor exactly; otherwise `mss` is used. Servo, OCR, live view and the recorder stay on `mss`.
- File, HTTP and structure tools are declared only on the Gemini computer-use backends.
- Structure tools stay off unless `OPERON_STRUCTURE=on` or `OPERON_STRUCTURE_READ=on`. Guest machines without a structure backend
  cannot act by id. `waa` refuses to start while tools or structure are on.
- Windows Sandbox: one sandbox at a time; if it closes before the guest is ready (a busy or
  low-memory PC) the start is retried once (`WindowsSandboxProvider.start`).
- The focus guard is Windows only (`LinuxDesktopExecutor._focus_guard_platform = False`).
- Secrets are not encrypted at rest outside Windows.
- Replay covers only thin-harness runs (older recordings of removed Full runs are refused) and compares the action sequence, not screens.
- `agent/loop.py` is still one large file.

## Not Present / Intentionally Removed

To prevent re-introduction, the current tree intentionally does **not** include:

- `/benchmark/*`, `/command-center`, `/console` or `/dashboard` routes (the one bundled page is the Run room at `/app`).
- A `src/benchmarks` plugin package or policy-rule plugin registry.
- A `PostRunReflector` that auto-generates reflection records.
- A separate `src/runtime` orchestrator package or a standalone video-verifier module.

Current implementation truth is this document, `README.md`, and `AGENTS.md`.
