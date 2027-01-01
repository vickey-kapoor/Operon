# HTTP API

The API is a FastAPI app (`operon.api.server:app`). Start it with:

```bash
python -m uvicorn operon.api.server:app --host 127.0.0.1 --port 8080
```

Every HTTP route except `/health`, the Run room page files (`/app`, `/app/runs/{run_id}` and its `/compare` pages, `/app/static/...`) and the generated API docs (`/docs`, `/redoc`, `/openapi.json`) needs an `X-API-Key` header, and `/ws/stream` takes the key
as an `x-api-key` subprotocol (never in the URL, which is logged). The key is one of `API_KEYS`,
or, when that is unset, the one the server generates on first start: `~/.operon/api-key` when
Operon is installed with pip, `.var/api-key` in a source checkout (see `OPERON_RUNTIME_ROOT`):

```bash
curl -H "X-API-Key: $(cat ~/.operon/api-key)" http://127.0.0.1:8080/run-task ...
```

Any `Host` other than loopback or `OPERON_ALLOWED_HOSTS` gets 400, which blocks DNS rebinding.
`OPERON_ALLOW_UNAUTHENTICATED=true` turns authentication off, which is only safe on a throwaway
machine. See [configuration.md](configuration.md).

With `OPERON_REMOTE` on, the server also listens on a second loopback port for a paired phone, with its own
short route list and device keys; none of the routes or keys above work there. See [remote.md](remote.md).

## `operon run` and the run API

Put your Gemini key in `.env` (or in `~/.operon/operon.env`, an optional per-user file).

`operon serve` starts the API and prints its address and where the key is (`API_KEYS`, or the generated key file; the key itself is never printed). It listens on loopback only: a non-loopback `--host` is refused unless you also pass `--allow-remote`. Clients can read the key from a file with `--api-key-file PATH` (`operon run --request`, `runs`, `resume`). Runs are driven through
`/app/api/...`, which needs the API key like every other route:

- **Live view.** Browser runs stream frames over `/ws/stream`; desktop runs stream the screen
  when their executor can, and otherwise each step's screenshot.
- **Approvals.** When the run pauses, its status says why. `approve` runs the paused action
  once. `decline` refuses it, and an optional note tells the model what to do instead. While there is no
  question to answer yet (it is still being written, or an approved start page is opening), `waiting.kind` is
  `asking`: no yes and no note is taken.
  For `approval` and `needs_you`, `waiting.action` (`{do, yes, named}`, masked, display only, absent when nothing is
  known) words the held step; `waiting.reason` stays whole.
- **After a give-up (KAN-634, `OPERON_WAIT_BEFORE_GIVING_UP=on`).** `waiting.kind` is `gave_up`, `waiting.reason` the
  model's own words (empty when it gave none) and `waiting.until` the ISO time the task ends if nobody helps (absent
  when nothing will end it, such as after a restart before it is resumed). `answer` says what to try, `takeover` and
  `handback` work as usual, and `end` with `{"question": "<waiting.question>"}` ends the task as failed, as the give-up
  would have. `approve`, and a `decline` with no note, are refused (409): there is nothing to approve. Taking over ends
  the wait and its time limit.
- **Questions (KAN-575, `OPERON_ASK_USER=on`).** The model may ask you something (a CAPTCHA, a sign-in, an unclear
  choice). `waiting.kind` is `question` and `waiting.reason` is the question. `answer` with
  `{"text": "...", "question": "<waiting.question>"}` (at most 1000 characters) gives the model your words as your
  message; it approves no action. `approve` continues without an answer, and the model is told so. `decline` works
  too: its note is the answer, and with no note the run continues without one. The run's `hitl_message` is the
  question, so older clients show it. The model may offer ready-made answers (KAN-633): `waiting.choices`, 2 to 4
  short texts, absent when it offers none. A choice is answered like typed words (`answer` with its text and
  `waiting.question`) and approves no action. An answer is saved like a message: don't type a password or code there; in the
  Run room press Take over and type it on screen.
- **Follow-up (KAN-554).** After a run has ended (done, failed, stopped or at its step limit), start a task with
  `"follow_up_of": "<run_id>"` to say "now also do this". It is a new run with its own logs, limits and gates; the
  earlier run is only read, so it works after a restart. The model is given a short masked record of what the earlier
  run was asked and did (no tool output, page text or typed text). A browser follow-up without `start_url` opens the
  earlier run's start page. An unknown run is refused (404), and so is one still going or one that ran in the other
  environment (409). Uploaded files and the work folder are not carried over: give them again. In the Run room, type
  into the box under a finished run.
- **Model per task (KAN-625, KAN-626).** `POST /app/api/runs` and `POST /app/api/schedules` (and `/run-task`,
  `/desktop/run-task`) take an optional `model`: a Gemini, Claude or GPT model id from `model_choice` of
  `GET /app/api/defaults`. A run keeps its model until it ends. Without `model` it is the default (always a Gemini
  model), or for a follow-up the earlier run's model. A scheduled task with no model takes the default of the day it
  runs; a paired phone always uses the default.
  - `model_choice` gives, per environment, `default`, `options` and `add_key`; it is null when that environment uses
    another model service. Each option has `id`, `name`, `default`, `input_usd` and `output_usd` (per million tokens
    today), `long` (the higher price of a long request as `above`, `input_usd`, `output_usd`, else null), `company`
    (Google, Anthropic or OpenAI), `available` (that company's key is saved), `screen_only` (Claude and GPT) and
    `add_key` (how to add the missing key, else null). The choice's own `add_key` says it for every company that has
    no key. No key value is ever returned.
  - Refused with 400 before anything starts: a model that is not offered, a model whose company has no key saved, and
    uploaded files or a work folder with a Claude or GPT model (they work from the screen only).
  - `OPERON_WORK_FOLDER` still limits every run, but a Claude or GPT run is not given the folder.
  - A chosen Claude model is never passed on to another model. The planner, the done and intent checks and
    `OPERON_STUCK_MODEL` keep their own models; `OPERON_STUCK_MODEL` does nothing for a Claude or GPT run.
  - Run status and report carry `model` (`id`, `name`, `offered`, and `add_key` when its key is gone), null when not
    recorded. After a restart, a run whose model is no longer offered, or whose key is gone, cannot be resumed (409);
    it can still be stopped.
- **Abilities per task (KAN-639).** `POST /app/api/runs`, `POST /app/api/schedules`, `/run-task` and
  `/desktop/run-task` take an optional `abilities`: `{"<id>": true|false}`, only what the task wants different from
  the server. Without it the server's settings apply. The ids and their current state are in `abilities` of
  `GET /app/api/defaults` (`?model=` and `?permission_mode=` judge them for that model and "Ask me"), per
  environment, each `{id, group, name, says, on, available, why_not, note, costs_extra, locked}`: `on` is the
  server's setting, `available` whether a task can change it (`why_not` says why not). A change that is not available
  is refused (400) before anything starts, as is an unknown id. A task cannot turn off "Double-check risky steps",
  "Look again before clicking" or "Check the right window is open" where the server has it on, cannot turn "Stay signed in" on where it is off, and turns "Run commands" on only with
  the trust gate on and "Ask me" not Never or "Double-check risky steps" on. A desktop task on another machine can
  only switch things off. A task's choice is only what it had different from the server when it was asked: a run
  keeps that through resume and restart, a follow-up and a schedule keep it too and are checked again, and every
  other ability follows the server's settings as they are then. A run or schedule saved with every value and no
  record of what changed keeps only what narrows its power. A scheduled task is judged again each
  time it starts: a switch of its own that then matches the server's setting is not its choice for that run, so a
  later change of that setting holds for the run too. A follow-up that sends none leaves out what it can no longer have (another model, say), except
  "Double-check risky steps" with "Ask me" on Never, which refuses. A schedule with `abilities` is listed with
  `tools_on` and `tools_changed`. A phone and a benchmark take no choice. Run status and report of such a run carry
  `abilities`, the names it had on, and `abilities_changed` (`[{id, name, on}]`), what differed from the server.
- **Scheduled tasks (KAN-556).** `POST /app/api/schedules` saves a task to start later (`repeat` `once`) or every
  week (`weekly`) at `at`, the local time of the computer running Operon (a time with an offset is converted). It
  runs only while Operon is running. An occurrence more than an hour late is marked missed and not run. A
  browser task waits while a run is being stepped. A desktop task also waits while any desktop run has not ended
  (paused and taken over too) or is starting. Every
  scheduled run has a dollar limit (`max_cost_usd`, else `OPERON_MAX_TASK_USD`; with no limit, or a model Operon has no price for, it
  is refused). A
  desktop task on a billed environment is refused, and so is a task or start page holding a password or key: use
  `{{secret:NAME}}`. A browser task whose `start_url` is a local or private address is refused with 400 unless
  `OPERON_BROWSER_ALLOW_PRIVATE` is on, and a cloud-metadata address always. Files and work folders cannot be scheduled. In the Run room, tick **Run it later** under **Options**. On the command
  line: `operon schedule add|list|remove`.
- **Plan first (KAN-393).** Start with `"review_plan": true` and the run pauses before its first action
  with the model's plan (`waiting.kind` is `plan`; the lines are in `plan`). `approve` with no body starts
  with it. `approve` with `{"plan": ["step", "step"]}` starts with your version (1 to 8 steps), and the model
  decides again from it. `decline` asks for another plan. OKing a plan approves no action: gates and
  permission modes work as usual. Without the option nothing changes.
- **Files or a folder (KAN-397, `OPERON_TASK_FILES=on`).** A start may carry `files`
  (`[{"name": "a.csv", "data": "<base64>"}]`, at most 10 and 20 MB in total) or `work_folder` (a folder on the
  computer running Operon), not both. The same fields work on `/run-task` and `/desktop/run-task`. A refusal
  answers 400 (413 when too big, 422 for more than 10 files or a name over 255 characters) before any run exists. The status names them (`files`, `work_folder`).
  `GET /app/api/task-files` says whether it is on and the limits; `GET /app/api/folders?path=` lists one
  folder's subfolders.
- **Take over.** `takeover` pauses the run. While you are in control, Operon takes no
  screenshots and makes no model calls. A step already in flight finishes its action first.
  For a browser run, a Linux desktop or a machine reached through the guest agent, `input` sends
  clicks, scrolls and keys. On your own Windows desktop, you use the real mouse and keyboard. `handback` resumes the run, and the model is told the
  screen may have changed. Handing back never approves an action that was waiting before you
  took over.
- **Permission modes.** `ask` approves every action that does something. `risky` (the
  default, or `OPERON_PERMISSION_MODE`) asks only before the trust gate's confirm list.
  `auto` asks for nothing (except that, with `OPERON_INTENT_CHECK` on, it pauses on a flagged action the
  intent check does not accept, KAN-407). Deny rules and the domain allowlist block in every mode, and so
  does a vendor safety confirmation. `ask` asks even when `OPERON_TRUST_GATE=off`.
- **One desktop task at a time (KAN-645).** While a desktop run of this process has not ended (paused and waiting ones
  count) or a desktop start is on its way, another desktop start is refused with 409: `detail` is the words, and
  `run_id` names the other run (left out while it is still starting). Nothing is created and no machine is started.
  The same answer refuses bringing back a desktop run an earlier process saved (approve, decline, answer, take over,
  hand back, input, resume-interrupted, `/desktop/resume`, `/desktop/step`). A run this process already drives goes
  on as before. Browser tasks are not affected, and `/desktop/run-task` (benchmarks) still starts beside a waiting run.
- **Report.** `GET /app/api/runs/{run_id}/report` gives the outcome, steps, approvals and
  takeovers once the run ends (or nothing runs it any more: `over: true`), and in `step_table` the time, cost, models and calls per step,
  `other` (calls and time that belong to no step) and the total (KAN-576). A run with `OPERON_FRESH_LOOK=watch` also
  carries `fresh_look`: `checked`, `would_skip`, `no_answer`, `typical_ms`, `slowest_ms` (KAN-537). The run status also carries
  `start_url` (masked), `review_plan` and `follow_up`, which "Run again" in the Run room fills the home page from. A finished run whose "done" nothing checked (the default thin
  harness takes the model's word) has the outcome "Model says done" and `done_checked: false`;
  a run whose done was checked (for example by `OPERON_DONE_CHECK`) says "Done". Its status is
  `succeeded` either way, so `operon run` still exits 0. The run list and run status carry the
  same `outcome` and `done_checked`. Benchmarks score with their own checker, so this label
  does not change any score (KAN-206). The run status also carries `limit_note` (KAN-624): null, or a sentence saying
  that a model of the run has no price, so its dollar limit may not stop it. It is null once the run has ended.
- **Run a task again with changes (KAN-640).** `GET /app/api/runs/{id}/again[?model=&permission_mode=]` says what a
  second try would have: the first run's `model` and `permission_mode`, the model choices, the tool `rows` that can
  work for it, `cannot_repeat`, `not_recorded`, `cost_usd`, `limit_usd`, `no_limit`, `same_folder`, `new_folder`, `model_why`, `model_note` and `why_not`. It starts nothing.
  `POST` takes only `{model, permission_mode, abilities}` (the changes) and starts one new run: its words,
  environment, start page, step limit, plan-first, folder, uploaded files (only if unchanged since the upload) and
  `follow_up_of` are the first run's, its tools what the first run had (`settings.json`), and it goes through the same
  checks and limits as any start. The new run's status holds `compare_with`. 409 while another task runs; for a
  desktop task, while another task has the desktop (below).
  With no model to pick here (another model service), a first run that named one runs on the model set in the
  computer's settings, and `model_note` says so. A row with `off_now` is on as in the first run although the computer's settings have it off now.
  The model judged is the one that would run: when the first run's can no longer be used, `model_why` says so and
  another pick starts. No dollar limit can stop the run when its model is in `no_limit`, or while a row with
  `unpriced` is on. A first run with uploaded files and a work folder is run again only while `OPERON_WORK_FOLDER`
  still names that folder; `new_folder` says the run will work in the `OPERON_WORK_FOLDER` one although the first
  run had no folder.
  A Claude or GPT model works from the screen only: for a first run that had files or a folder it is refused
  (`model_why`); the tools it cannot have stay in `rows` with `available: false` and why, and `greyed_were_on` counts
  those the first run had on. A model with no saved key is refused.
- **Compare two runs (KAN-640).** `GET /app/api/runs/{a}/compare/{b}` puts two ended runs side by side from their
  reports, with no model call. The older one is `first`, whichever is named first. `409` "That task has not ended
  yet" for a run still going, `404` for an unknown run, `400` for the same run twice. Run reports and the rows of
  `GET /app/api/runs` carry `started_at` (seconds since 1970, null when not recorded). The answer:

  ```
  {sentence, caveat, different_tasks, differ_from,
   first:  {run_id, intent, environment, started_at, state, state_label, state_note: {title, text}|null, answer,
            steps, seconds, time_note, cost_usd, takeover_note, model, permission_mode,
            changes: [{label, value}], step_list: [{step, label, ok, seconds, screenshot_url, screen_before}]},
   second: {the same}}
  ```

  `GET /app/api/runs/{a}/compare` gives the same with `first` only (`second` null, empty `sentence`), for the page
  while no second run is picked. `answer` is the report's `final_message`. `seconds` are whole seconds, `permission_mode` is `ask`, `risky`, `auto`
  or null, and any number or name that was not recorded is null. `changes` holds only what differed (`Worked in`, `Model`,
  `Ask me`, `Tools`, `Tool(s) turned on|off`), from the values each run ran with; it is empty when nothing did.
  `differ_from` is the 0-based position, in both `step_list`s, of the first step that differs in kind of action,
  label, how far it got, what was entered or passed (typed text, key, address, held keys, a tool's arguments, values
  set on controls by name, a scroll's direction; compared on the server, never sent) or click spot (over 30 px; how
  far a scroll went and how long a wait was do not count); null when the lists match or the tasks differ. A list shorter than
  `differ_from + 1` has no mark. "Same answer" is in `sentence` only when the two answers match, ignoring case and spaces.
  `GET .../compare/{b}/download` gives a zip of `comparison.txt`, `first-run.zip` and `second-run.zip` (each the
  run's cleaned export); `409` when a stored secret cannot be read.
- **Observer.** `GET /observer/api/runs`, `GET /observer/api/run/{run_id}` (under `run`) and
  `GET /observer/api/usage` carry the same `outcome` and `done_checked`, and the run's closing
  `run_succeeded` or `run_aborted` event in `event_log` has the `outcome` too; for an unchecked
  done the event's `detail` reads "Model says done (<stop reason>)". A `run_aborted` event for a
  step that failed before it ran is a step event, not the run's end, so it has no `outcome` (KAN-237).

The live stream uses a short-lived token from `POST /app/api/stream-token` instead of the key.
The token is sent as the subprotocol pair `["x-stream-token", token]` and expires after
`OPERON_STREAM_TOKEN_TTL_S` seconds (default 600). A `view` token gets frames and events only.
A `control` token can also send control messages.

From a terminal:

```bash
operon run "Search Wikipedia for Alan Turing" --url https://www.wikipedia.org --mode ask
operon run --desktop "Open Notepad and type hello"
operon run --request "Search Wikipedia for Alan Turing"   # send to a running API (OPERON_API_URL)
operon run --review-plan "Search Wikipedia for Alan Turing"   # check and edit the plan before it starts
operon run --after <run_id> "Now also open the article on Enigma"   # follow up on a run that has ended
operon run --model gemini-4-carbon "Search Wikipedia for Alan Turing"   # pick this task's model: Gemini, Claude or GPT
```

`operon run` prints each step and asks in the terminal when the run waits for you: `y`
approves, `n` declines, any other text declines with that note, `t` takes over and `s`
stops. Press Ctrl+C once to take over, and twice to quit. It ends with the report and exits
0 when the task succeeded. With `--request` and no terminal (a script, for example), a run
that waits is left paused for the page and the command exits 2. A local run with no terminal
is stopped, except a run that gave up and waits: that one is ended as failed.

## Routes

The active FastAPI routes are registered from `src/operon/api/routes/`.

```text
# Browser run lifecycle
POST /run-task
POST /step
POST /resume                            # optional question: waiting.question from GET /app/api/runs/{run_id}
POST /stop
POST /run/{run_id}/stop
POST /run/{run_id}/pause
POST /run/{run_id}/resume-interrupted   # OPERON_CHECKPOINTS: continue a run a restart interrupted
GET  /run/{run_id}
POST /cleanup
GET  /health

# Desktop run lifecycle
POST /desktop/run-task
POST /desktop/step
POST /desktop/resume                            # optional question, as for POST /resume
POST /desktop/stop
POST /desktop/run/{run_id}/stop
POST /desktop/run/{run_id}/resume-interrupted   # OPERON_CHECKPOINTS
POST /desktop/cleanup
GET  /desktop/run/{run_id}

# Run API (/app/api), also used by `operon runs` and `operon resume --request`
GET  /app/api/interrupted                       # OPERON_CHECKPOINTS: runs a restart interrupted
POST /app/api/runs/{run_id}/resume-interrupted

# Observer / telemetry
GET  /observer/api/runs
GET  /observer/api/run/{run_id}
GET  /observer/api/artifact
GET  /observer/api/usage
GET  /observer/api/settings          # {"trust_gate": "on"|"off", "tools": "<names>"|"off", "fresh_look": "off"|"watch"|"on", "browser_allow_private": "on"|"off", ...}, read by the benchmarks
GET  /observer/api/export/{run_id}   # cleaned zip (KAN-103); ?raw=true for the unfiltered one (both leave out owner.json)
GET  /observer/api/live-browser/{run_id}

# Run API (KAN-89)
POST /app/api/runs                     # {intent, environment, start_url, permission_mode, max_steps, headless, review_plan, files, work_folder, follow_up_of, model, abilities}
GET  /app/api/defaults                 # {permission_mode, desktop, models, model_choice: {browser, desktop}, abilities: {browser, desktop}} (KAN-581, KAN-625, KAN-639)
GET  /app/api/task-files               # {on, max_files, max_bytes} (KAN-397)
GET  /app/api/folders?path=            # the folder picker; 404 while OPERON_TASK_FILES is off, unless for_task=true and a task may switch it on
GET  /app/api/runs?limit=20            # newest runs on this PC
GET  /app/api/schedules                # KAN-556: scheduled tasks, next time and last result
POST /app/api/schedules                # {intent, at, repeat: once|weekly, environment, start_url, permission_mode, max_steps, max_cost_usd, model, abilities}
DELETE /app/api/schedules/{id}
GET  /app/api/runs/{run_id}            # status, what it waits on, recent steps
GET  /app/api/runs/{run_id}/report     # step_table: time, cost and model per step
GET  /app/api/runs/{run_id}/steps/{step}/screenshot   # 404 when there is none or the step typed a secret
GET  /app/api/runs/{id}/again          # KAN-640: what "Run again with changes" can do
POST /app/api/runs/{id}/again          # {model, permission_mode, abilities}: start it
GET  /app/api/runs/{a}/compare         # KAN-640: one ended run as a column
GET  /app/api/runs/{a}/compare/{b}     # KAN-640: two ended runs side by side
GET  /app/api/runs/{a}/compare/{b}/download   # zip: comparison.txt and both cleaned run bundles
POST /app/api/runs/{run_id}/approve    # {plan, question}: question is waiting.question from the status; a yes for another question is refused (409)
POST /app/api/runs/{run_id}/decline    # {note, question}
POST /app/api/runs/{run_id}/answer     # {text, question} reply to the model's question (OPERON_ASK_USER), typed or one of waiting.choices; approves nothing
POST /app/api/runs/{run_id}/end        # {question} end a task that waits after giving up (OPERON_WAIT_BEFORE_GIVING_UP)
POST /app/api/runs/{run_id}/message    # {note} steer a live run; read on its next step
POST /app/api/runs/{run_id}/pause      # pause between steps; approve continues
POST /app/api/runs/{run_id}/takeover
POST /app/api/runs/{run_id}/handback   # {note}
POST /app/api/runs/{run_id}/input      # your click/keys during a takeover (browser, Linux desktop, guest machine)
                                       #   400 in observable mode while the live picture is not on the task's page: try again
POST /app/api/runs/{run_id}/stop
POST /app/api/stream-token             # {scope: view|control}

# Run room page (no key needed; its API calls need it)
GET  /app
GET  /app/runs/{run_id}
GET  /app/runs/{run_id}/compare[/{other_id}]
GET  /app/static/{name}

# Live stream
WS   /ws/stream
```

`POST /run-task` creates a browser run and runs it in the background up to `max_steps`
(default 25); poll `GET /run/{run_id}` for its state. `POST /desktop/run-task` only creates
the run, and each `POST /desktop/step` advances it by one step, so a client can pause,
resume or stop it between steps. `/run-task` with `"mode": "observable"` attaches to Chrome
over CDP and streams JPEG frames on `/ws/stream`. Both `run-task` routes start the run through the
front door (`operon.api.frontdoor.begin_run`), the same code as `POST /app/api/runs` and `operon run`
(KAN-200); new clients should prefer `/app/api/runs`.

A `step` event on `/ws/stream` says what the model asked for and, once the step is logged, how far it got:
`action_ok` (null when the step was handed to a person), `actions_ran`, `actions_total`,
`stopped_before_typing` and `failed_on` (the action type a failed batch stopped on, which may have sent
input). A scroll's `action_target` is `up` for a positive amount, or `right` when the scroll is horizontal.

The stream shows one run at a time. A `run_on_screen` event (with `run_id`) says a run that was already
going is on screen again: it was approved, resumed or handed back, or the run on screen ended and it is the
only one still going (a running run comes before one waiting for you; with two or more, none is picked).
`pause`, `resume` and `override` messages must carry the `run_id` of the run on screen, or nothing is done
and the `control_ack` says why. `inject_input` may carry it, and is then refused for any other run.

## Examples

```bash
# Browser: starts and runs in the background
curl -X POST http://127.0.0.1:8080/run-task \
  -H 'Content-Type: application/json' \
  -d '{"intent": "Search Wikipedia for Alan Turing and open his article", "start_url": "https://www.wikipedia.org"}'

# Desktop: create the run, then step it
curl -X POST http://127.0.0.1:8080/desktop/run-task \
  -H 'Content-Type: application/json' \
  -d '{"intent": "Open Notepad and type hello world"}'
curl -X POST http://127.0.0.1:8080/desktop/step \
  -H 'Content-Type: application/json' \
  -d '{"run_id": "<run_id from the response>"}'
```

Request fields for both `run-task` routes: `intent` (required), `start_url`, `headless`,
`mode` (`batch` or `observable`), `max_steps` (1 to 200), `permission_mode` (`ask`, `risky` or `auto`),
`review_plan`, `files` and `work_folder` (with `OPERON_TASK_FILES` on), `clear_desktop` and `benchmark`.
`max_cost_usd`, `max_minutes` and `max_step_seconds` set the run's dollar, task time and step time limits
(default: `OPERON_MAX_TASK_USD`, `OPERON_MAX_TASK_MINUTES`, `OPERON_MAX_STEP_SECONDS`; 0 is no limit).
A dollar limit cannot count calls to a model Operon has no price for (KAN-624): a start whose request names a
`max_cost_usd` above 0 with such a model answers 400 before anything starts. Under the default limit the run starts,
and its status says so in `limit_note` until it ends.

## Parallel browser runs (OPERON_PARALLEL_RUNS, KAN-81)

With `OPERON_PARALLEL_RUNS=N` (N > 1), `POST /run-task` with `mode: "batch"` (the default) gives each
run its own agent loop, executor and isolated Chromium, so up to N runs step at the same time. At most N
runs hold a slot (from start until they succeed, fail or are cancelled; a paused run keeps its slot and browser); a start beyond that is refused
with `429` and `Retry-After: 5` rather than queued, because `start_run` opens the browser and returns the
run id before the scheduler runs, so there is no run to hold as `pending` without a browser. Retry when one
finishes. `observable` runs (live view, one CDP port 9222) and all desktop runs (one real screen and mouse)
are never parallel and keep taking turns. The cap is read when the first parallel run starts and fixed until the server restarts. The default `1` is the old behaviour.

## Interrupted runs (OPERON_CHECKPOINTS, KAN-80)

With `OPERON_CHECKPOINTS` on (the default), the API start marks every run the last process left `pending`,
`running` or `waiting_for_user` as interrupted: its `status` stays `waiting_for_user`, its
`stop_reason` is `interrupted`, and `pause_reason` says why. Nothing resumes by itself.
`POST /run/{run_id}/resume-interrupted` (browser) or `POST /desktop/run/{run_id}/resume-interrupted`
continues one from the current screen: the model gets the task, the actions saved in the
run's state and a fresh screenshot, not its old conversation, and the step budget carries on
from the saved `step_count`. A run that was waiting for approval when the process died
stays paused until you approve it again. With the flag off these routes answer 404.

`GET /app/api/interrupted` lists these runs, newest first (`run_id`, `intent`, `environment`,
`step_count`, `interrupted_from`; empty with the flag off), and
`POST /app/api/runs/{run_id}/resume-interrupted` resumes one. `GET /app/api/runs/{run_id}`
reports such a run with `waiting.kind` `interrupted`; `/app/api/runs/{run_id}/approve` and
`/decline` answer 409 until it is resumed. The Run room shows the list on its home
page and a Resume button on the run's page.
