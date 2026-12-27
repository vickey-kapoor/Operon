# Logging and diagnostics

This page describes the logging and diagnostic data Operon currently produces,
where it is stored, and the gaps found in a code review. It describes current
behavior and recommends additional events to capture.

## Logging layers

| Layer | What it records | Where it goes |
|---|---|---|
| Python application logs | Startup/configuration warnings, model retries, executor and cleanup errors, task lifecycle events | Standard output/error through the server's Uvicorn logging setup. `operon run` configures console logging at `ERROR` when no handler exists; `operon` warnings still reach the per-run log file. |
| Per-run log file | Every Python log line made while a run is served (and the loop trace when on), with the run id and step number | `<run folder>/operon.log`, only that run's lines. It holds what the `operon` logger lets through: `operon serve` and `operon app` run at `info` by default. Any stored secret value is masked before a line is written. |
| Model call log | One line for every attempt of every model request: start time, step, provider, model, attempt number, seconds, outcome, HTTP status and the wait before the next attempt. Numbers, times, fixed words and the model id only. | `<run folder>/model_calls.jsonl` |
| Loop trace | Capture, perception, policy, gate, execution, verification, recovery, and finish stages | With `OPERON_TRACE=1`, through the `operon.trace` logger: the console as before, and the run's `operon.log`. |
| Structured run log | A start row, step perception, chosen and executed actions, verification/recovery results, failure records, timing, and one end row | `runs/<run_id>/run.jsonl`; written asynchronously for normal steps and synchronously for critical pre-step failures. |
| Run state and metrics | Current state, bounded recent history, status, recovered-error counts, and end-of-run efficiency | `state.json`, `efficiency.json`, and related files in the run folder. |
| Debug artifacts | Model prompts, raw and parsed responses, usage, retries/diagnostics, execution and progress traces, screenshots, and optional task notes | Per-run `step_<n>/` folders. The exact model artifact names vary by backend. |
| Screen recordings | Browser session videos; desktop full-run recordings | Browser recordings are under `.var/browser-artifacts/<run_id>/`; desktop recordings are stored in the run folder. |

The observer API can summarize usage and export a run bundle. See the
[architecture observability overview](architecture.md#observability) and
[configuration reference](configuration.md) for the available interfaces and
settings.

## Run ids in log lines

The loop sets the run id (and, inside a step, the step number) in context variables
(`operon.core.run_logging`), so concurrent runs never mix. Each log record gets
`run_id`, `step` and `run_tag` fields; the file format is
`time level logger [run=<id> step=<n>] message`. A line made outside any run has no
tag and is not written to a run file.

## Run start and end rows

`run.jsonl` starts with one `run_start` row (written when the run is created; a run
resumed after a restart does not write another) and gets one `run_end` row each time
the run ends: `outcome` is `finished`, `failed`, `cancelled` or `interrupted`, with
`reason`, `duration_s` (since the start row) and `ended_at`. A restart-interrupted run
writes `interrupted` when the startup scan flags it, and its later ending writes its own
row. Both rows are not steps: readers that want steps skip them by `record_type`, and
a file without them (older runs) loads as before.

## Retention and sensitive data

In a source checkout, generated data defaults to `.var/`; installed runs use
`~/.operon/`. `OPERON_RUNTIME_ROOT`, `OPERON_RUNS_ROOT`, and the browser and
desktop artifact root settings can change these locations. `.var/` and the
legacy artifact directories are ignored by Git.

The server's retention sweep (at startup and once a day) defaults to 14 days and deletes old run
directories containing `state.json`, `operon.log` included. `OPERON_RUNS_RETAIN_DAYS=-1` disables this
sweep. Screenshots and recordings go sooner, after `OPERON_SCREENSHOTS_RETAIN_DAYS` (7), and those showing a
password, card or saved-secret step are deleted when the run ends; see [architecture](architecture.md). The same setting covers expired browser videos in the separate browser
artifact root. The video sweep keeps recordings with a recent run state or a
live recorded owner. A local `operon run` also sweeps before it starts: old screenshots and
recordings, and the private screens of ended runs, but never a run folder. Run folders can contain screenshots, prompts, model replies,
task text, actions, and URLs. Review artifacts before exporting or sharing them.

## Logging improvements

- The startup sweep covers browser videos as well as run folders.
- The trust-gate URL record and explicit browser session and network messages
  record the site origin. Detailed run artifacts still need review before sharing.
- Background artifact write and append failures emit warnings.
- `operon serve --log-level` sets the Operon and Uvicorn log levels, with
  `info` as the default; `operon app` always uses `info`, and when started with Windows (no console) writes its output to `operon-app.log` in the runtime folder, owner-only, never holding the API key, with stored secrets and common key shapes masked. Capture console output through the service manager
  or deployment environment if you need durable logs.

## What to add next

1. **Approval decision sources.** The approval audit trail records requests and
   their outcomes in `approval_audit.jsonl` and exposes them in the observer's
   run detail response. It stores request IDs, timestamps, run and step IDs,
   categories, and outcomes. Approval endpoints currently share the same path
   for interactive and automated callers, so the trail cannot identify the
   decision maker. A process crash can leave a request without an outcome.
2. **A per-run artifact health summary.** Record how many writes failed and
   which artifact types were affected. This would let the observer distinguish
   missing evidence from artifacts that were never expected.

