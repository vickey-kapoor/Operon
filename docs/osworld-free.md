# Replaying OSWorld tasks on a free desktop (KAN-249, epic KAN-245)

Document control: created 2026-12-15 · approver: Vickey · status: draft · version 1.

## What it does

A paid Gemini OSWorld run saves each finished task as a recording (`evals/osworld.py`, `save_recordings`, next to the
videos): the model's actions, step by step, plus the task's id and score. A free GitHub runner can then play those
actions again on a real OSWorld desktop, with no model call, and score the end state with OSWorld's own evaluator. If
the score moves, Operon's executor changed, and it shows up for $0.

`evals/osworld_free.py` runs in OSWorld's own Python (it imports only the standard library and `evals.osworld`). For each
`evals/recordings/osw_*.json` it resets a fresh desktop, waits until it is drawn, runs `python -m evals.replay play`
under the Operon venv, waits the evaluator's settle time and scores. Each row says `same`, `better`, `worse` or
`diverged` (a step no longer matched but the score did), with the steps matched and what the model would see. A task whose
score differs from the recording is run once more; the second attempt is the row kept. The report is
`osworld-free-<stamp>.json`, uploaded as the `osworld-free-report` artifact. With no recordings it writes "no OSWorld
recordings yet" and exits 0.

## Turning the nightly run on

The workflow "Replay OSWorld tasks on a free desktop" (`.github/workflows/osworld-free.yml`) runs at 03:41 UTC, but only
when the repo variable `OPERON_OSWORLD_FREE_REPLAY` is `on` (Settings, Secrets and variables, Actions, Variables).
A pull request that touches the workflow or `evals/osworld_free.py`, and a manual run with `probe_only` on, only boot the
desktop and report. A manual run with `probe_only` off replays. The job has no secrets and no `environment:`, so it
never waits for an Approve. Its cap is 240 minutes (30 plus 12 per task for 17 tasks), and the replay stops starting
tasks after 200 minutes.

## What the probe found (run 49661745015)

On GitHub's free `ubuntu-latest` runner: KVM is available, the NAT kernel modules load (the workflow loads them), the
OSWorld docker desktop answers its screenshot endpoint 32 seconds after start, and the 11.4 GB VM image downloads in about
2.7 minutes.

## Where recordings come from

Only from paid Gemini OSWorld runs (`osworld-bench.yml` uploads them as `.var/bench/recordings/` in the `osworld-report`
artifact; hybrid and `--model` runs are not recorded yet). There are none yet: copy a recording into `evals/recordings/`
as `osw_<first 8 characters of the task id>.json` after a paid run Vickey approved.
