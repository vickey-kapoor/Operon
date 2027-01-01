# Replaying OSWorld tasks on a free desktop (KAN-249, epic KAN-245)

Document control: created 2026-12-15 · approver: Vickey · status: draft · version 1.

## What it does

A paid Gemini OSWorld run saves each finished task as a recording (`evals/osworld.py`, `save_recordings`, next to the
videos): the model's actions, step by step, plus the task's id and score. A free GitHub runner can then play those
actions again on a real OSWorld desktop, with no model call, and score the end state with OSWorld's own evaluator. If
the score moves, Operon's executor changed, and it shows up for $0.

`evals/osworld_free.py` runs in OSWorld's own Python (it imports only the standard library, `evals.osworld` and `evals.bench_runner`). For each
`evals/recordings/osw_*.json` it resets a fresh desktop, waits until it is drawn, runs `python -m evals.replay play`
under the Operon venv, waits the evaluator's settle time and scores. Each row says `same`, `better`, `worse` or
`diverged` (a step no longer matched but the score did), with the steps matched and what the model would see. A task whose
score differs from the recording is run once more; the second attempt is the row kept. The report is
`osworld-free-<stamp>.json`, uploaded as the `osworld-free-report` artifact. With no recordings it writes "no OSWorld
recordings yet" and exits 0.

## Running it

The workflow "Replay OSWorld tasks on a free desktop" (`.github/workflows/osworld-free.yml`) replays every week, Sunday
at 08:41 UTC (GitHub may start it later; KAN-667). The run is red when a score is worse than the recorded one or a task
ended in an error; otherwise `better` and `diverged` stay green, and the report is uploaded either way. To start a
replay by hand, run it with `probe_only` off.
A pull request that touches the workflow, `evals/osworld_free.py`, `evals/bench_runner.py`, the OSWorld 2.0 files
(`evals/osworld_v2*`), `scripts/osworld-vm/setup.sh`, `scripts/osworld-vm/setup-full.sh`, `evals/osworld_full.json` or `scripts/osworld-vm/setup-v2.sh`, and a manual run with `probe_only` on, only boot the
desktop and report. A manual run with `probe_only` off replays. The job has no secrets and no `environment:`, so it
never waits for an Approve. A pull request runs only the jobs its files can affect (the workflow's first job holds the
map; all of them run when it cannot tell). Its cap is 240 minutes: about 30 minutes of setup, plus the replay's 135-minute budget (it stops starting
tasks after that), plus one worst-case task of 68 minutes: 30 + 135 + 68 = 233, within 240.

## What the probe found (run 49661745015)

On GitHub's free `ubuntu-latest` runner: KVM is available, the NAT kernel modules load (the workflow loads them), the
OSWorld docker desktop answers its screenshot endpoint 32 seconds after start, and the 11.4 GB VM image downloads in about
2.7 minutes.

## The OSWorld 2.1 probe (KAN-497)

A second job, `probe-v2`, runs on pull requests that can affect it and on a manual run with `probe_only` on. It downloads the
OSWorld 2.1 desktop image (pinned to a dataset commit, size and sha256), boots it in the same pinned container and
uploads `osworld-free-probe-v2`; `--probe --qcow2 PATH` is the switch that boots an image already on disk. Its makers
had not booted this image under Docker; it does boot on GitHub's free machine: the desktop was ready in 28.5 seconds
(Actions run 51510640612), and the probe alone took about 6 to 11 minutes over the runs so far.

After the probe the job runs `python -m evals.osworld_v2 --demo`: the setup script the paid VM uses
(`scripts/osworld-vm/setup-v2.sh`, with the pins in `evals/osworld_v2.py`), then one made-up task of ours through
OSWorld-V2's `DesktopEnv` and evaluator and the Operon loop, with scripted answers. No key, no token, no gated file. The
demo's report is uploaded as `osworld-free-v2-demo`. A demo that does not pass fails the job and prints its log, which
holds only our own task. The demo shows the pieces fit; it says nothing about how a model does on real tasks.

A third job, `setup-v2-debian`, runs the same setup script on a plain Debian 12 container with only the packages the paid
VM's startup script installs (`infra/gcp/startup.sh`), and stops after OSWorld 2.0's desktop code and Operon have loaded
(`OSW2_PYTHON_ONLY=1`; KAN-512). It exists because GitHub's runner has a graphics library (`libGL.so.1`) that nothing
in the VM's package list brings, so the job first fails if the container has it.
It also sets `OSW2_FFMPEG_BACKUP=1`, so ffmpeg comes from the script's backup address and each run proves it works
(KAN-525).

The fourth job, `setup-debian`, does the same for the first OSWorld's setup scripts (`scripts/osworld-vm/setup-full.sh`, which
runs `setup.sh` first; KAN-524): it installs OSWorld's requirements and Operon, loads both, adds the full list's pinned
checkout and loads its desktop code, then stops (`OSW_PYTHON_ONLY=1`; KAN-515). It takes the
CPU-only torch wheels.

## What is pinned, and what is not

- OSWorld's code is pinned to one commit (`OSWORLD_COMMIT` in the workflow).
- A busy GitHub does not end a run (KAN-679): `scripts/fetch-commit.sh` first uses a saved copy (one git pack, checked by
  git against the pinned commit), else downloads with up to three tries. `saved-copies.yml` keeps the copies in the Actions
  cache, daily; the check jobs here only read them.
- The probe starts the docker desktop from the image digest in `evals/osworld_free.py` (`IMAGE_DIGEST`, the
  `latest` image last pushed 2024-10-17), so a new push to that tag cannot change it. A test checks the name carries the digest.
- Not pinned: OSWorld's own `requirements.txt` at that commit lists mostly open ranges, and the workflow installs them
  fresh each run (CPU-only torch). A full lock file would need a resolved list of about a hundred packages kept in step with
  the OSWorld commit; that is a separate change, so for now a new release of one of those packages can change a run. The
  replay also starts its desktop through OSWorld's own docker provider, which asks for the unpinned image name, so the
  digest covers the probe only. If a run breaks with no change on our side, look at those two first.

## Where recordings come from

Only from paid Gemini OSWorld runs (`osworld-bench.yml` uploads them as `.var/bench/recordings/` in the `osworld-report`
artifact; hybrid, `--model`, `--running-plan`, `--planner`, `--done-proof` and `--exact-task` runs are not recorded yet). There are 25 there
(`evals/recordings/osw_*.json`). To add one, copy a recording into
`evals/recordings/` as `osw_<first 8 characters of the task id>.json` after a paid run Vickey approved. When a wanted
change makes one out of date, remove it until a new run replaces it and say why in the pull request; never edit its
expected actions by hand.

## Results so far (KAN-667)

Runs 53046164884 and 53061524480 each replayed all 25 in 56 minutes and got the same scores: 21 of 25 as in the paid run
of 2026-12-15. Then `play` was made to open the real run's apps and to wait 5 seconds before each step, and run 53074556820
scored 24 of 25 the same, in 79 minutes for the whole job. The one left, `3b27600c`, scores 0.66 on every try where the
paid run got 0; the cause is unknown.
