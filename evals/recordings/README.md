# Recorded runs (KAN-167, KAN-178)

Each `*.json` here is one thin-harness computer-use run: the model's answers and
the actions Operon ran. `tests/evals/test_replay.py` replays every one through the real
loop on each PR, for free (no model is called), and fails if the code now does something
different with the same answers or leaves a recorded answer unused
(`python -m evals.replay check` runs them by hand).

There are three kinds:

- **Real Gemini runs** (`dyn_*`), copied from a paid run's artifact. To add one: open a
  batch's artifact, take `<report>/recordings/<task>.json`, read it (it holds the
  model's own words about the screen, nothing else), and copy it here. If a deliberate
  change makes it out of date, follow "Out-of-date recordings" below. A recording made
  before KAN-313 (PR 427) did not save the keys held during a click, so if it has a
  shift-click or another held key, it is out of date: it now fails with "this code now does click at (x, y) modifiers=['shift']".
- **Scripted runs** (`scripted_*`, `"source": "scripted"`): fixed Gemini-shaped answers in
  `evals/scripted_recordings.py`, run once through the real loop, so the desktop and
  hybrid paths are covered without a paid run. Regenerate them for $0 with
  `python -m evals.scripted_recordings` (`--check` says whether they are current). They
  carry a neutral host (`/home/replay`), never the machine that made them.
- **OSWorld runs** (`osw_*`): 25 real Gemini 3.5 Flash runs, 300 steps, from the paid
  OSWorld run of 2026-12-15 (KAN-666).

The words of a pause question (`wait_for_user`, field `text`) are not compared (the normal
pause tests check them), but a pause must still happen at the same step, with a question,
and its other fields must match.

## Out-of-date recordings

When a wanted change makes a recording out of date, remove that file until a new run
replaces it, and say why in the pull request. Never edit the expected actions by hand.
(Scripted recordings are regenerated instead.)

## Modes and format

Modes: `browser`, `desktop` and `hybrid`. A hybrid run (a desktop app and a browser on one
machine) ran through the desktop loop, so it replays through the desktop path and keeps
its `hybrid` label.

Format 2 (KAN-250, KAN-251) adds three fields; format 1 files still load and replay as Gemini:

- `answer_format`: the shape of the saved answers, `gemini`, `claude`, `openai_responses` or
  `openai_chat`, and `model_profile`, the registry profile (`models.yaml`) of a Claude or GPT run.
  Those runs (`OPERON_*_BACKEND=model`) replay through the real backend with a replay client of
  the same shape: no key and no model is touched. A profile that is not in `models.yaml` cannot replay.
- `model_view`: what the model is given: the screen size and the size sent, the prompt template file
  and its hash, and the tool names and their hash. A replay compares it with today's and prints plain
  `NOTE` lines (the model would now see a different prompt or tool list). These are information, not
  failures: only a paid run can judge whether they matter. A recording without one says "not recorded".
  `python -m evals.replay stamp [paths]` adds today's view to recordings that lack one and marks them
  `"source": "stamped"` (the committed `dyn_*` files are stamped; their real runs predate the field).
- A replay says how far it matches: `matches up to step N of M`, or `matches all M steps`.

On a real desktop (KAN-249), `python -m evals.replay play REC --osworld-url URL --json` runs the
recorded answers against a live OSWorld machine with real waits. A step matches only when the action
and its success both match the recording. It prints
`{"ok", "matched_steps", "total_steps", "message", "status", "model_view_changes"}` and exits 0 when every
step matched, 1 when not, 2 when the recording or desktop cannot be used.

Current recordings: `dyn_save_theme` (13 steps), `dyn_waitlist` (8) and `dyn_search_open` (5),
from the Browser Thin dynamic suite (KAN-114) in nightly run 43714855920 on 2026-11-15;
`scripted_desktop_notepad` (4, desktop) and `scripted_hybrid_site_to_file` (8, hybrid);
the 25 `osw_*` OSWorld runs (300 steps) from the paid run of 2026-12-15.

`expected_score` (KAN-252, optional, at the top of an `osw_*.json` recording or in its `osworld` block): the OSWorld score the task should earn once the failure is fixed. `python -m evals.osworld_free` (the free OSWorld replay) uses it instead of the paid run's `osworld.score` as the baseline for its verdict (better, same, worse, diverged) and for the one rerun, so a task kept for an executor fix is tracked.
