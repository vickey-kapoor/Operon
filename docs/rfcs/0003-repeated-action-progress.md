# RFC 0003 — A repeated action is progress only if it reaches a new screen

| | |
|---|---|
| **Status** | Removed (KAN-568): built behind `OPERON_PROGRESS_REVISIT` (PR #266), never turned on by default, then deleted. The efficiency score still uses the same screen comparison |
| **Created** | 2026-11-13 |
| **Story** | — |
| **Related** | [`../architecture.md`](../architecture.md), PR #263 (the `xfail` test that shows the gap), PR #266 (the implementation) |

> RFCs are design proposals, not implementation truth. The code and
> [`../architecture.md`](../architecture.md) stay authoritative.

## 1. Summary

> Removed (KAN-568): the `OPERON_PROGRESS_REVISIT` flag and its code are gone; the text below is history.

> Update (KAN-183): the Full harness and its loop guards were removed; `OPERON_PROGRESS_REVISIT` now only flags a loop in the progress trace.

The full harness decided whether each step made progress, and its loop guards (block a
repeated action, stop a run that loops) only fire after steps that did not. Today a
repeated action that changes the screen always counts as progress, so a model that keeps
relaunching Notepad never trips a guard and runs to `max_steps`.

Proposal: when an action repeats, compare the screen it produced with the screens the same
action produced earlier in the run. A new screen is progress (scrolling, paging with
Next); a screen the action already produced is not (the fifth Notepad launch). Merged in
PR #266 behind `OPERON_PROGRESS_REVISIT`, off by default; §4 describes the rule as it
shipped.

## 2. Motivation

`meaningful_progress` (`agent/policy/progress_tracker.py`) documents the intended rule:

> Screen change + novel action = progress (typing text in Notepad).
> Screen change + repeated action = NOT progress (launch_app Notepad 5x).

The code reads "novel" as "not in `repeated_action_count`", and every progress step clears
that counter. So the step after any progress step sees every action as new again. Traced
directly (PR #263):

```
step 1..5: launch_app notepad, screen change 0.3 → progress=True, streak=0, loop=None
```

Because the streak never grows, none of the guards that need `no_progress_streak > 0` fire:
the repeat block, the same-target block, loop detection and the no-progress ceiling. The
`_prefer_launch_app_rule` guard only stops the *rule* from relaunching; the model's own
relaunch passes.

## 3. Goals / Non-goals

**Goals**

- A repeated action that keeps producing the same screen stops counting as progress, so the
  existing guards stop the run within a few steps instead of at `max_steps`.
- Legitimate repeats keep counting: scrolling a long page, Next through results, Tab
  through a form, pressing Down in a list.
- Works on every backend, including Computer Use, which reports no screen elements.
- Vision-only: decided from screenshots, nothing structural.

**Non-goals**

- The thin harness. It records progress traces but never blocks or stops on them; it is
  untouched.
- The subgoal shortcut. A new subgoal counts as progress before the screen is looked at,
  and on the Computer Use backend the subgoal is the call plus its arguments
  (`_subgoal_for_calls`), so any change in arguments is a "new subgoal". That shortcut is
  load-bearing today: replaying saved runs without it stops 2 of 8 successful runs (§6).
  It stays as it is. On that backend this RFC's rule therefore only sees exact repeats
  (same call, same arguments), which is the runaway it targets.
- Changing the existing thresholds or guard counts.

## 4. Design

### Why screenshots, not page signatures

The obvious key is "same action on the same page" using `page_signature`. It fails on the
Computer Use backend: its perception has `elements_reported=False` and no elements, so
every page's signature is `<hint>|none|none` and all pages look alike. Scrolling a long
page would read as "same action, same page" and be stopped. Screenshots exist for every
backend.

### The rule

As merged (PR #266), in `ProgressTracker.update_progress_state`, after the existing checks
and only when `OPERON_PROGRESS_REVISIT` is on:

1. Keep, per action signature, the after-screenshot paths of its recent successful runs:
   `ProgressState.action_outcomes: dict[str, list[str]]`, paths only, at most 3 per
   action (`REVISIT_OUTCOMES_PER_ACTION`) and 20 actions (`REVISIT_MAX_ACTIONS`), least
   recently used dropped. Every successful step is recorded, whatever its verdict, and the
   map is **not cleared on progress** (that is the bug).
2. **A repeat that reaches a screen it already produced is not progress.** When today's
   rule says progress, compare this step's after-screenshot with each earlier outcome of
   the same action using `compute_screen_change_ratio`. If any is below
   `REVISIT_SAME_SCREEN_THRESHOLD` (1%), the step is not progress and its trace records
   `revisited_screen=True`.
3. **A repeat that reaches a new screen counts again.** When today's rule says no progress
   only because the action is already counted as a repeat (not novel), but the screen
   changed (at least the 0.2% progress threshold) and the after-screen differs from every
   earlier outcome of that action, the step is progress. Without this, one revisit would
   block a legitimate repeat for the rest of the run: a scroll that goes A, B, A, C must
   count again at C.
4. Otherwise today's verdict stands, including when there is nothing to compare (no
   earlier outcome, or a screenshot is missing).

The stop condition and a subgoal change still count first, exactly as before; the check
only runs for successful steps that neither met the stop condition nor changed subgoal.

With the rule, five Notepad launches go: step 1 progress (new subgoal); step 2 same screen
as step 1, so no progress, streak 1; step 3 streak 2, repeat count 2; step 4 is blocked by
the existing repeat guard. Scrolling compares each new screen with the earlier scroll
results, finds them different, and keeps counting, even after a scroll that revisited a
screen.

### Failing open

- A missing or unreadable screenshot must never look like "same screen".
  `compute_screen_change_ratio` returns `0.0` for a missing file, which reads as identical,
  so the rule checks that both files exist first and otherwise falls back to today's rule.
- With the flag off, `action_outcomes` is neither written nor read.
- Old saved runs load: the new field defaults to empty.

### Wiring

No new argument was needed: the after-screenshot is read from the executed action's
`artifact_path`, which the loop already sets. Cost: up to 3 extra 480×270 grayscale
compares, only on steps whose action already has recorded outcomes.

## 5. Risks

- **The threshold is the whole design.** Too high and two pages of similar results read as
  the same screen, stopping a real task. Too low and a cascaded window (offset by a few
  pixels) reads as new, and the bug stays. 1% (the existing stall threshold) is the starting
  point; §6 measures it before anything defaults on.
- **Animated or live screens** (a clock, a video, a spinner) keep every screen "new", so the
  fix silently doesn't fire. That is the fail-open direction and no worse than today.
- **Stopping a run that would have succeeded.** Only through the existing guards, which
  already stop runs today after real no-progress steps; this changes when they see one.

## 6. Measurement before default-on

1. **Offline unit tests** (done, PR #266): PR #263's `xfail` passes under the flag; a
   scroll test (repeat with new screens keeps progressing, including after a revisit) and a
   missing-screenshot test (falls back) are in `tests/agent/policy/test_progress_tracker.py`.
2. **Threshold calibration from saved runs** (`.var/runs/*/step_*` before/after
   screenshots, no API cost): for repeated actions, histogram the ratio between their
   after-screens, labelled by hand as "same screen" vs "new screen". Pick the threshold
   that separates them; record it in this RFC. First pass done; see below.
3. **A scripted runaway** (done, PR #266; offline eval harness, no API cost):
   `cu_relaunch_runaway` relaunches the browser with the same call; with the flag off it
   runs to its step budget (known issue), and `cu_relaunch_runaway_revisit` with the flag
   on is stopped as a loop. `cu_scroll_twice_revisit` checks a legitimate repeat still
   succeeds with the flag on.
4. **Benchmarks** (not yet run; cost real credits; only when asked): Browser Full core and Desktop Full
   core, flag off vs on, once each. Ship default-on only if pass rate does not drop and at
   least one runaway run ends earlier.

### Calibration, first pass (2026-11-13)

Data: the 9 local runs (of 144) that kept their step screenshots and progress traces; 8
succeeded, 1 failed. Screenshots from the offline test suite (`.var/test-artifacts`) are
synthetic and were excluded.

**After-screen vs. after-screen, for actions repeated within a run:**

| Repeated action | Pairs | Ratio between after-screens | Correct verdict |
|---|---|---|---|
| `scroll` (Settings page) | 6 | 3.0 – 4.4% | new screen |
| `launch_app notepad`, after switching to Calculator and back | 1 | 12.7% | new screen (a legitimate switch back) |
| `type 2148`, into Calculator then into Notepad | 1 | 6.9% | new screen |
| `navigate` to the same search URL | 3 | no after-screen saved | — (falls back to today's rule) |

Every legitimate repeat is at least 3× above **1%**, so 1% stays the starting threshold.
Replaying all 9 runs' traces under this RFC's rule changes no step's verdict. No saved run
contains a real runaway, so the "same screen" side is unmeasured; item 3 above covers it.

**Dropping the subgoal shortcut** (counting progress only by screen change and novelty) was
replayed on the same traces and **rejected**: it stops 2 of the 8 successful runs.

| Successful run | What would have fired |
|---|---|
| Settings lookup | loop stop at step 5: three steps at 0.0% change while the page loaded |
| Notepad shopping list | stall reset and loop stop at step 4: typing changed 0.03 – 0.08% of the screen |

The cause is the screen diff, not the guards: at 480×270 grayscale, a few typed characters
fall under the 0.2% progress threshold, and the subgoal shortcut is what currently keeps
such runs alive. A finer change measure (around the action point, or at higher resolution)
would be needed before the shortcut could be narrowed; that is a separate proposal.

## 7. Alternatives considered

- **Stop clearing `repeated_action_count` on progress.** One line, but every scroll after
  the first would count as a repeat, so long scrolls and paging get blocked. Rejected.
- **Novelty against `recent_actions`** (the 6-entry window, not cleared on progress). Same
  problem as above: it can't tell a fifth Notepad launch from a fifth scroll.
- **Key on `page_signature`.** Breaks on the Computer Use backend (§4).
- **Ignore call-derived subgoals in the progress rule** (or strip arguments from the
  Computer Use subgoal). Closes the wider gap where any change in arguments counts as
  progress, but replayed on saved runs it stops 2 of 8 successful runs (§6); stripping the
  arguments also brings back the bug `_subgoal_for_calls` exists to prevent (a form's
  second `type_text_at` blocked as an already-completed subgoal).
- **A per-app "already launched" rule.** Fixes Notepad only; this is the general case and
  per-app rules belong in site adapters.
