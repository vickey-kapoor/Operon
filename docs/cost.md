# Run and benchmark cost

How much an Operon run costs, where it goes, and the levers to cut it. The cost
figures here were measured on Gemini 3.5 Flash, not on the current default model
(Gemini 3.5 Flash-Lite), so they are not the default's cost.

## Measuring

Every model call is recorded in a `*_usage.json` next to its step in `.var/runs/<run_id>/step_N/`
(`~/.operon/runs/<run_id>/` when installed with pip)
(`computer_use_usage.json`, `model_usage.json`, `done_check_usage.json`, ...). `estimate_usage_cost`
(`src/operon/models/usage.py`) prices each call from the list prices in `src/operon/agent/backends/model_adapter/models.yaml`, the one catalog of model ids, prices and labels (KAN-377): cached prompt
tokens at the cached rate, stored (cache-written) tokens at 1.25x the input rate where the provider bills them
(Claude, and GPT from the profile's `cache_write_per_mtok`), the rest of the prompt at the input rate, and output with the
thinking tokens (which Gemini bills as output). A step's zoom turns and retries share one file, which
holds their `request_count`.

Every computer use step also records `lost_calls`: calls that may have been billed and returned no usage (a
timeout, a broken connection; for all but GPT also a cancel, such as a Stop or the step's time limit, or a reply that
cannot be read). This covers Claude, GPT, Gemini computer use and the open-weight models. Their cost is not in any total these files give (for a GPT run the dashboard can add it from the provider's usage report, [dashboard/README.md](../dashboard/README.md#lost-model-calls); for any other run it shows "cost not logged"); spending caps count the most it can have been (for Claude computer use, which lets Anthropic pass a declined request on to a second model, that is a try of the model asked plus one of the dearest model it may pass to), and a cap's stop
says so beside the known spend. Every attempt that gave no answer is in the step's `model_retries.json`
(`computer_use_retries.json` for Claude).

What a benchmark saves from these files (each task's `usage`, the report's `prices`) and what a whole
workflow run cost (`run_costs`) is in "Cost records" in [docs/benchmarks-reference.md](benchmarks-reference.md). Those
records are apart from the live benchmark totals below.

The live benchmark (`evals.live_bench`, desktop and hybrid too) sums those files per task and
reports `cost_usd`, token counts and a per-model breakdown for each task, plus
`cost_per_task_usd`, `cost_per_success_usd` (failed tasks' spend charged to the
successes) and the judge's cost in the summary. The eval dashboard stores the same
fields in its database.

A step with a saved model response (`*_raw.*`) but no `*_usage.json`, and a usage file that
cannot be read, are counted in `steps_without_usage` and `unreadable_usage_files` (live bench
per-task and summary, `summarize_run_usage`, and each OSWorld task row and report summary via
`evals.bench_runner.run_usage_gaps`), because their cost is missing from the total. The eval dashboard
flags a run whose summary has either count above zero. A step that made no model call (Gemini
running calls the person approved; its prompt file starts with "No model call") writes no usage
file and is not counted.

Limit: a step that calls the same backend twice (a mid-step re-look) overwrites its
usage file, so a run's total can be slightly low. Computer use (Claude, GPT, Gemini) and the open-weight models add to the file instead.

## Where the money goes

On the Season 1 core sets, Gemini 3.5 Flash (not the current default) cost about
$0.03 to $0.14 per task: one 10-task cell ran $0.30 to $1.40, depending on the category and the harness
([Season 1 grid](reports/season-1-grid.md)). Costs written down as Gemini 3.5 Flash since 2026-10-08 are most
likely about twice too high (see [evaluation.md](evaluation.md); the dashboard corrects its stored ones). Hybrid tasks are the longest and cost the
most. There is no per-step critic call: the thin harness is the only harness.

## Levers, cheapest to try first

1. **Run fewer benchmarks.** Paid runs are OSWorld, OSWorld 2.0, Online-Mind2Web, WebArena-Verified, WebGames, grounding, Windows Agent Arena and VPI-Bench (a rough guess for its 25 cases on Gemini is $3 to $6, not measured) only (KAN-184, KAN-483, KAN-484, KAN-497) and happen only on a batch or a run started by hand (OSWorld 2.0, the OSWorld full list and WAA are by hand only). The one exception is the sanity test (`sanity.yml`, by hand; Vickey, 2026-12-24, KAN-526; KAN-605): 15 tasks of our own on the Google Cloud VM, estimated, never measured, at $1 to $2 of model credits with all three models (cap $2 at most; with the claude-sonnet-5-5 planner $4 to $7, so the same cap would stop it early) plus about $0.50 to $1 of machine time. Its cost, the machine time included, is saved to the dashboard's database like any other run's (KAN-543), never shown in Results. The other exception is the live Run room tasks (`run-room-live.yml`, by hand; KAN-603): a UI test on a GitHub runner, no VM, capped at $0.50 (one very long answer could pass it slightly).
   Use a small `limit=` or `per_set=` for a quick check and the full set only before a decision.
2. **Fewer steps.** Each extra turn adds a screenshot and output. Steps per task is
   already on the report.
3. **Thinking level.** `OPERON_*_THINKING` (`low` by default); `minimal` cuts output
   tokens. Benchmark before switching, since it can cost accuracy.

Already in place: thinking `low` for the agent; screenshots downscaled before
they are sent.
