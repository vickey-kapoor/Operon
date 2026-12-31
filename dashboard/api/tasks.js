// GET /api/tasks: every task result of every run, slimmed to what the Results pages use
// (the full list's passes, task results, pass counts by app). The judge's reasons come with a run's report.
import { handle, IMPORTED_MAX_AGE, rowsOrNull } from "../server/db.js";

// The page reads a missing field as it reads null or false, and a missing attempt as 1.
const lean = (row) => Object.fromEntries(Object.entries(row)
  .filter(([name, value]) => value !== null && value !== false && !(name === "attempt" && value === 1)));

export default function handler(req, res) {
  return handle(req, res, async () => {
    const rows = await rowsOrNull(
      `SELECT run_key, task, category, outcome, steps, seconds, cost_usd,
              result->>'stop_reason' AS stop_reason, (result->>'cut_off') = 'true' AS cut_off,
              (result->>'cost_estimated') = 'true' AS cost_estimated,
              -- What says whether a task of the full list has a score (isScored in app.js).
              result->>'status' AS status, result->>'score' AS score,
              result->>'judged_cause' AS judged_cause, result->>'failure_cause' AS failure_cause,
              -- Read through the row so this works before the import adds the column.
              COALESCE((to_jsonb(t)->>'attempt')::int, 1) AS attempt
         FROM bench_task_results t ORDER BY run_key, position`,
    );
    return { tasks: (rows ?? []).map(lean) };
  }, IMPORTED_MAX_AGE);
}
