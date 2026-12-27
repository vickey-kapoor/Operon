// GET /api/tasks: every task result of every run, slimmed to what the charts use
// (task history and its likely cause, pass rate by category, wasted spend, priciest tasks).
import { db, handle, tablesExist } from "../server/db.js";

export default function handler(req, res) {
  return handle(res, async () => {
    if (!(await tablesExist())) return { tasks: [] };
    const { rows } = await db().query(
      `SELECT run_key, task, category, outcome, steps, seconds, cost_usd, judge_cost_usd,
              result->>'stop_reason' AS stop_reason, (result->>'cut_off') = 'true' AS cut_off,
              (result->>'cost_estimated') = 'true' AS cost_estimated,
              -- What says whether a task of the full list has a score (isScored in app.js).
              result->>'status' AS status, result->>'score' AS score,
              result->>'judged_cause' AS judged_cause, result->>'failure_cause' AS failure_cause,
              -- Only misses need a reason (the "likely cause" column).
              CASE WHEN outcome <> 'success' THEN result->>'judge_reason' END AS judge_reason,
              -- Read through the row so this works before the import adds the column.
              COALESCE((to_jsonb(t)->>'attempt')::int, 1) AS attempt
         FROM bench_task_results t ORDER BY run_key, position`,
    );
    return { tasks: rows };
  });
}
