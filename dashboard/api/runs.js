// GET /api/runs: every benchmark run with its summary and config, oldest first.
import { handle, IMPORTED_MAX_AGE, rowsOrNull, STAMP } from "../server/db.js";

export default function handler(req, res) {
  return handle(req, res, async () => {
    // The newest import time comes on every row, in the same query.
    const rows = (await rowsOrNull(
      `SELECT key, suite, mode, ${STAMP} AS started_at, judge_model, summary, config, max(imported_at) OVER () AS latest
         FROM bench_runs ORDER BY started_at, key`,
    )) ?? [];
    return { generated_at: rows[0]?.latest ?? null, runs: rows.map(({ latest, ...run }) => run) };
  }, IMPORTED_MAX_AGE);
}
