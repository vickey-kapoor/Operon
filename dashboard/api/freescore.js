// GET /api/freescore: the nightly free score, one row per night, oldest first (KAN-248).
// Only the two summary blocks of each scorecard are sent (scenarios and replays); the page does not read them.
import { handle, IMPORTED_MAX_AGE, rowsOrNull } from "../server/db.js";

export default function handler(req, res) {
  return handle(req, res, async () => {
    // The table is made by the first import; before that the tab is empty.
    const rows = await rowsOrNull(
      `SELECT run_id::text AS run_id, created_at, git_sha, run_url, verdict, line, merges,
              jsonb_build_object('scenarios', scorecard->'scenarios', 'replays', scorecard->'replays') AS scorecard
         FROM free_scores ORDER BY created_at, run_id`,
    );
    return { rows: rows ?? [] };
  }, IMPORTED_MAX_AGE);
}
