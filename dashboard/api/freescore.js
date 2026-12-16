// GET /api/freescore: the nightly free score, one row per night, oldest first (KAN-248).
// Only the two summary blocks of each scorecard are sent (scenarios and replays), which is all the charts use.
import { db, handle } from "../server/db.js";

export default function handler(req, res) {
  return handle(res, async () => {
    // The table is made by the first import; before that (or before the read-only role has its grant) the tab is empty.
    const exists = await db().query("SELECT to_regclass('free_scores') IS NOT NULL AS ok");
    if (!exists.rows[0].ok) return { rows: [] };
    const { rows } = await db().query(
      `SELECT run_id::text AS run_id, created_at, git_sha, run_url, verdict, line, merges,
              jsonb_build_object('scenarios', scorecard->'scenarios', 'replays', scorecard->'replays') AS scorecard
         FROM free_scores ORDER BY created_at, run_id`,
    );
    return { rows };
  });
}
