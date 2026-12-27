// GET /api/runcosts: what each paid workflow run cost (KAN-521, KAN-543): its VM time and list price, and what the
// model cost of its reports may lack. One row per workflow run; the page never needs the jobs list.
import { db, handle } from "../server/db.js";

export default function handler(req, res) {
  return handle(res, async () => {
    // The table is made by the first import of a run's cost; before that the page shows the VM cost as unknown.
    const exists = await db().query("SELECT to_regclass('run_costs') IS NOT NULL AS ok");
    if (!exists.rows[0].ok) return { runs: [] };
    const { rows } = await db().query(
      `SELECT run_id::text AS run_id, run_url, created_at, conclusion, vm, vm_seconds, vm_usd_per_hour, vm_cost_usd,
              model_cost_gaps, detail
         FROM run_costs ORDER BY created_at, run_id`,
    );
    return { runs: rows };
  });
}
