// GET /api/runcosts: what each paid workflow run cost (KAN-521, KAN-543): its VM time and list price, and what the
// model cost of its reports may lack. One row per workflow run; the page never needs the jobs list.
// `billed_vm_usd` is the VM cost Google billed for the run, once its records reach far enough (KAN-545).
// `lost` adds what each run's lost model calls cost (server/lostcalls.js, table lost_calls).
import { db, handle } from "../server/db.js";
import { readLost } from "../server/lostcalls.js";

// Read by itself: without it the estimates still show.
async function withBilled(rows) {
  try {
    const found = await db().query("SELECT run_id::text AS run_id, vm_usd AS billed_vm_usd FROM cloud_run_costs");
    const billed = new Map(found.rows.map((r) => [r.run_id, r.billed_vm_usd]));
    return rows.map((r) => (billed.has(r.run_id) ? { ...r, billed_vm_usd: billed.get(r.run_id) } : r));
  } catch (err) {
    console.error("Could not read the billed VM costs:", err.code ?? err.name);
    return rows;
  }
}

async function readRuns() {
  // The table is made by the first import of a run's cost; before that the page shows the VM cost as unknown.
  const exists = await db().query(
    "SELECT to_regclass('run_costs') IS NOT NULL AS ok, to_regclass('cloud_run_costs') IS NOT NULL AS billed",
  );
  if (!exists.rows[0].ok) return [];
  const billed = exists.rows[0].billed;
  const { rows } = await db().query(
    `SELECT run_id::text AS run_id, run_url, created_at, conclusion, vm, vm_seconds, vm_usd_per_hour, vm_cost_usd,
            model_cost_gaps, detail
       FROM run_costs ORDER BY created_at, run_id`,
  );
  return billed ? withBilled(rows) : rows;
}

export default function handler(req, res) {
  return handle(res, async () => {
    const [runs, lost] = await Promise.all([readRuns(), readLost()]);
    return { runs, lost };
  });
}
