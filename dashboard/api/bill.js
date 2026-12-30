// GET /api/bill: what Operon is charged each month (KAN-514). The typed bill comes from Global Config; the Google, Azure
// and Gemini costs the clouds billed come from the database (KAN-545) and replace the typed ones.
import { db, handle } from "../server/db.js";
import { readBill, withCloud } from "../server/bill.js";

const day = (value) => `to_char(${value} AT TIME ZONE 'UTC', 'YYYY-MM-DD')`;

async function readCloud() {
  if (!(process.env.DASHBOARD_DATABASE_URL || process.env.DATABASE_URL || process.env.POSTGRES_URL)) return null;
  // The tables are made by the first daily run that has a cloud set up.
  const exists = await db().query("SELECT to_regclass('cloud_costs') IS NOT NULL AS ok");
  if (!exists.rows[0]?.ok) return null;
  const [costs, others] = await Promise.all([
    db().query(
      `SELECT usage_month AS month, provider, service, sum(usd)::float8 AS usd,
              ${day("min(usage_start)")} AS first_day, ${day("max(usage_start)")} AS last_day,
              array_agg(DISTINCT ${day("usage_start")}) AS days,
              to_char(max(fetched_at) AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS fetched_at
         FROM cloud_costs GROUP BY usage_month, provider, service ORDER BY usage_month, provider, service`,
    ),
    // Only a note: without it the costs still show.
    db().query("SELECT usage_month AS month, provider, projects FROM cloud_other_projects").catch(() => ({ rows: [] })),
  ]);
  return { rows: costs.rows, others: others.rows };
}

const CLOUD_WAIT_MS = 5000;

// A database that never answers must not hold back the typed bill.
function within(ms, promise) {
  let timer;
  const late = new Promise((_, reject) => {
    timer = setTimeout(() => reject(Object.assign(new Error(), { name: "TimeoutError" })), ms);
  });
  return Promise.race([promise, late]).finally(() => clearTimeout(timer));
}

export default function handler(req, res) {
  return handle(res, async () => {
    // Each source is read by itself: either one failing leaves the other showing.
    let bill = null;
    let typedError;
    try {
      bill = await readBill();
    } catch (err) {
      typedError = err; // readBill logged why
    }
    const typed = bill ?? { configured: true, months: [], skipped: [] };
    try {
      const cloud = await within(CLOUD_WAIT_MS, readCloud());
      if (typedError && !cloud?.rows.length) throw typedError;
      const merged = cloud ? withCloud(typed, cloud.rows, cloud.others) : typed;
      return typedError ? { ...merged, typed_error: true } : merged;
    } catch (err) {
      if (err === typedError) throw err;
      // Only the code or the error's name: its message can name the database's user or host.
      console.error("Could not read the billed cloud costs:", err.code ?? err.name);
      if (typedError) throw typedError;
      return { ...typed, cloud_error: true };
    }
  });
}
