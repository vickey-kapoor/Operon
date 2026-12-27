// GET /api/bill: what Operon is charged each month (KAN-514). The typed bill comes from Global Config; the Google and
// Azure costs the clouds billed come from the database (KAN-545) and replace the typed ones.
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
              to_char(max(fetched_at) AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS fetched_at
         FROM cloud_costs GROUP BY usage_month, provider, service ORDER BY usage_month, provider, service`,
    ),
    db().query("SELECT usage_month AS month, provider, projects FROM cloud_other_projects"),
  ]);
  return { rows: costs.rows, others: others.rows };
}

export default function handler(req, res) {
  return handle(res, async () => {
    const bill = await readBill();
    try {
      const cloud = await readCloud();
      return cloud ? withCloud(bill, cloud.rows, cloud.others) : bill;
    } catch (err) {
      // Only the code or the error's name: its message can name the database's user or host.
      console.error("Could not read the billed cloud costs:", err.code ?? err.name);
      return { ...bill, cloud_error: true };
    }
  });
}
