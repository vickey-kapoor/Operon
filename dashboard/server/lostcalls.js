// What a paid workflow run's lost model calls cost, compared later with the provider's own usage report (KAN-543):
// the database table lost_calls (dashboard/schema/typed_costs.sql). An entry with usd 0 means nothing was missing.
import { typedRows, WAIT_MS, within } from "./db.js";

const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);

// Why an entry is skipped, or null. A reason never repeats an amount.
function problem(id, entry) {
  if (!/^\d+$/.test(id)) return "the key is not a workflow run id";
  if (!isObject(entry)) return "the value is not an object";
  const { usd, count, note } = entry;
  if (!Number.isInteger(count) || count < 0) return "count must be a whole number, 0 or more";
  if (!Number.isFinite(usd) || usd < 0) return "usd must be a number, 0 or more";
  if ((usd === 0) !== (count === 0)) return "usd and count must be 0 together";
  if (note !== undefined && typeof note !== "string") return "note must be text";
  return null;
}

// {workflow run id: {usd, count, note?}}. Never throws: without the table the page shows what it counted itself.
export async function readLost() {
  let rows;
  try {
    rows = await within(WAIT_MS, typedRows("lost_calls", "SELECT run_id, entry FROM lost_calls"));
  } catch (err) {
    console.error("Could not read the lost calls:", err.code ?? err.name);
    return {};
  }
  const lost = {};
  for (const { run_id: id, entry } of rows ?? []) {
    const reason = problem(id, entry);
    if (reason) console.error(`lost_calls: run ${id} is skipped: ${reason}`);
    else lost[id] = { usd: entry.usd, count: entry.count, ...(entry.note === undefined ? {} : { note: entry.note }) };
  }
  return lost;
}
