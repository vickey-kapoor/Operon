// What a paid workflow run's lost model calls cost, compared later with the provider's own usage report (KAN-543):
// the key run_lost_calls in the Global Config store that holds the bill. An entry with usd 0 means nothing was missing.
import { readItems } from "./bill.js";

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

// {workflow run id: {usd, count, note?}}. Never throws: without the store the page shows what it counted itself.
export async function readLost(connection = process.env.GLOBAL_CONFIG) {
  if (!connection?.trim()) return {};
  let value;
  try {
    value = (await readItems(connection.trim())).run_lost_calls;
  } catch {
    return {}; // readItems logged why
  }
  if (value === undefined) return {};
  if (!isObject(value) || !isObject(value.runs)) {
    console.error("run_lost_calls is skipped: it has no object of runs");
    return {};
  }
  const lost = {};
  for (const [id, entry] of Object.entries(value.runs)) {
    const reason = problem(id, entry);
    if (reason) console.error(`run_lost_calls: run ${id} is skipped: ${reason}`);
    else lost[id] = { usd: entry.usd, count: entry.count, ...(entry.note === undefined ? {} : { note: entry.note }) };
  }
  return lost;
}
