// The monthly bill, typed into Vercel Global Config as one key per month (bill_2026-12). GLOBAL_CONFIG is that
// store's connection string; its token is a secret, so neither is ever logged or sent to the page.
const KEY = /^bill_(\d{4}-(0[1-9]|1[0-2]))$/;
export const GROUPS = ["Model APIs", "Cloud", "Other"];
export const BASES = ["billed", "estimated", "from you", "free plan", "unknown"];
const DATE_TIME = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2})$/;

const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const isText = (v) => typeof v === "string" && v.trim() !== "";

export async function readBill(connection = process.env.GLOBAL_CONFIG) {
  if (!connection?.trim()) return { configured: false, months: [], skipped: [] };
  const months = [];
  const skipped = [];
  const entries = Object.entries(await readItems(connection.trim())).filter(([key]) => KEY.test(key));
  for (const [key, value] of entries.sort(([a], [b]) => b.localeCompare(a))) {
    const month = key.match(KEY)[1];
    const reason = problem(value, month);
    if (reason) skipped.push({ month, reason });
    else months.push(known(value));
  }
  return { configured: true, months, skipped };
}

async function readItems(connection) {
  let status;
  try {
    const url = new URL(connection);
    const token = url.searchParams.get("token");
    if (url.protocol !== "https:" || !token) throw new TypeError();
    const response = await fetch(`${url.origin}${url.pathname.replace(/\/+$/, "")}/items`, {
      headers: { Authorization: `Bearer ${token}` },
      signal: AbortSignal.timeout(5000),
    });
    status = response.status;
    if (response.ok) {
      const items = await response.json();
      if (isObject(items)) return items;
    }
    throw new Error();
  } catch (err) {
    // Only the status or the error's name: its message can hold the connection string.
    console.error("Could not read the bill storage:", status ?? err.name);
    throw Object.assign(new Error("Could not read the bill storage"), { status: 502 });
  }
}

// Why a month is left out, or null. A reason never repeats an amount.
function problem(value, month) {
  if (!isObject(value)) return "the value is not an object";
  if (value.month !== month) return "month does not match its key";
  const at = value.updated_at;
  if (typeof at !== "string" || !DATE_TIME.test(at) || Number.isNaN(Date.parse(at))) return "updated_at is not an ISO date-time";
  if (!Number.isFinite(value.cap_usd) || value.cap_usd <= 0) return "cap_usd must be a number above 0";
  if (!Array.isArray(value.items) || !value.items.length) return "items must be a list with at least one cost";
  const seen = new Set();
  for (const [i, it] of value.items.entries()) {
    const where = `item ${i + 1}${isObject(it) && isText(it.item) ? ` (${it.item})` : ""}`;
    if (!isObject(it)) return `${where} is not an object`;
    if (!GROUPS.includes(it.group)) return `${where}: group must be ${GROUPS.join(", ")}`;
    if (!isText(it.item)) return `${where}: item needs a name`;
    if (it.usd !== null && !Number.isFinite(it.usd)) return `${where}: usd must be a number or null`;
    if (!BASES.includes(it.basis)) return `${where}: basis must be ${BASES.join(", ")}`;
    if (it.basis === "unknown" && it.usd !== null) return `${where}: basis unknown needs usd null`;
    if (typeof it.counted !== "boolean") return `${where}: counted must be true or false`;
    if (it.note !== undefined && typeof it.note !== "string") return `${where}: note must be text`;
    const id = JSON.stringify([it.group, it.item]);
    if (seen.has(id)) return `${where} is listed twice`;
    seen.add(id);
  }
  return null;
}

function known({ month, updated_at, cap_usd, items }) {
  return {
    month, updated_at, cap_usd,
    items: items.map(({ group, item, usd, basis, counted, note = "" }) => ({ group, item, usd, basis, counted, note })),
  };
}
