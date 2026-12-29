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

export async function readItems(connection) {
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
  if (value.note !== undefined && typeof value.note !== "string") return "note must be text";
  const notes = value.group_notes;
  if (notes !== undefined && !(isObject(notes) && Object.entries(notes).every(([g, t]) => GROUPS.includes(g) && typeof t === "string"))) {
    return `group_notes must give a text to ${GROUPS.join(", ")}`;
  }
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
    if (it.title !== undefined && !isText(it.title)) return `${where}: title must be a name`;
    const broken = (it.lines !== undefined && lineProblem(it.lines, "lines", it.usd, (n) => 0.005 * (n + 1))) ||
      (it.detail !== undefined && detailProblem(it.detail, it.usd));
    if (broken) return `${where}: ${broken}`;
    const id = JSON.stringify([it.group, it.item]);
    if (seen.has(id)) return `${where} is listed twice`;
    seen.add(id);
  }
  return null;
}

// An item's breakdown. When the item and every line have an amount, they must add up within `allowed` for rounding.
function lineProblem(lines, what, total, allowed) {
  if (!Array.isArray(lines) || !lines.length) return `${what} must be a list with at least one line`;
  const seen = new Set();
  for (const [i, line] of lines.entries()) {
    const where = `${what} ${i + 1}${isObject(line) && isText(line.name) ? ` (${line.name})` : ""}`;
    if (!isObject(line) || !isText(line.name)) return `${where} needs a name`;
    if (line.note !== undefined && typeof line.note !== "string") return `${where}: note must be text`;
    if (line.usd !== null && !Number.isFinite(line.usd)) return `${where}: usd must be a number or null`;
    if (line.explained !== undefined && typeof line.explained !== "boolean") return `${where}: explained must be true or false`;
    if (seen.has(line.name)) return `${where} is listed twice`;
    seen.add(line.name);
  }
  if (total === null || lines.some((line) => line.usd === null)) return null;
  const sum = lines.reduce((n, line) => n + line.usd, 0);
  // The small extra keeps a difference of exactly the allowance from failing on floating point.
  return Math.abs(sum - total) > allowed(lines.length) + 1e-9 ? `${what} do not add up to the item's amount` : null;
}

function detailProblem(detail, total) {
  if (!isObject(detail) || !isText(detail.title)) return "detail needs a title and lines";
  return lineProblem(detail.lines, "detail lines", total, () => 0.01);
}

// Only the fields named here reach the page; an optional one that is absent stays absent.
const optional = (fields) => Object.fromEntries(Object.entries(fields).filter(([, v]) => v !== undefined));
const knownLine = ({ name, note, usd }) => ({ name, usd, ...optional({ note }) });

function known({ month, updated_at, cap_usd, note, group_notes, items }) {
  return {
    month, updated_at, cap_usd,
    ...optional({ note, group_notes }),
    items: items.map(({ group, item, usd, basis, counted, note = "", title, lines, detail }) => ({
      group, item, usd, basis, counted, note,
      ...optional({
        title,
        lines: lines?.map(knownLine),
        detail: detail && { title: detail.title, lines: detail.lines.map((l) => ({ ...knownLine(l), ...optional({ explained: l.explained }) })) },
      }),
    })),
  };
}

// ---------- the billed cloud cost (KAN-545, evals/cloud_bill.py) ----------

const PROVIDERS = {
  google: { name: "Google Cloud", records: "Google's billing records" },
  azure: { name: "Azure", records: "Azure's cost records" },
};
// Gemini is already listed under Model APIs.
const GEMINI = new Set(["Gemini API", "Generative Language API"]);
// A month nobody typed yet gets Vickey's monthly cap for paid use (docs/CLAUDE-CODE-REFERENCE.md, "$100/month cap").
const CLOUD_ONLY_CAP_USD = 100;
const MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

const cents = (usd) => Math.round(usd * 100) / 100;
const dayName = (day) => `${MONTH_NAMES[Number(day.slice(5, 7)) - 1]} ${Number(day.slice(8, 10))}`;

// The export fills in over days, and can leave holes. A month's records are complete when they hold every day from
// the 1st through its last day, or through 3 days (the normal lag) before today, whichever is earlier. Today, not the
// newest fetch: a daily job that stops must not leave a part of a month passing as complete.
const DAY_MS = 86_400_000;
const LAG_DAYS = 3;

function complete(month, rows) {
  const [year, number] = month.split("-").map(Number);
  const end = Math.min(Date.UTC(year, number, 0), Date.now() - LAG_DAYS * DAY_MS);
  let day = Date.UTC(year, number - 1, 1);
  if (end < day) return false; // too early to show anything complete
  const days = new Set(rows.flatMap((r) => r.days));
  for (; day <= end; day += DAY_MS) if (!days.has(new Date(day).toISOString().slice(0, 10))) return false;
  return true;
}

function billedItem(provider, rows, left, whole) {
  const { name, records } = PROVIDERS[provider];
  const counted = rows.filter((r) => !(provider === "google" && GEMINI.has(r.service)));
  const lines = counted.filter((r) => cents(r.usd) !== 0).map((r) => ({ name: r.service || "Other", usd: cents(r.usd) }));
  const first = rows.map((r) => r.first_day).sort()[0];
  const last = rows.map((r) => r.last_day).sort().at(-1);
  const note = [
    `From ${records}, ${dayName(first)} to ${dayName(last)}.`,
    "Use paid by credit is counted in full.",
    left ? `${left} other project${left === 1 ? "" : "s"} not counted.` : "",
    whole ? "" : "Not all days are in yet.",
  ].filter(Boolean).join(" ");
  return {
    group: "Cloud", item: name, usd: cents(counted.reduce((n, r) => n + r.usd, 0)), basis: "billed", counted: true, note,
    ...(lines.length ? { lines } : {}),
  };
}

// The typed bill with each provider's typed Cloud items replaced, in the months its billed records are complete, by
// one item. A month with nothing typed for that provider shows the billed item whatever its records hold, and says so
// when they are not complete. `updated_at` moves only for a billed item, not for a note on a typed one.
// `rows` are {month, provider, service, usd, first_day, last_day, days, fetched_at}; `others` {month, provider, projects}.
export function withCloud(bill, rows, others = []) {
  if (!rows.length) return bill;
  const months = new Map(bill.months.map((m) => [m.month, m]));
  for (const key of new Set(rows.map((r) => r.month))) {
    const mine = rows.filter((r) => r.month === key);
    const fetched = mine.map((r) => r.fetched_at).sort().at(-1);
    const month = months.get(key) ?? { month: key, updated_at: fetched, cap_usd: CLOUD_ONLY_CAP_USD, items: [] };
    let items = month.items;
    let billed = false;
    for (const provider of Object.keys(PROVIDERS)) {
      const records = mine.filter((r) => r.provider === provider);
      // Nothing but Gemini (listed under Model APIs) is no record of the cloud cost: what was typed stays.
      if (!records.some((r) => !(provider === "google" && GEMINI.has(r.service)))) continue;
      const typed = (i) => i.group === "Cloud" && i.item.startsWith(PROVIDERS[provider].name);
      const at = items.findIndex(typed);
      // Records with days missing are only a part of the month: a typed amount stays.
      const whole = complete(key, records);
      if (at >= 0 && !whole) {
        const start = records.map((r) => r.first_day).sort()[0];
        const why = start > `${key}-01` ? `start ${dayName(start)}` : "are not complete yet";
        const said = `${PROVIDERS[provider].records} ${why}, so the typed amount stays.`;
        items = items.map((i) => (typed(i) ? { ...i, note: [i.note, said].filter(Boolean).join(" ") } : i));
        continue;
      }
      const left = others.find((o) => o.month === key && o.provider === provider)?.projects;
      const kept = items.filter((i) => !typed(i));
      kept.splice(at < 0 ? kept.length : at, 0, billedItem(provider, records, left, whole));
      items = kept;
      billed = true;
    }
    if (items === month.items) continue;
    const newer = billed && Date.parse(fetched) > Date.parse(month.updated_at) ? fetched : month.updated_at;
    months.set(key, { ...month, updated_at: newer, items });
  }
  return { ...bill, months: [...months.values()].sort((a, b) => b.month.localeCompare(a.month)) };
}
