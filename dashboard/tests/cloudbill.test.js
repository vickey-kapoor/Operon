// KAN-545: the billed Google and Azure cost on /api/bill and /api/runcosts, against a fake database.
// No network. All amounts are made up.
import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
import pg from "pg";
import bill from "../api/bill.js";
import runcosts from "../api/runcosts.js";

const noTable = () => Object.assign(new Error("relation does not exist"), { code: "42P01" });
const real = { error: console.error, query: pg.Pool.prototype.query, env: { ...process.env }, now: Date.now };
let typed; // the rows of typed_bill, as {month: value}
let typedFails; // whether reading typed_bill fails
let tables; // which tables exist
let cloud; // rows of cloud_costs, grouped as the route asks
let others;
let logged;
let today; // what Date.now() says
let fail;
let failOn; // a pattern: only queries matching it fail

beforeEach(() => {
  typed = {};
  typedFails = false;
  tables = true;
  cloud = [];
  others = [];
  logged = [];
  today = "2026-12-27T12:00:00Z";
  Date.now = () => Date.parse(today);
  fail = false;
  failOn = null;
  process.env.DASHBOARD_DATABASE_URL = "postgres://dashboard_ro:pw@example.invalid/db";
  console.error = (...args) => logged.push(args.map(String).join(" "));
  pg.Pool.prototype.query = async (sql) => {
    // The typed table is apart from the billed ones, so `tables`, `fail` and `failOn` do not touch it.
    if (/typed_bill|lost_calls/.test(sql)) {
      if (typedFails) throw Object.assign(new Error("permission denied for dashboard_ro"), { code: "42501" });
      return { rows: /typed_bill/.test(sql) ? Object.entries(typed).map(([month, value]) => ({ month, value })) : [] };
    }
    if (fail || failOn?.test(sql)) throw Object.assign(new Error("password authentication failed for dashboard_ro"), { code: "28P01" });
    if (!tables && /FROM cloud_/.test(sql)) throw noTable();
    if (/FROM cloud_costs/.test(sql)) return { rows: cloud };
    if (/FROM cloud_other_projects/.test(sql)) return { rows: others };
    if (/FROM cloud_run_costs/.test(sql)) return { rows: [{ run_id: "7", billed_vm_usd: 0.3 }] };
    return { rows: [{ run_id: "7", vm_cost_usd: 0.2 }] };
  };
});
afterEach(() => {
  console.error = real.error;
  pg.Pool.prototype.query = real.query;
  process.env = { ...real.env };
  Date.now = real.now;
});

async function call(handler) {
  const res = { setHeader() {}, end(text) { this.text = text; } };
  await handler({ url: "/api/bill" }, res);
  return { status: res.statusCode, body: JSON.parse(res.text) };
}

const item = (group, name, usd, over) => ({ group, item: name, usd, basis: "from you", counted: true, note: "made up", ...over });
const december = () => ({
  month: "2026-12", updated_at: "2026-12-10T00:00:00Z", cap_usd: 80,
  items: [item("Model APIs", "Gemini", 3), item("Cloud", "Google Cloud VM", 4), item("Cloud", "Google Cloud disk", 5),
    item("Cloud", "Azure", 6), item("Cloud", "Example cloud", 7)],
});
// The UTC days from `first` through `last`, as the route's `days`.
const span = (first, last) => Array.from({ length: (Date.parse(last) - Date.parse(first)) / 86_400_000 + 1 },
  (_, i) => new Date(Date.parse(first) + i * 86_400_000).toISOString().slice(0, 10));
const row = (provider, service, usd, over) => {
  const r = { month: "2026-12", provider, service, usd, first_day: "2026-12-01", last_day: "2026-12-26",
    fetched_at: "2026-12-27T10:11:00Z", ...over };
  return { days: span(r.first_day, r.last_day), ...r };
};

test("the billed cost replaces the typed items of that provider, one line per service, without the Gemini API", async () => {
  typed = { "2026-12": december() };
  cloud = [row("google", "Compute Engine", 1.234), row("google", "Gemini API", 50),
    row("google", "Generative Language API", 60), row("google", "Networking", 0.5, { first_day: "2026-12-03" })];
  others = [{ month: "2026-12", provider: "google", projects: 2 }];
  const { status, body } = await call(bill);
  assert.equal(status, 200);
  const [month] = body.months;
  assert.deepEqual(month.items.map((i) => i.item), ["Gemini", "Google Cloud", "Azure", "Example cloud"]);
  const google = month.items[1];
  assert.deepEqual([google.group, google.usd, google.basis, google.counted], ["Cloud", 1.73, "billed", true]);
  assert.deepEqual(google.lines, [{ name: "Compute Engine", usd: 1.23 }, { name: "Networking", usd: 0.5 }]);
  assert.equal(google.note, "From Google's billing records, Dec 1 to Dec 26. Use paid by credit is counted in full. 2 other projects not counted.");
  assert.equal(month.items[2].usd, 6); // Azure has no data, so what was typed stays
  assert.equal(month.cap_usd, 80);
  assert.equal(month.updated_at, "2026-12-27T10:11:00Z");
  assert.equal(body.cloud_error, undefined);
});

test("a month with billed data and nothing typed still shows, and months stay newest first", async () => {
  cloud = [row("azure", "Storage", 2, { month: "2027-01", first_day: "2027-01-01", last_day: "2027-01-02" })];
  const { body } = await call(bill);
  assert.deepEqual(body.months.map((m) => [m.month, m.cap_usd, m.items.map((i) => i.item)]), [["2027-01", 100, ["Azure"]]]);
  assert.match(body.months[0].items[0].note, /^From Azure's cost records, Jan 1 to Jan 2\./);
});

test("before the table exists the typed bill is sent as it is", async () => {
  typed = { "2026-12": december() };
  tables = false;
  const { body } = await call(bill);
  assert.deepEqual(body.months, [december()]);
  assert.equal(body.cloud_error, undefined);
});

test("a database error leaves the typed bill and says so, without the error's words", async () => {
  typed = { "2026-12": december() };
  fail = true;
  const { status, body } = await call(bill);
  assert.equal(status, 200);
  assert.deepEqual(body.months, [december()]);
  assert.equal(body.cloud_error, true);
  assert.ok(!logged.join(" ").includes("password"), logged.join(" "));
});

test("runcosts sends each run's billed VM cost, and works before that table exists", async () => {
  let asked = [];
  const answer = pg.Pool.prototype.query;
  pg.Pool.prototype.query = async (sql) => { asked.push(sql); return answer(sql); };
  assert.equal((await call(runcosts)).body.runs[0].billed_vm_usd, 0.3);
  assert.ok(asked.some((q) => /cloud_run_costs/.test(q)));
  assert.equal(asked.length, 3); // run_costs, cloud_run_costs, lost_calls
  pg.Pool.prototype.query = async (sql) => {
    if (/cloud_run_costs/.test(sql)) throw noTable();
    return answer(sql);
  };
  const { status, body } = await call(runcosts);
  assert.equal(status, 200);
  assert.deepEqual(body.runs, [{ run_id: "7", vm_cost_usd: 0.2 }]);
  assert.deepEqual(logged, []);
});

test("without the typed bill the billed cloud costs still show, and the answer says what is missing", async () => {
  typedFails = true;
  cloud = [row("google", "Compute Engine", 2)];
  const { status, body } = await call(bill);
  assert.equal(status, 200);
  assert.equal(body.typed_error, true);
  assert.deepEqual(body.months.map((m) => [m.month, m.items.map((i) => i.usd)]), [["2026-12", [2]]]);
});

test("without the typed bill and with no cloud records the old error stays", async () => {
  typedFails = true;
  for (const setUp of [() => {}, () => { tables = false; }, () => { fail = true; }]) {
    setUp();
    const { status, body } = await call(bill);
    assert.equal(status, 502);
    assert.deepEqual(body, { error: "Could not read the bill storage" });
  }
});

test("the note about other projects failing does not hide the billed costs", async () => {
  cloud = [row("google", "Compute Engine", 2)];
  failOn = /cloud_other_projects/;
  const { body } = await call(bill);
  assert.equal(body.months[0].items[0].usd, 2);
  assert.equal(body.cloud_error, undefined);
});

test("a database that never answers leaves the typed bill", async (t) => {
  typed = { "2026-12": december() };
  const answerTyped = pg.Pool.prototype.query;
  pg.Pool.prototype.query = (sql) => (/typed_bill/.test(sql) ? answerTyped(sql) : new Promise(() => {}));
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const answer = call(bill);
  let done = false;
  answer.then(() => { done = true; });
  for (let i = 0; i < 20 && !done; i++) {
    await new Promise((resolve) => setImmediate(resolve));
    t.mock.timers.tick(10_000);
  }
  assert.ok(done, "the request never answered");
  const { body } = await answer;
  assert.deepEqual(body.months, [december()]);
  assert.equal(body.cloud_error, true);
});

test("a typed read that never answers leaves the billed costs, and says what is missing", async (t) => {
  cloud = [row("google", "Compute Engine", 2)];
  const answerCloud = pg.Pool.prototype.query;
  pg.Pool.prototype.query = (sql) => (/typed_bill/.test(sql) ? new Promise(() => {}) : answerCloud(sql));
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const answer = call(bill);
  await new Promise((resolve) => setImmediate(resolve));
  t.mock.timers.tick(5000);
  const { body } = await answer;
  assert.equal(body.typed_error, true);
  assert.equal(body.cloud_error, undefined);
  assert.deepEqual(body.months[0].items.map((i) => i.usd), [2]);
});

test("a month whose only Google records are Gemini keeps what was typed", async () => {
  typed = { "2026-12": december() };
  cloud = [row("google", "Gemini API", 9)];
  const { body } = await call(bill);
  assert.deepEqual(body.months[0].items.slice(1), december().items.slice(1));
  assert.equal(body.months[0].group_notes, undefined);
});

test("runcosts still sends the estimates when the billed table cannot be read", async () => {
  failOn = /FROM cloud_run_costs/;
  const { status, body } = await call(runcosts);
  assert.equal(status, 200);
  assert.equal(body.runs[0].vm_cost_usd, 0.2);
});

test("records that start after day 1 do not replace a typed amount, and the note says when they start", async () => {
  typed = { "2026-12": december() };
  cloud = [row("google", "Compute Engine", 1, { first_day: "2026-12-09" }), row("azure", "Storage", 2)];
  const [month] = (await call(bill)).body.months;
  assert.deepEqual(month.items.map((i) => [i.item, i.usd]), [["Gemini", 3], ["Google Cloud VM", 4],
    ["Google Cloud disk", 5], ["Azure", 2], ["Example cloud", 7]]);
  assert.equal(month.items[1].note, "made up Google's billing records start Dec 9, so the typed amount stays.");
  assert.equal(month.items[0].note, "made up"); // Model APIs is not a Cloud item
});

test("records that start after day 1 still show in a month with no typed amount of that provider", async () => {
  typed = { "2026-12": { ...december(), items: [item("Model APIs", "Example model", 3)] } };
  cloud = [row("google", "Compute Engine", 1, { first_day: "2026-12-09" })];
  const [month] = (await call(bill)).body.months;
  assert.deepEqual(month.items.map((i) => [i.item, i.usd]), [["Example model", 3], ["Google Cloud", 1]]);
  assert.match(month.items[1].note, / Not all days are in yet\.$/);
});

test("records that start before the month's first day are not a part of it", async () => {
  typed = { "2026-12": december() };
  cloud = [row("google", "Compute Engine", 1, { first_day: "2026-11-30" })];
  const [month] = (await call(bill)).body.months;
  assert.deepEqual(month.items.map((i) => [i.item, i.usd]), [["Gemini", 3], ["Google Cloud", 1],
    ["Azure", 6], ["Example cloud", 7]]);
});

const NOT_COMPLETE = "made up Google's billing records are not complete yet, so the typed amount stays.";

// The typed December bill's Google items after these records: the billed one, or the two typed ones.
async function google(rows) {
  typed = { "2026-12": december() };
  cloud = rows;
  const [month] = (await call(bill)).body.months;
  return month.items.filter((i) => i.group === "Cloud" && i.item.startsWith("Google Cloud"));
}
const kept = (items) => assert.deepEqual(items.map((i) => [i.usd, i.note]), [[4, NOT_COMPLETE], [5, NOT_COMPLETE]]);
const replaced = (items) => assert.deepEqual(items.map((i) => i.basis), ["billed"]);

test("records that stop early keep the typed amount", async () => {
  kept(await google([row("google", "Compute Engine", 1, { last_day: "2026-12-03" })]));
});

test("a hole in the middle keeps the typed amount, and other services' days fill it", async () => {
  const holed = row("google", "Compute Engine", 1, { days: [...span("2026-12-01", "2026-12-03"), ...span("2026-12-20", "2026-12-26")] });
  kept(await google([holed]));
  replaced(await google([holed, row("google", "Gemini API", 9, { days: span("2026-12-04", "2026-12-19") })]));
});

test("the normal lag of a few days still replaces the typed amount, and one day more does not", async () => {
  replaced(await google([row("google", "Compute Engine", 1, { last_day: "2026-12-24" })]));
  kept(await google([row("google", "Compute Engine", 1, { last_day: "2026-12-23" })]));
});

test("a finished month needs its last day", async () => {
  today = "2027-01-20T12:00:00Z";
  const later = { fetched_at: "2027-01-20T10:11:00Z" };
  kept(await google([row("google", "Compute Engine", 1, { ...later, last_day: "2026-12-30" })]));
  replaced(await google([row("google", "Compute Engine", 1, { ...later, last_day: "2026-12-31" })]));
});

test("in the month's first days, before any day is due, the typed amount stays", async () => {
  today = "2026-12-03T12:00:00Z";
  kept(await google([row("google", "Compute Engine", 1, { last_day: "2026-12-02", fetched_at: "2026-12-03T10:11:00Z" })]));
});

test("the route asks the database for each group's distinct UTC usage days", async () => {
  const asked = [];
  const answer = pg.Pool.prototype.query;
  pg.Pool.prototype.query = async (sql) => { asked.push(sql); return answer(sql); };
  await call(bill);
  assert.match(asked.join(" "), /array_agg\(DISTINCT to_char\(usage_start AT TIME ZONE 'UTC', 'YYYY-MM-DD'\)\) AS days/);
});

test("a daily job that stopped does not leave a part of the month passing as complete", async () => {
  const stale = row("google", "Compute Engine", 1, { last_day: "2026-12-07", fetched_at: "2026-12-10T10:11:00Z" });
  today = "2026-12-10T12:00:00Z";
  replaced(await google([stale]));
  today = "2026-12-27T12:00:00Z";
  kept(await google([stale]));
});

test("complete records with nothing typed do not say days are missing", async () => {
  cloud = [row("google", "Compute Engine", 1)];
  const [month] = (await call(bill)).body.months;
  assert.ok(!month.items[0].note.includes("Not all days"), month.items[0].note);
});

test("a note on a typed amount does not move the month's updated_at, a billed item does", async () => {
  typed = { "2026-12": december() };
  cloud = [row("google", "Compute Engine", 1, { last_day: "2026-12-03" })];
  assert.equal((await call(bill)).body.months[0].updated_at, "2026-12-10T00:00:00Z");
  cloud.push(row("azure", "Storage", 2));
  assert.equal((await call(bill)).body.months[0].updated_at, "2026-12-27T10:11:00Z");
});

// The typed December bill with this Gemini item, after these records.
async function gemini(typedItem, rows = [row("google", "Gemini API", 6), row("google", "Generative Language API", 4)]) {
  typed = { "2026-12": { ...december(), items: [item("Model APIs", "Gemini", 3, typedItem), item("Model APIs", "Example model", 2)] } };
  cloud = rows;
  const { body } = await call(bill);
  assert.deepEqual(body.skipped, []); // a typed breakdown must add up to its typed amount, or the month is left out
  return body.months[0];
}
const part = (name, usd) => ({ name, usd });

test("complete records replace the typed Gemini item with the billed amount, keeping its title", async () => {
  const month = await gemini({ title: "Gemini, made up" });
  assert.deepEqual(month.items.map((i) => i.item), ["Gemini", "Example model"]);
  assert.deepEqual(month.items[0], {
    group: "Model APIs", item: "Gemini", usd: 10, basis: "billed", counted: true, title: "Gemini, made up",
    note: "From Google's billing records, Dec 1 to Dec 26. Use paid by credit is counted in full.",
  });
  assert.equal(month.updated_at, "2026-12-27T10:11:00Z");
});

test("an unknown typed Gemini amount is replaced by the billed one", async () => {
  const month = await gemini({ usd: null, basis: "unknown" });
  assert.deepEqual([month.items[0].usd, month.items[0].basis], [10, "billed"]);
});

test("records that are not complete keep the typed Gemini item and say why", async () => {
  const month = await gemini({}, [row("google", "Gemini API", 6, { last_day: "2026-12-03" })]);
  assert.deepEqual([month.items[0].usd, month.items[0].note], [3, NOT_COMPLETE]);
  assert.equal(month.updated_at, "2026-12-10T00:00:00Z");
});

test("Google records with no Gemini service leave the typed Gemini item as it was", async () => {
  const month = await gemini({}, [row("google", "Compute Engine", 1)]);
  assert.deepEqual(month.items[0], item("Model APIs", "Gemini", 3));
});

test("typed Gemini lines stay with one line for the rest, and none for under half a cent", async () => {
  const lines = [part("Example run", 4), part("Example other run", 2.5)];
  assert.deepEqual((await gemini({ usd: 6.5, lines })).items[0].lines, [...lines, part("Other Gemini use", 3.5)]);
  for (const usd of [6, 6.004, 5.996]) {
    const near = [part("Example run", 4), part("Example other run", usd)];
    assert.deepEqual((await gemini({ usd: 10, lines: near })).items[0].lines, near);
  }
});

test("typed Gemini lines above the billed amount, or with an unknown amount, are dropped", async () => {
  assert.equal((await gemini({ usd: 10.01, lines: [part("Example run", 10.01)] })).items[0].lines, undefined);
  const unknown = [part("Example run", 1), part("Example other run", null)];
  assert.equal((await gemini({ lines: unknown })).items[0].lines, undefined);
});

test("a typed Gemini detail stays only while it adds up to the billed amount", async () => {
  const detail = (usd) => ({ title: "Made up", lines: [part("Example run", usd)] });
  assert.deepEqual((await gemini({ usd: 10, detail: detail(10) })).items[0].detail, detail(10));
  assert.equal((await gemini({ detail: detail(3) })).items[0].detail, undefined);
  assert.equal((await gemini({ detail: detail(null) })).items[0].detail, undefined);
});

test("a month with Gemini records and nothing typed shows a billed Gemini item", async () => {
  cloud = [row("google", "Gemini API", 6)];
  let [month] = (await call(bill)).body.months;
  assert.deepEqual(month.items.map((i) => [i.group, i.item, i.usd, i.basis]), [["Model APIs", "Gemini", 6, "billed"]]);
  cloud = [row("google", "Gemini API", 6, { last_day: "2026-12-03" })];
  [month] = (await call(bill)).body.months;
  assert.match(month.items[0].note, / Not all days are in yet\.$/);
});

const TYPED_LINE = "December 2026, up to Dec 9. Made up.";
async function cloudLine(items, rows) {
  typed = { "2026-12": { ...december(), group_notes: { Cloud: TYPED_LINE, Other: "made up" }, items } };
  cloud = rows;
  const notes = (await call(bill)).body.months[0].group_notes;
  assert.equal(notes.Other, "made up");
  return notes.Cloud;
}

test("the Cloud line takes the earliest of the providers' last days when every cost there is billed", async () => {
  const items = [item("Cloud", "Google Cloud VM", 4), item("Cloud", "Azure", 6), item("Cloud", "Example free cloud", 0)];
  const rows = [row("google", "Compute Engine", 1), row("azure", "Storage", 2, { last_day: "2026-12-25" })];
  assert.equal(await cloudLine(items, rows), "December 2026, up to Dec 25. What each provider cost, by service.");
});

test("the Cloud line has no date while some cost there is typed, also an unknown one", async () => {
  const rows = [row("google", "Compute Engine", 1)];
  for (const usd of [7, null]) {
    const items = [item("Cloud", "Google Cloud VM", 4), item("Cloud", "Example cloud", usd)];
    assert.equal(await cloudLine(items, rows), "December 2026. What each provider cost, by service.");
  }
});

test("the typed Cloud line stays when nothing under Cloud is billed", async () => {
  const items = [item("Cloud", "Google Cloud VM", 4)];
  assert.equal(await cloudLine(items, [row("google", "Gemini API", 1)]), TYPED_LINE);
  assert.equal(await cloudLine(items, [row("google", "Compute Engine", 1, { last_day: "2026-12-03" })]), TYPED_LINE);
});

test("the bill asks three queries: the typed months, the billed costs and the other projects", async () => {
  const asked = [];
  const answer = pg.Pool.prototype.query;
  pg.Pool.prototype.query = async (sql) => { asked.push(sql); return answer(sql); };
  await call(bill);
  assert.equal(asked.length, 3);
  assert.ok(!asked.some((q) => /to_regclass/.test(q)));
});
