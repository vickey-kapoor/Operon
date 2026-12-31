// KAN-514: GET /api/bill against a fake database. No network: pg's query() is replaced. All amounts are made up.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { afterEach, beforeEach, test } from "node:test";
import pg from "pg";
import handler from "../api/bill.js";
import { BASES, GROUPS } from "../server/bill.js";

const SECRET = "made-up-password";
const URL_WITH_SECRET = `postgres://dashboard_ro:${SECRET}@db.example.invalid/evals`;

const real = { error: console.error, query: pg.Pool.prototype.query, env: { ...process.env } };
let logged;
let queries; // every query the route sent
let typed; // the rows of typed_bill, as {month: value}
let tables; // whether typed_bill exists
let fail; // () => never | Promise, run for a query on typed_bill

const rows = () => Object.entries(typed).map(([month, value]) => ({ month, value }));

beforeEach(() => {
  logged = [];
  queries = [];
  typed = {};
  tables = true;
  fail = null;
  process.env.DASHBOARD_DATABASE_URL = URL_WITH_SECRET;
  console.error = (...args) => logged.push(args.map(String).join(" "));
  pg.Pool.prototype.query = async (sql) => {
    queries.push(sql);
    if (fail && /typed_bill/.test(sql)) return fail();
    if (/FROM typed_bill/.test(sql) && tables) return { rows: rows() };
    // No other table: the billed cloud costs are tested in cloudbill.test.js.
    throw Object.assign(new Error("relation does not exist"), { code: "42P01" });
  };
});
afterEach(() => {
  console.error = real.error;
  pg.Pool.prototype.query = real.query;
  process.env = { ...real.env };
});

async function call() {
  const res = { setHeader() {}, end(text) { this.text = text; } };
  await handler({ url: "/api/bill" }, res);
  return { status: res.statusCode, body: JSON.parse(res.text), text: res.text };
}

const cost = (over) => ({ group: "Cloud", item: "Example cloud", usd: 12.34, basis: "billed", counted: true, note: "made up", ...over });
const month = (key, over) => ({ month: key, updated_at: "2026-12-25T03:00:00Z", cap_usd: 50, items: [cost()], ...over });

test("a month is sent with its known fields only", async () => {
  typed = { "2026-12": month("2026-12", { extra: 1, items: [cost({ extra: 2 }), cost({ group: "Other", note: undefined })] }) };
  const { status, body } = await call();
  assert.equal(status, 200);
  assert.deepEqual(body, {
    configured: true,
    months: [month("2026-12", { items: [cost(), cost({ group: "Other", note: "" })] })],
    skipped: [],
  });
  assert.ok(queries.some((q) => /SELECT month, value FROM typed_bill/.test(q)));
});

test("an unknown cost stays null and a refund stays negative", async () => {
  const items = [cost({ usd: null, basis: "unknown" }), cost({ item: "Example refund", usd: -1.2 })];
  typed = { "2026-12": month("2026-12", { items }) };
  assert.deepEqual((await call()).body.months[0].items.map((i) => i.usd), [null, -1.2]);
});

test("no database set up: empty, and nothing is asked", async () => {
  delete process.env.DASHBOARD_DATABASE_URL;
  delete process.env.DATABASE_URL;
  delete process.env.POSTGRES_URL;
  const { status, body } = await call();
  assert.equal(status, 200);
  assert.deepEqual(body, { configured: false, months: [], skipped: [] });
  assert.equal(queries.length, 0);
});

test("before the typed_bill table exists it is not read, and nothing is configured", async () => {
  tables = false;
  const { status, body } = await call();
  assert.equal(status, 200);
  assert.deepEqual(body, { configured: false, months: [], skipped: [] });
  assert.ok(!queries.some((q) => /to_regclass/.test(q)));
  assert.equal(queries.length, 3); // typed_bill, cloud_costs, cloud_other_projects
});

const message = `password authentication failed for ${URL_WITH_SECRET}`;
const failures = {
  "a database error with a code": [() => { throw Object.assign(new Error(message), { code: "28P01" }); }, "28P01"],
  "a database error without one": [() => { throw new TypeError(message); }, "TypeError"],
};

for (const [name, [breaks, said]] of Object.entries(failures)) {
  test(`${name} is a 502 that never shows the connection string`, async () => {
    fail = breaks;
    const { status, body, text } = await call();
    assert.equal(status, 502);
    assert.deepEqual(body, { error: "Could not read the bill storage" });
    assert.ok(!text.includes(SECRET));
    assert.equal(logged[0], `Could not read the bill storage: ${said}`);
    assert.ok(!logged.join(" ").includes(SECRET), logged.join(" "));
  });
}

test("a typed read that never answers is a 502 after 5 seconds", async (t) => {
  fail = () => new Promise(() => {});
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const answer = call();
  let done = false;
  answer.then(() => { done = true; });
  await new Promise((resolve) => setImmediate(resolve));
  t.mock.timers.tick(4999);
  await new Promise((resolve) => setImmediate(resolve));
  assert.ok(!done);
  t.mock.timers.tick(1);
  assert.equal((await answer).status, 502);
  assert.ok(logged.includes("Could not read the bill storage: TimeoutError"), logged.join("\n"));
});

const line = (over) => ({ name: "Example part", usd: 6.17, ...over });
const detail = (lines, title = "What the Example cost was for") => ({ title, lines });

test("notes, titles, lines and detail are sent on, and fields the page does not know are dropped", async () => {
  const item = cost({
    title: "Example cloud, from Example Inc", extra: 1,
    lines: [line({ note: "made up", extra: 1 }), line({ name: "Example other part" })],
    detail: { ...detail([line({ extra: 1 }), line({ name: "Example rest", explained: false, note: "not yet" })]), extra: 1 },
  });
  const value = month("2026-12", { note: "Example note.", group_notes: { Cloud: "Example sentence." }, items: [item] });
  typed = { "2026-12": value };
  const { body } = await call();
  assert.deepEqual(body.skipped, []);
  assert.deepEqual(body.months[0], month("2026-12", {
    note: "Example note.", group_notes: { Cloud: "Example sentence." },
    items: [cost({
      title: "Example cloud, from Example Inc",
      lines: [line({ note: "made up" }), line({ name: "Example other part" })],
      detail: detail([line(), line({ name: "Example rest", explained: false, note: "not yet" })]),
    })],
  }));
});

test("lines that add up within rounding are kept, and a line or item with no amount skips the sum check", async () => {
  const items = [
    // 12.34 against 12.33 and 12.36: two lines may be out by 0.015 before rounding, three by 0.02.
    cost({ lines: [line({ usd: 6.17 }), line({ name: "Example b", usd: 6.155 })] }),
    cost({ item: "Example b", lines: [line(), line({ name: "Example b", usd: 6.17 }), line({ name: "Example c", usd: 0.02 })] }),
    cost({ item: "Example c", detail: detail([line(), line({ name: "Example b", usd: 6.18 })]) }),
    cost({ item: "Example d", lines: [line(), line({ name: "Example b", usd: null })], detail: detail([line({ usd: null })]) }),
    cost({ item: "Example e", usd: null, basis: "unknown", lines: [line()] }),
  ];
  typed = { "2026-12": month("2026-12", { items }) };
  const { body } = await call();
  assert.deepEqual(body.skipped, []);
  assert.equal(body.months[0].items.length, 5);
});

const bad = {
  "not an object": [1, 2],
  "another month inside": month("2026-10"),
  "no time": month("2026-11", { updated_at: "2026-11-25" }),
  "a time that does not parse": month("2026-11", { updated_at: "2026-13-45T99:00:00Z" }),
  "no cap": month("2026-11", { cap_usd: 0 }),
  "a cap as text": month("2026-11", { cap_usd: "50" }),
  "no items": month("2026-11", { items: [] }),
  "an item that is not an object": month("2026-11", { items: ["x"] }),
  "an unknown group": month("2026-11", { items: [cost({ group: "Misc" })] }),
  "no item name": month("2026-11", { items: [cost({ item: " " })] }),
  "an amount as text": month("2026-11", { items: [cost({ usd: "98765" })] }),
  "no amount": month("2026-11", { items: [cost({ usd: undefined })] }),
  "an unknown basis": month("2026-11", { items: [cost({ basis: "guess" })] }),
  "unknown with an amount": month("2026-11", { items: [cost({ usd: 98765, basis: "unknown" })] }),
  "counted as text": month("2026-11", { items: [cost({ counted: "yes" })] }),
  "a note that is not text": month("2026-11", { items: [cost({ note: 5 })] }),
  "the same cost twice": month("2026-11", { items: [cost({ usd: 98765 }), cost()] }),
  "a month note that is not text": month("2026-11", { note: 5 }),
  "group notes that are a list": month("2026-11", { group_notes: ["x"] }),
  "a note for an unknown group": month("2026-11", { group_notes: { Misc: "x" } }),
  "a group note that is not text": month("2026-11", { group_notes: { Cloud: 5 } }),
  "a title that is not a name": month("2026-11", { items: [cost({ title: " " })] }),
  "lines that are not a list": month("2026-11", { items: [cost({ lines: {} })] }),
  "no lines in the list": month("2026-11", { items: [cost({ lines: [] })] }),
  "a line that is not an object": month("2026-11", { items: [cost({ lines: ["x"] })] }),
  "a line with no name": month("2026-11", { items: [cost({ lines: [line({ name: "" })] })] }),
  "a line note that is not text": month("2026-11", { items: [cost({ lines: [line({ note: 5, usd: 12.34 })] })] }),
  "a line amount as text": month("2026-11", { items: [cost({ lines: [line({ usd: "98765" })] })] }),
  "a line with no amount field": month("2026-11", { items: [cost({ lines: [line({ usd: undefined })] })] }),
  "the same line twice": month("2026-11", { items: [cost({ lines: [line(), line()] })] }),
  "lines that do not add up": month("2026-11", { items: [cost({ usd: 98765, lines: [line()] })] }),
  "lines out by more than rounding": month("2026-11", { items: [cost({ lines: [line(), line({ name: "Example b", usd: 6.19 })] })] }),
  "a detail that is a list": month("2026-11", { items: [cost({ detail: [line()] })] }),
  "a detail with no title": month("2026-11", { items: [cost({ detail: { lines: [line({ usd: 12.34 })] } })] }),
  "a detail with no lines": month("2026-11", { items: [cost({ detail: detail([]) })] }),
  "a detail mark that is not true or false": month("2026-11", { items: [cost({ detail: detail([line({ usd: 12.34, explained: "no" })]) })] }),
  "the same detail line twice": month("2026-11", { items: [cost({ detail: detail([line(), line()]) })] }),
  "a detail that does not add up": month("2026-11", { items: [cost({ detail: detail([line(), line({ name: "Example b", usd: 6.19 }), line({ name: "Example c", usd: 0 })]) })] }),
};

for (const [name, value] of Object.entries(bad)) {
  test(`${name} leaves out that month only`, async () => {
    typed = { "2026-11": value, "2026-12": month("2026-12") };
    const { body } = await call();
    assert.deepEqual(body.months.map((m) => m.month), ["2026-12"]);
    assert.deepEqual(body.skipped.map((s) => s.month), ["2026-11"]);
    assert.ok(body.skipped[0].reason);
    assert.ok(!body.skipped[0].reason.includes("98765"), body.skipped[0].reason);
  });
}

test("rows with another key are ignored, and both lists are newest first", async () => {
  typed = {
    "2026-09": month("2026-09"), "2027-01": month("2027-01"), "2026-10": null, "2026-12": null,
    "2026-13": month("2026-13"), latest: {}, "bill_2026-08": month("2026-08"),
  };
  const { body } = await call();
  assert.deepEqual(body.months.map((m) => m.month), ["2027-01", "2026-09"]);
  assert.deepEqual(body.skipped.map((s) => s.month), ["2026-12", "2026-10"]);
});

test("the page knows the same groups as the server, and the basis it reads is one", () => {
  const app = readFileSync(new URL("../app.js", import.meta.url), "utf8");
  const literal = (name) => new Function(`return ${app.match(new RegExp(`^const ${name} = (.*);$`, "m"))[1]};`)();
  assert.deepEqual(literal("BILL_GROUPS"), GROUPS);
  assert.ok(app.includes('=== "free plan"') && BASES.includes("free plan"));
});
