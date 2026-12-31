// KAN-543: what a run's lost model calls cost, from the database table lost_calls, sent by GET /api/runcosts. No
// network and no database: the pool is replaced. All amounts are made up.
import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
import pg from "pg";
import handler from "../api/runcosts.js";

const SECRET = "made-up-password";
const URL_WITH_SECRET = `postgres://reader:${SECRET}@db.example.invalid/evals`;

const noTable = () => Object.assign(new Error("relation does not exist"), { code: "42P01" });
const real = { error: console.error, query: pg.Pool.prototype.query, env: { ...process.env } };
let logged;
let table; // whether run_costs exists
let lostTable; // whether lost_calls exists
let entries; // the rows of lost_calls, as {run_id: entry}
let fail; // () => never | Promise, run for a query on lost_calls

beforeEach(() => {
  logged = [];
  table = true;
  lostTable = true;
  entries = {};
  fail = null;
  process.env.DASHBOARD_DATABASE_URL = URL_WITH_SECRET;
  console.error = (...args) => logged.push(args.map(String).join(" "));
  pg.Pool.prototype.query = async (sql) => {
    if (/lost_calls/.test(sql)) {
      if (fail) return fail();
      if (!lostTable) throw noTable();
      return { rows: Object.entries(entries).map(([run_id, entry]) => ({ run_id, entry })) };
    }
    if (!table) throw noTable();
    return { rows: [{ run_id: "77" }] };
  };
});
afterEach(() => {
  console.error = real.error;
  pg.Pool.prototype.query = real.query;
  process.env = { ...real.env };
});

async function call() {
  const res = { setHeader() {}, end(text) { this.text = text; } };
  await handler({ url: "/api/runcosts" }, res);
  return { status: res.statusCode, body: JSON.parse(res.text) };
}

test("each good entry is sent with its known fields, and a bad one is skipped and named without its amount", async () => {
  entries = {
    77: { usd: 1.23, count: 2, note: "Example sentence", extra: 1 },
    78: { usd: 0, count: 0 },
    79: { usd: 4.56, count: 0 },
    80: { usd: 0, count: 3 },
    81: { usd: -4.56, count: 1 },
    82: { usd: 4.56, count: 1.5 },
    83: { usd: "4.56", count: 1 },
    84: { usd: 4.56, count: 1, note: 7 },
    85: null,
    abc: { usd: 4.56, count: 1 },
  };
  const { status, body } = await call();
  assert.equal(status, 200);
  assert.deepEqual(body.lost, { 77: { usd: 1.23, count: 2, note: "Example sentence" }, 78: { usd: 0, count: 0 } });
  assert.deepEqual(body.runs, [{ run_id: "77" }]);
  for (const id of ["79", "80", "81", "82", "83", "84", "85", "abc"]) assert.ok(logged.some((l) => l.includes(id)), id);
  assert.ok(logged.every((l) => !l.includes("4.56")), logged.join("\n"));
});

test("no table, no rows, a wrong shape or a failed read leave the runs with nothing lost", async () => {
  const cases = [
    () => { lostTable = false; },
    () => {},
    () => { entries = { 77: [] }; },
    () => { entries = { 77: "text" }; },
    () => { fail = () => { throw Object.assign(new Error(`failed for ${URL_WITH_SECRET}`), { code: "42501" }); }; },
    () => { fail = () => { throw new TypeError(`failed for ${URL_WITH_SECRET}`); }; },
  ];
  for (const set of cases) {
    lostTable = true;
    entries = {};
    fail = null;
    set();
    const { status, body } = await call();
    assert.equal(status, 200);
    assert.deepEqual(body, { runs: [{ run_id: "77" }], lost: {} });
  }
  assert.ok(logged.includes("Could not read the lost calls: 42501"), logged.join("\n"));
  assert.ok(logged.includes("Could not read the lost calls: TypeError"), logged.join("\n"));
  assert.ok(logged.every((l) => !l.includes(SECRET)), logged.join("\n"));
});

test("a lost_calls read that never answers leaves the runs after 5 seconds", async (t) => {
  fail = () => new Promise(() => {});
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const answer = call();
  await new Promise((resolve) => setImmediate(resolve));
  t.mock.timers.tick(5000);
  assert.deepEqual((await answer).body, { runs: [{ run_id: "77" }], lost: {} });
});

test("before the run_costs table exists the lost costs are still sent", async () => {
  table = false;
  entries = { 77: { usd: 1.23, count: 2 } };
  assert.deepEqual((await call()).body, { runs: [], lost: { 77: { usd: 1.23, count: 2 } } });
});
