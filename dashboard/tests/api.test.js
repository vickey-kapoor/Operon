// KAN-261: the API routes against a fake database. No network: pg's Pool is real but its query() is replaced,
// so nothing ever connects. Run with `npm test` (node:test, no extra dependency).
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, beforeEach, test } from "node:test";
import { fileURLToPath } from "node:url";
import pg from "pg";

const API_DIR = fileURLToPath(new URL("../api/", import.meta.url));
const READ_ONLY_URL = "postgres://dashboard_ro:pw@example.invalid/db";
const OWNER_URL = "postgres://owner:pw@example.invalid/db";

const realQuery = pg.Pool.prototype.query;
let calls; // every query the routes sent: { sql, params, connectionString }
let answer; // (sql, params) => { rows }

beforeEach(() => {
  calls = [];
  answer = () => ({ rows: [] });
  process.env.DASHBOARD_DATABASE_URL = READ_ONLY_URL;
  process.env.DATABASE_URL = OWNER_URL;
  pg.Pool.prototype.query = async function fakeQuery(sql, params) {
    calls.push({ sql, params, connectionString: this.options.connectionString });
    return answer(sql, params);
  };
});
afterEach(() => {
  pg.Pool.prototype.query = realQuery;
});

async function call(route, url = `/api/${route}`) {
  const { default: handler } = await import(`../api/${route}.js`);
  const res = {
    headers: {},
    setHeader(k, v) {
      this.headers[k] = v;
    },
    end(text) {
      this.text = text;
    },
  };
  await handler({ url }, res);
  return { status: res.statusCode, body: JSON.parse(res.text), headers: res.headers };
}

// A table-exists probe says yes; other queries come from `rowsFor`.
function database(rowsFor) {
  answer = (sql, params) => {
    if (/to_regclass/.test(sql)) return { rows: [{ ok: true }] };
    return /FROM lost_calls/.test(sql) ? { rows: [] } : rowsFor(sql, params); // lostcalls.test.js tests its rows
  };
}

test("runs: lists every run with the newest import time", async () => {
  const runs = [{ key: "a", suite: "osworld" }, { key: "b", suite: "grounding" }];
  database((sql) => (/max\(imported_at\)/.test(sql) ? { rows: [{ at: "2026-12-01T00:00:00Z" }] } : { rows: runs }));
  const { status, body, headers } = await call("runs");
  assert.equal(status, 200);
  assert.deepEqual(body, { generated_at: "2026-12-01T00:00:00Z", runs });
  assert.match(headers["Cache-Control"], /private/);
});

test("runs: before the first import the list is empty and no data query runs", async () => {
  answer = () => ({ rows: [{ ok: false }] });
  const { status, body } = await call("runs");
  assert.equal(status, 200);
  assert.deepEqual(body, { generated_at: null, runs: [] });
  assert.equal(calls.length, 1);
});

test("report: returns the run with its task results in order", async () => {
  database((sql) => (/bench_runs/.test(sql) ? { rows: [{ key: "k1", suite: "osworld" }] } : { rows: [{ result: { task: "t1" } }, { result: { task: "t2" } }] }));
  const { status, body } = await call("report", "/api/report?key=k1");
  assert.equal(status, 200);
  assert.equal(body.key, "k1");
  assert.deepEqual(body.results, [{ task: "t1" }, { task: "t2" }]);
  assert.deepEqual(calls[0].params, ["k1"]); // the key is a bound parameter, never pasted into the SQL
  assert.ok(!calls[0].sql.includes("k1"));
});

test("report: a task's token columns are sent with its result, and never its usage", async () => {
  database((sql) => (/bench_runs/.test(sql) ? { rows: [{ key: "k1" }] } : { rows: [] }));
  await call("report", "/api/report?key=k1");
  assert.match(calls[1].sql, /jsonb_strip_nulls\(jsonb_build_object\('input_tokens', input_tokens, 'output_tokens', output_tokens\)\)/);
  assert.ok(!/usage/.test(calls[1].sql));
});

test("report: a missing key is 400 and an unknown run is 404", async () => {
  const missing = await call("report");
  assert.equal(missing.status, 400);
  assert.equal(calls.length, 0);
  answer = () => ({ rows: [] });
  const unknown = await call("report", "/api/report?key=nope");
  assert.equal(unknown.status, 404);
  assert.equal(unknown.headers["Cache-Control"], "no-store");
});

test("freescore: sends the rows, and an empty list before the table exists", async () => {
  const rows = [{ run_id: "1", verdict: "better", scorecard: { scenarios: {}, replays: {} } }];
  database(() => ({ rows }));
  assert.deepEqual((await call("freescore")).body, { rows });
  answer = () => ({ rows: [{ ok: false }] });
  assert.deepEqual((await call("freescore")).body, { rows: [] });
});

test("freescore: sends only the two summary blocks of each scorecard", async () => {
  database(() => ({ rows: [] }));
  await call("freescore");
  const sql = calls.at(-1).sql;
  assert.match(sql, /'scenarios', scorecard->'scenarios'/);
  assert.match(sql, /'replays', scorecard->'replays'/);
});

test("runcosts: sends the rows without the jobs, and an empty list before the table exists", async () => {
  const runs = [{ run_id: "77", vm_cost_usd: null }];
  database(() => ({ rows: runs }));
  assert.deepEqual((await call("runcosts")).body, { runs, lost: {} });
  const { sql } = calls.find((c) => /FROM run_costs/.test(c.sql));
  assert.match(sql, /run_id::text AS run_id/);
  assert.match(sql, /model_cost_gaps/);
  assert.ok(!/\bjobs\b/.test(sql), sql);
  answer = () => ({ rows: [{ ok: false }] });
  assert.deepEqual((await call("runcosts")).body, { runs: [], lost: {} });
});

test("a database error is a 500 with a plain message and no detail", async () => {
  const log = console.error;
  console.error = () => {};
  try {
    answer = () => {
      throw new Error("password authentication failed for user dashboard_ro");
    };
    const { status, body } = await call("runs");
    assert.equal(status, 500);
    assert.deepEqual(body, { error: "Could not read the benchmark database" });
  } finally {
    console.error = log;
  }
});

test("every route reads through the read-only connection string, ahead of the owner's", async () => {
  database(() => ({ rows: [{ key: "k", at: null }] }));
  for (const [route, url] of [["runs"], ["tasks"], ["judge"], ["freescore"], ["runcosts"], ["report", "/api/report?key=k"]]) {
    await call(route, url);
  }
  assert.ok(calls.length >= 5);
  for (const c of calls) assert.equal(c.connectionString, READ_ONLY_URL);
});

test("no route sends anything but a SELECT", async () => {
  database(() => ({ rows: [{ key: "k", at: null }] }));
  for (const [route, url] of [["runs"], ["tasks"], ["judge"], ["freescore"], ["runcosts"], ["report", "/api/report?key=k"]]) {
    await call(route, url);
  }
  for (const c of calls) {
    assert.match(c.sql.trimStart(), /^SELECT\b/i, c.sql);
    assert.ok(!WRITE.test(c.sql), `a write keyword in: ${c.sql}`);
    assert.ok(!c.sql.includes(";"), `a second statement in: ${c.sql}`);
  }
});

// Drops real comments only: a "//" that starts a line or follows whitespace, and block comments. A "//" inside
// "http://..." (after a colon) is code, so a write statement after a URL on the same line is still seen.
function withoutComments(text) {
  return text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/(^|[\s;{}()])\/\/.*$/gm, "$1");
}
const WRITE = /\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|MERGE|COPY|CALL)\s/i;

test("the write-statement check sees lowercase writes and writes after a URL, not commented ones", () => {
  assert.ok(WRITE.test(withoutComments("const q = `insert into runs values (1)`;")));
  assert.ok(WRITE.test(withoutComments('const u = "http://x"; const q = "DELETE FROM runs";')));
  for (const w of ["grant select on runs to x", "revoke all on runs from x", "merge into runs using t", "copy runs to stdout", "call do_it()"]) {
    assert.ok(WRITE.test(withoutComments(w)), w);
  }
  assert.ok(!WRITE.test(withoutComments("// DELETE FROM runs\nconst a = 1; // drop table x")));
  assert.ok(!WRITE.test(withoutComments("/* update runs set a = 1 */ const a = 1;")));
});

test("no route builds its own connection or runs a write statement", () => {
  for (const file of readdirSync(API_DIR).filter((f) => f.endsWith(".js"))) {
    const text = readFileSync(join(API_DIR, file), "utf8");
    assert.ok(!/from\s+["']pg["']|new\s+pg\.|new\s+Pool|neon\(/.test(text), `${file} opens its own connection`);
    assert.ok(!WRITE.test(withoutComments(text)), `${file} has a write statement`);
    assert.ok(/server\/db\.js/.test(text), `${file} does not use server/db.js`);
  }
});

test("tasks: says which attempts were cut off, so the page leaves them out of the pass rate", async () => {
  database(() => ({ rows: [] }));
  assert.equal((await call("tasks")).status, 200);
  assert.ok(calls.some((c) => /\(result->>'cut_off'\) = 'true' AS cut_off/.test(c.sql)));
});
