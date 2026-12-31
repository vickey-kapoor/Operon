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

async function call(route, url = `/api/${route}`, headers) {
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
  await handler({ url, headers }, res);
  return { status: res.statusCode, body: res.text === undefined ? undefined : JSON.parse(res.text), headers: res.headers };
}

// What Postgres answers before a table exists.
const noTable = () => {
  throw Object.assign(new Error('relation "x" does not exist'), { code: "42P01" });
};

// Every table exists; queries come from `rowsFor`.
function database(rowsFor) {
  // lostcalls.test.js and reviews.test.js test the rows of the tables written by hand.
  answer = (sql, params) => (/FROM (lost_calls|run_reviews)/.test(sql) ? { rows: [] } : rowsFor(sql, params));
}

test("runs: lists every run with the newest import time", async () => {
  const runs = [{ key: "a", suite: "osworld" }, { key: "b", suite: "grounding" }];
  const latest = "2026-12-01T00:00:00Z";
  database(() => ({ rows: runs.map((r) => ({ ...r, latest })) }));
  const { status, body, headers } = await call("runs");
  assert.equal(status, 200);
  assert.deepEqual(body, { generated_at: latest, runs }); // no import column on a run
  assert.match(headers["Cache-Control"], /private/);
  assert.match(calls[0].sql, /max\(imported_at\) OVER \(\) AS latest/);
  assert.match(calls[0].sql, /ORDER BY started_at, key/);
});

test("runs: before the first import the list is empty and no data query runs", async () => {
  answer = noTable;
  const { status, body } = await call("runs");
  assert.equal(status, 200);
  assert.deepEqual(body, { generated_at: null, runs: [] });
  assert.equal(calls.length, 1);
  answer = () => ({ rows: [] }); // the table is there and empty
  assert.deepEqual((await call("runs")).body, { generated_at: null, runs: [] });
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
  answer = noTable;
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
  answer = noTable;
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
  for (const [route, url] of [["runs"], ["tasks"], ["judge"], ["freescore"], ["runcosts"], ["reviews"], ["report", "/api/report?key=k"]]) {
    await call(route, url);
  }
  assert.ok(calls.length >= 5);
  for (const c of calls) assert.equal(c.connectionString, READ_ONLY_URL);
});

test("no route sends anything but a SELECT", async () => {
  database(() => ({ rows: [{ key: "k", at: null }] }));
  for (const [route, url] of [["runs"], ["tasks"], ["judge"], ["freescore"], ["runcosts"], ["reviews"], ["report", "/api/report?key=k"]]) {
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

test("tasks and judge: an empty list before the table exists", async () => {
  answer = noTable;
  assert.deepEqual((await call("tasks")).body, { tasks: [] });
  assert.deepEqual((await call("judge")).body, { checks: [] });
});

test("only a missing table reads as empty: any other database error is a 500", async (t) => {
  t.mock.method(console, "error", () => {});
  answer = () => {
    throw Object.assign(new Error("permission denied"), { code: "42501" });
  };
  for (const route of ["runs", "tasks", "judge", "freescore", "runcosts"]) {
    const { status, headers } = await call(route);
    assert.equal(status, 500, route);
    assert.equal(headers["Cache-Control"], "no-store");
    assert.equal(headers.ETag, undefined);
  }
});

test("each route asks the database only for what it sends", async () => {
  database(() => ({ rows: [{ key: "k" }] }));
  const all = [];
  for (const [route, count, url] of [["runs", 1], ["tasks", 1], ["freescore", 1], ["judge", 1], ["reviews", 1], ["report", 2, "/api/report?key=k"]]) {
    calls = [];
    await call(route, url);
    assert.equal(calls.length, count, route);
    all.push(...calls);
  }
  calls = [];
  answer = () => ({ rows: [] });
  await call("runcosts"); // run_costs, cloud_run_costs, lost_calls
  assert.equal(calls.length, 3);
  all.push(...calls);
  for (const c of all) assert.ok(!c.sql.includes("to_regclass"), c.sql);
});

test("runcosts: a missing cloud_run_costs table is normal, another failure there is logged, and the estimates stay", async (t) => {
  const log = t.mock.method(console, "error", () => {});
  const runs = [{ run_id: "77", vm_cost_usd: 0.2 }];
  let fails = noTable;
  database((sql) => (/cloud_run_costs/.test(sql) ? fails() : { rows: runs }));
  assert.deepEqual((await call("runcosts")).body, { runs, lost: {} });
  assert.equal(log.mock.callCount(), 0);
  fails = () => {
    throw Object.assign(new Error("permission denied"), { code: "42501" });
  };
  assert.deepEqual((await call("runcosts")).body, { runs, lost: {} });
  assert.deepEqual(log.mock.calls.map((c) => c.arguments), [["Could not read the billed VM costs:", "42501"]]);
});

test("tasks: a row is sent without its null, false and first-attempt fields, zeros kept, and no judge reason", async () => {
  const row = { run_key: "a", task: "t", category: null, outcome: "failure", steps: 0, seconds: 0, cost_usd: 0,
    stop_reason: null, cut_off: false, cost_estimated: null, score: "0", attempt: 1 };
  database(() => ({ rows: [row, { ...row, cut_off: true, cost_estimated: true, attempt: 2 }] }));
  const sent = { run_key: "a", task: "t", outcome: "failure", steps: 0, seconds: 0, cost_usd: 0, score: "0" };
  assert.deepEqual((await call("tasks")).body.tasks, [sent, { ...sent, cut_off: true, cost_estimated: true, attempt: 2 }]);
  assert.ok(!/judge_reason|judge_cost_usd/.test(calls[0].sql), calls[0].sql);
});

test("caching: a matching If-None-Match gets 304 with no body, also as a list, * or W/", async () => {
  database(() => ({ rows: [{ task: "t", outcome: "success" }] }));
  const first = await call("tasks");
  const tag = first.headers.ETag;
  assert.match(tag, /^"[\w-]+"$/);
  for (const match of [tag, `W/${tag}`, `"other", W/${tag}`, "*"]) {
    const again = await call("tasks", "/api/tasks", { "if-none-match": match });
    assert.equal(again.status, 304, match);
    assert.equal(again.body, undefined);
    assert.equal(again.headers.ETag, tag);
    assert.equal(again.headers["Cache-Control"], first.headers["Cache-Control"]);
  }
  assert.equal((await call("tasks", "/api/tasks", { "if-none-match": '"other"' })).status, 200);
});

test("caching: a changed body gets a new ETag even with the same imported_at", async () => {
  let cost = 2;
  database(() => ({ rows: [{ key: "a", summary: { cost_usd: cost }, latest: "2026-12-01T00:00:00Z" }] }));
  const tag = (await call("runs")).headers.ETag;
  cost = 3; // a cost correction: imported_at does not move
  const after = await call("runs", "/api/runs", { "if-none-match": tag });
  assert.equal(after.status, 200);
  assert.equal(after.body.runs[0].summary.cost_usd, 3);
  assert.notEqual(after.headers.ETag, tag);
});

test("caching: ten minutes for what only the import writes, one for what is typed by hand, nothing for errors", async () => {
  database(() => ({ rows: [{ key: "k" }] }));
  for (const [route, age, url] of [["runs", 600], ["tasks", 600], ["report", 600, "/api/report?key=k"], ["freescore", 600],
    ["judge", 600], ["runcosts", 60], ["bill", 60], ["reviews", 60]]) {
    const { headers } = await call(route, url);
    assert.equal(headers["Cache-Control"], `private, max-age=${age}`, route);
    assert.ok(headers.ETag, route);
  }
  const bad = await call("report");
  assert.equal(bad.headers["Cache-Control"], "no-store");
  assert.equal(bad.headers.ETag, undefined);
});
