// KAN-681: why the tasks of a reviewed pass failed, from the database table run_reviews, sent by GET /api/reviews. No
// network and no database: the pool is replaced. All review text is made up.
import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
import pg from "pg";
import handler from "../api/reviews.js";

const SECRET = "made-up-password";
const URL_WITH_SECRET = `postgres://reader:${SECRET}@db.example.invalid/evals`;
const STORED = "Made-up stored words";

const real = { error: console.error, query: pg.Pool.prototype.query, env: { ...process.env } };
let logged;
let entries; // the rows of run_reviews, as {run_ids: entry}
let fail; // () => never | Promise, run for the query

beforeEach(() => {
  logged = [];
  entries = {};
  fail = null;
  process.env.DASHBOARD_DATABASE_URL = URL_WITH_SECRET;
  console.error = (...args) => logged.push(args.map(String).join(" "));
  pg.Pool.prototype.query = async () => (fail ? fail() : { rows: Object.entries(entries).map(([run_ids, entry]) => ({ run_ids, entry })) });
});
afterEach(() => {
  console.error = real.error;
  pg.Pool.prototype.query = real.query;
  process.env = { ...real.env };
});

async function call() {
  const res = { setHeader() {}, end(text) { this.text = text; } };
  await handler({ url: "/api/reviews" }, res);
  return { status: res.statusCode, body: JSON.parse(res.text) };
}

const task = (more = {}) => ({ task: "chrome/t1", kind: "misclick", why: STORED, note: STORED, step: 3, sure: true, ...more });
const review = (more = {}) => ({ reviewed: "2026-12-26", tasks: [task()], ...more });

test("a good review is sent with its known fields, and an empty step as null", async () => {
  entries = {
    "100,99": review({ not_run_why: "Example limit", extra: 1, tasks: [task({ extra: 1 }),
      task({ task: "chrome/t2", step: "", sure: false, kind: "can't tell" }), task({ task: "chrome/t3", step: undefined })] }),
    77: review({ tasks: [] }),
  };
  const { status, body } = await call();
  assert.equal(status, 200);
  assert.deepEqual(body.reviews, {
    "100,99": { reviewed: "2026-12-26", not_run_why: "Example limit", tasks: [task(),
      task({ task: "chrome/t2", step: null, sure: false, kind: "can't tell" }), task({ task: "chrome/t3", step: null })] },
    77: { reviewed: "2026-12-26", tasks: [] },
  });
  assert.deepEqual(logged, []);
});

const second = (more) => review({ tasks: [task(), task({ task: "chrome/t2", ...more })] });
const BAD = [
  ["abc", review(), "the key"], ["99,100", review(), "the key"], ["78,78", review(), "the key"], ["77, 78", review(), "the key"],
  ["1", null, "not an object"], ["1", [], "not an object"], ["1", STORED, "not an object"],
  ["1", review({ reviewed: "2026-02-31" }), "reviewed"], ["1", review({ reviewed: STORED }), "reviewed"],
  ["1", review({ reviewed: undefined }), "reviewed"], ["1", review({ not_run_why: " " }), "not_run_why"],
  ["1", review({ not_run_why: null }), "not_run_why"], ["1", review({ tasks: {} }), "tasks must be a list"],
  ["1", review({ tasks: [STORED] }), "task 1: not an object"], ["1", second({ task: "" }), "task 2: task must be text"],
  ["1", second({ task: "chrome/t1" }), "task 2: the task is listed twice"],
  ["1", second({ kind: STORED }), "task 2: kind is not on the list"], ["1", second({ why: " " }), "task 2: why"],
  ["1", second({ why: `${STORED}\nmore` }), "task 2: why"], ["1", second({ note: undefined }), "task 2: note"],
  ["1", second({ note: `${STORED}\rmore` }), "task 2: note"], ["1", second({ step: 0 }), "task 2: step"],
  ["1", second({ step: 1.5 }), "task 2: step"], ["1", second({ step: "3" }), "task 2: step"],
  ["1", second({ sure: "true" }), "task 2: sure"],
];

test("a bad review is skipped whole and named without its text, and leaves the good one", async () => {
  for (const [id, entry, reason] of BAD) {
    logged = [];
    entries = { [id]: entry, 77: review() };
    const { body } = await call();
    assert.deepEqual(Object.keys(body.reviews), ["77"], reason);
    assert.equal(logged.length, 1, reason);
    assert.ok(logged[0].startsWith(`run_reviews: ${id} is skipped: `) && logged[0].includes(reason), logged[0]);
    assert.ok(!logged[0].includes(STORED), logged[0]);
  }
});

test("without the table or a database there are no reviews", async () => {
  fail = () => { throw Object.assign(new Error("relation does not exist"), { code: "42P01" }); };
  assert.deepEqual((await call()).body, { reviews: {} });
  for (const name of ["DASHBOARD_DATABASE_URL", "DATABASE_URL", "POSTGRES_URL"]) delete process.env[name];
  assert.deepEqual((await call()).body, { reviews: {} });
  assert.deepEqual(logged, []);
});

test("a failed read is a 200 with null, and no secret is logged", async () => {
  fail = () => { throw Object.assign(new Error(`failed for ${URL_WITH_SECRET}`), { code: "42501" }); };
  assert.deepEqual(await call(), { status: 200, body: { reviews: null } });
  assert.deepEqual(logged, ["Could not read the run reviews: 42501"]);
});

test("a read that never answers gives null after 5 seconds", async (t) => {
  fail = () => new Promise(() => {});
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const answer = call();
  await new Promise((resolve) => setImmediate(resolve));
  t.mock.timers.tick(5000);
  assert.deepEqual((await answer).body, { reviews: null });
  assert.ok(logged.includes("Could not read the run reviews: TimeoutError"), logged.join("\n"));
});
