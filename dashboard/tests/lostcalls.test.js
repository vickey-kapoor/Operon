// KAN-543: what a run's lost model calls cost, from Global Config, sent by GET /api/runcosts. No network and no
// database: fetch and the pool are replaced. All amounts are made up.
import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
import pg from "pg";
import handler from "../api/runcosts.js";

const TOKEN = "made-up-token";
const CONNECTION = `https://global-config.example.invalid/ecfg_example?token=${TOKEN}`;
process.env.DASHBOARD_DATABASE_URL ??= "postgres://reader@db.example.invalid/evals";

const real = { fetch: globalThis.fetch, error: console.error, query: pg.Pool.prototype.query, env: process.env.GLOBAL_CONFIG };
let logged;
let reply; // () => Response
let table; // whether run_costs exists

beforeEach(() => {
  logged = [];
  table = true;
  reply = () => Response.json({});
  process.env.GLOBAL_CONFIG = CONNECTION;
  globalThis.fetch = async () => reply();
  console.error = (...args) => logged.push(args.map(String).join(" "));
  pg.Pool.prototype.query = async (sql) => ({ rows: /to_regclass/.test(sql) ? [{ ok: table }] : [{ run_id: "77" }] });
});
afterEach(() => {
  globalThis.fetch = real.fetch;
  console.error = real.error;
  pg.Pool.prototype.query = real.query;
  if (real.env === undefined) delete process.env.GLOBAL_CONFIG;
  else process.env.GLOBAL_CONFIG = real.env;
});

async function call() {
  const res = { setHeader() {}, end(text) { this.text = text; } };
  await handler({ url: "/api/runcosts" }, res);
  return { status: res.statusCode, body: JSON.parse(res.text) };
}
const store = (runs) => () => Response.json({ run_lost_calls: { updated_at: "2026-12-27T06:00:00Z", runs } });

test("each good entry is sent with its known fields, and a bad one is skipped and named without its amount", async () => {
  reply = store({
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
  });
  const { status, body } = await call();
  assert.equal(status, 200);
  assert.deepEqual(body.lost, { 77: { usd: 1.23, count: 2, note: "Example sentence" }, 78: { usd: 0, count: 0 } });
  assert.deepEqual(body.runs, [{ run_id: "77" }]);
  for (const id of ["79", "80", "81", "82", "83", "84", "85", "abc"]) assert.ok(logged.some((l) => l.includes(id)), id);
  assert.ok(logged.every((l) => !l.includes("4.56")), logged.join("\n"));
});

test("no storage, no key, a wrong shape or a failed read leave the runs with nothing lost", async () => {
  const cases = [
    () => { delete process.env.GLOBAL_CONFIG; },
    () => {},
    () => { reply = () => Response.json({ run_lost_calls: [] }); },
    () => { reply = store([]); },
    () => { reply = () => new Response(TOKEN, { status: 500 }); },
    () => { reply = () => { throw new TypeError(`fetch failed for ${CONNECTION}`); }; },
  ];
  for (const set of cases) {
    process.env.GLOBAL_CONFIG = CONNECTION;
    reply = () => Response.json({ "bill_2026-12": {} });
    set();
    const { status, body } = await call();
    assert.equal(status, 200);
    assert.deepEqual(body, { runs: [{ run_id: "77" }], lost: {} });
  }
  assert.ok(logged.every((l) => !l.includes(TOKEN)), logged.join("\n"));
});

test("before the run_costs table exists the lost costs are still sent", async () => {
  table = false;
  reply = store({ 77: { usd: 1.23, count: 2 } });
  assert.deepEqual((await call()).body, { runs: [], lost: { 77: { usd: 1.23, count: 2 } } });
});
