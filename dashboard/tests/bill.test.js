// KAN-514: GET /api/bill against a fake Global Config. No network: fetch is replaced. All amounts are made up.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { afterEach, beforeEach, test } from "node:test";
import pg from "pg";
import handler from "../api/bill.js";
import { BASES, GROUPS } from "../server/bill.js";

const TOKEN = "made-up-token";
const CONNECTION = `https://global-config.example.invalid/ecfg_example?token=${TOKEN}`;

const real = { fetch: globalThis.fetch, error: console.error, query: pg.Pool.prototype.query, env: process.env.GLOBAL_CONFIG };
let requests;
let logged;
let queries;
let reply; // () => Response

beforeEach(() => {
  requests = [];
  logged = [];
  queries = 0;
  reply = () => Response.json({});
  process.env.GLOBAL_CONFIG = CONNECTION;
  globalThis.fetch = async (url, options) => {
    requests.push({ url, options });
    return reply();
  };
  console.error = (...args) => logged.push(args.map(String).join(" "));
  pg.Pool.prototype.query = async () => {
    queries += 1;
    return { rows: [] };
  };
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
  await handler({ url: "/api/bill" }, res);
  return { status: res.statusCode, body: JSON.parse(res.text), text: res.text };
}

const cost = (over) => ({ group: "Cloud", item: "Example cloud", usd: 12.34, basis: "billed", counted: true, note: "made up", ...over });
const month = (key, over) => ({ month: key, updated_at: "2026-12-25T03:00:00Z", cap_usd: 50, items: [cost()], ...over });

test("a month is sent with its known fields only, after one request that keeps the token in a header", async () => {
  reply = () => Response.json({ "bill_2026-12": month("2026-12", { extra: 1, items: [cost({ extra: 2 }), cost({ group: "Other", note: undefined })] }) });
  const { status, body } = await call();
  assert.equal(status, 200);
  assert.deepEqual(body, {
    configured: true,
    months: [month("2026-12", { items: [cost(), cost({ group: "Other", note: "" })] })],
    skipped: [],
  });
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, "https://global-config.example.invalid/ecfg_example/items");
  assert.deepEqual(requests[0].options.headers, { Authorization: `Bearer ${TOKEN}` });
  assert.ok(requests[0].options.signal instanceof AbortSignal);
  assert.equal(queries, 0);
});

test("an unknown cost stays null and a refund stays negative", async () => {
  const items = [cost({ usd: null, basis: "unknown" }), cost({ item: "Example refund", usd: -1.2 })];
  reply = () => Response.json({ "bill_2026-12": month("2026-12", { items }) });
  assert.deepEqual((await call()).body.months[0].items.map((i) => i.usd), [null, -1.2]);
});

test("no storage set up: empty, and nothing is fetched", async () => {
  for (const value of [undefined, "  "]) {
    if (value === undefined) delete process.env.GLOBAL_CONFIG;
    else process.env.GLOBAL_CONFIG = value;
    const { status, body } = await call();
    assert.equal(status, 200);
    assert.deepEqual(body, { configured: false, months: [], skipped: [] });
  }
  assert.equal(requests.length, 0);
});

const failures = {
  "a network error": () => { throw new TypeError(`fetch failed for ${CONNECTION}`); },
  "a 500": () => new Response(TOKEN, { status: 500 }),
  "bad JSON": () => new Response(TOKEN),
  "a list instead of an object": () => Response.json([TOKEN]),
};
const badConnections = {
  "a connection string that is no URL": `not a url ${TOKEN}`,
  "a plain http address": `http://global-config.example.invalid/x?token=${TOKEN}`,
  "a connection string with no token": `https://global-config.example.invalid/${TOKEN}`,
};

for (const [name, fail] of Object.entries({ ...failures, ...badConnections })) {
  test(`${name} is a 502 that never shows the token`, async () => {
    if (typeof fail === "string") process.env.GLOBAL_CONFIG = fail;
    else reply = fail;
    const { status, body, text } = await call();
    assert.equal(status, 502);
    assert.deepEqual(body, { error: "Could not read the bill storage" });
    assert.ok(!text.includes(TOKEN));
    assert.equal(logged.length, 1);
    assert.ok(!logged[0].includes(TOKEN), logged[0]);
    if (typeof fail === "string") assert.equal(requests.length, 0);
  });
}

const line = (over) => ({ name: "Example part", usd: 6.17, ...over });
const detail = (lines, title = "What the Example cost was for") => ({ title, lines });

test("notes, titles, lines and detail are sent on, and fields the page does not know are dropped", async () => {
  const item = cost({
    title: "Example cloud, from Example Inc", extra: 1,
    lines: [line({ note: "made up", extra: 1 }), line({ name: "Example other part" })],
    detail: { ...detail([line({ extra: 1 }), line({ name: "Example rest", explained: false, note: "not yet" })]), extra: 1 },
  });
  const value = month("2026-12", { note: "Example note.", group_notes: { Cloud: "Example sentence." }, items: [item] });
  reply = () => Response.json({ "bill_2026-12": value });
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
  reply = () => Response.json({ "bill_2026-12": month("2026-12", { items }) });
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
    reply = () => Response.json({ "bill_2026-11": value, "bill_2026-12": month("2026-12") });
    const { body } = await call();
    assert.deepEqual(body.months.map((m) => m.month), ["2026-12"]);
    assert.deepEqual(body.skipped.map((s) => s.month), ["2026-11"]);
    assert.ok(body.skipped[0].reason);
    assert.ok(!body.skipped[0].reason.includes("98765"), body.skipped[0].reason);
  });
}

test("other keys are ignored, and both lists are newest first", async () => {
  reply = () => Response.json({
    "bill_2026-09": month("2026-09"), "bill_2027-01": month("2027-01"), "bill_2026-10": null, "bill_2026-12": null,
    "bill_2026-13": month("2026-13"), bill_latest: {}, other: "x",
  });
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
