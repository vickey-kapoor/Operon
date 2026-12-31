// KAN-383: the connection string given to pg says sslmode=verify-full outright. Nothing connects: a Client only
// reads the string. A file of its own, because pg warns once a process.
import assert from "node:assert/strict";
import { test } from "node:test";
import pg from "pg";

// db() keeps one pool, so each string gets a module of its own.
let fresh = 0;
async function pooled(url) {
  process.env.DASHBOARD_DATABASE_URL = url;
  const { db } = await import(`../server/db.js?${++fresh}`);
  return db().options;
}

const URL_OF = (password, query = "") => `postgres://reader:${password}@db.example.invalid/evals${query}`;

test("prefer, require and verify-ca become verify-full, and pg warns of nothing", async (t) => {
  const warned = t.mock.method(process, "emitWarning", () => {});
  for (const mode of ["prefer", "require", "verify-ca"]) {
    const options = await pooled(URL_OF("pw", `?sslmode=${mode}&channel_binding=require`));
    assert.equal(options.connectionString, URL_OF("pw", "?sslmode=verify-full&channel_binding=require"));
    new pg.Client(options);
  }
  assert.equal(warned.mock.callCount(), 0);
});

test("only the parameter changes: a password with odd text stays as typed", async () => {
  for (const password of ["sslmode=require", "a&sslmode=require&b", "p%40ss%3Fsslmode%3Drequire", "$1$&"]) {
    const options = await pooled(URL_OF(password, "?application_name=x&sslmode=require"));
    assert.equal(options.connectionString, URL_OF(password, "?application_name=x&sslmode=verify-full"));
    assert.equal(new pg.Client(options).password, decodeURIComponent(password));
  }
});

test("other modes, no sslmode and libpq compatibility are left as they are", async () => {
  for (const query of ["", "?sslmode=disable", "?sslmode=no-verify", "?sslmode=verify-full", "?sslmode=required",
    "?uselibpqcompat=true&sslmode=require", "?sslmode=require&uselibpqcompat=true"]) {
    assert.equal((await pooled(URL_OF("pw", query))).connectionString, URL_OF("pw", query));
  }
});
