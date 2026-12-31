// Shared Postgres access for the API routes. DASHBOARD_DATABASE_URL is the
// read-only role's connection string; it comes first because Vercel's Neon
// integration manages DATABASE_URL (POSTGRES_URL on older setups), which holds
// the owner role and can't be edited. evals/dashboard.py writes the tables, except the ones typed by hand. One small pool per function instance is plenty for a dashboard.
import { createHash } from "node:crypto";
import pg from "pg";

let pool;

export const databaseUrl = () => process.env.DASHBOARD_DATABASE_URL || process.env.DATABASE_URL || process.env.POSTGRES_URL;

// pg warns that prefer, require and verify-ca mean verify-full today, so say verify-full. Only that parameter is
// touched, after the "@": writing the URL out again could change the password.
function verifyFull(url) {
  const query = url.indexOf("?", url.lastIndexOf("@") + 1);
  if (query < 0 || /[?&]uselibpqcompat=true(&|$)/.test(url.slice(query))) return url;
  return url.slice(0, query) + url.slice(query).replace(/([?&]sslmode=)(prefer|require|verify-ca)(?=&|$)/g, "$1verify-full");
}

export function db() {
  const connectionString = databaseUrl();
  if (!connectionString) throw new Error("DATABASE_URL is not set");
  pool ??= new pg.Pool({ connectionString: verifyFull(connectionString), max: 2, idleTimeoutMillis: 10_000 });
  return pool;
}

// live_bench's own stamp format (20261024T012945Z), which the page parses.
export const STAMP = `to_char(started_at AT TIME ZONE 'UTC', 'YYYYMMDD"T"HH24MISS"Z"')`;

// The rows, or null while the table does not exist yet (before the first import): Postgres's 42P01, and only that.
export async function rowsOrNull(sql, params) {
  try {
    return (await db().query(sql, params)).rows;
  } catch (err) {
    if (err.code === "42P01") return null;
    throw err;
  }
}

// The rows of a table written by hand (dashboard/schema/typed_costs.sql, run_reviews.sql), or null without a database
// or before the table exists.
export async function typedRows(sql) {
  return databaseUrl() ? rowsOrNull(sql) : null;
}

export const WAIT_MS = 5000;

// `promise`, or a TimeoutError after `ms`: a database that never answers must not hold back the rest.
export function within(ms, promise) {
  let timer;
  const late = new Promise((_, reject) => {
    timer = setTimeout(() => reject(Object.assign(new Error(), { name: "TimeoutError" })), ms);
  });
  return Promise.race([promise, late]).finally(() => clearTimeout(timer));
}

// How long the browser may reuse an answer that only the import writes.
export const IMPORTED_MAX_AGE = 600;

// If-None-Match may list several tags or be "*"; a proxy that compresses the answer marks the tag "W/".
const sameTag = (header, etag) => (header ?? "").split(",").map((tag) => tag.trim().replace(/^W\//, ""))
  .some((tag) => tag === etag || tag === "*");

export function sendJson(res, status, body, { req, maxAge = 60 } = {}) {
  const text = JSON.stringify(body);
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  // Behind Vercel Authentication, so only the viewer's browser may cache it.
  res.setHeader("Cache-Control", status === 200 ? `private, max-age=${maxAge}` : "no-store");
  if (status === 200) {
    // A hash of what is sent, not max(imported_at): cost corrections, backfills and link cleanup (evals/dashboard.py)
    // change rows without moving it, and a deploy can change an answer's shape.
    const etag = `"${createHash("sha256").update(text).digest("base64url")}"`;
    res.setHeader("ETag", etag);
    if (sameTag(req?.headers?.["if-none-match"], etag)) {
      res.statusCode = 304;
      return res.end();
    }
  }
  res.end(text);
}

export async function handle(req, res, fn, maxAge) {
  try {
    sendJson(res, 200, await fn(), { req, maxAge });
  } catch (err) {
    if (err.status) return sendJson(res, err.status, { error: err.message });
    console.error(err);
    sendJson(res, 500, { error: "Could not read the benchmark database" });
  }
}
