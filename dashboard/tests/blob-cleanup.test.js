// KAN-386: the blob cleanup script refuses to delete anything outside bench/ before it calls the store.
// No network: the refusal comes before any Vercel Blob call, and no token is set.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const SCRIPT = fileURLToPath(new URL("../scripts/blob-cleanup.mjs", import.meta.url));

function runDelete(urls) {
  const env = { ...process.env };
  delete env.BLOB_READ_WRITE_TOKEN;
  return spawnSync(process.execPath, [SCRIPT, "delete"], { input: JSON.stringify(urls), env, encoding: "utf8" });
}

test("delete refuses a URL outside bench/ and deletes nothing", () => {
  const result = runDelete(["https://store.example/bench/run/final.jpg", "https://store.example/other/keep.png"]);
  assert.equal(result.status, 2);
  assert.match(result.stderr, /JSON list of bench\/ file URLs/);
});

test("delete refuses a list that is not URLs", () => {
  assert.equal(runDelete({ url: "https://store.example/bench/a.png" }).status, 2);
  assert.equal(runDelete([42]).status, 2);
});
