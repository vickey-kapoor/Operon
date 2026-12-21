// Lists or deletes benchmark files in the Vercel Blob store for evals/dashboard.py's
// cleanup-blobs command (KAN-386). BLOB_READ_WRITE_TOKEN comes from the environment.
//   node blob-cleanup.mjs list    prints every bench/ file as a JSON list of {url, pathname, size, uploadedAt}
//   node blob-cleanup.mjs delete  reads a JSON list of bench/ URLs on stdin, deletes them, prints the count
// Deleted files cannot be brought back: the Python side only calls delete with a list a person approved.
import { del, list } from "@vercel/blob";

const BATCH = 100;

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  return JSON.parse(Buffer.concat(chunks).toString("utf8"));
}

const mode = process.argv[2];
if (mode === "list") {
  const blobs = [];
  let cursor;
  do {
    const page = await list({ prefix: "bench/", limit: 1000, cursor });
    for (const b of page.blobs) {
      blobs.push({ url: b.url, pathname: b.pathname, size: b.size, uploadedAt: new Date(b.uploadedAt).toISOString() });
    }
    cursor = page.hasMore ? page.cursor : undefined;
  } while (cursor);
  process.stdout.write(JSON.stringify(blobs));
} else if (mode === "delete") {
  const urls = await readStdin();
  if (!Array.isArray(urls) || urls.some((u) => typeof u !== "string" || !new URL(u).pathname.startsWith("/bench/"))) {
    console.error("delete takes a JSON list of bench/ file URLs");
    process.exit(2);
  }
  let deleted = 0;
  for (let i = 0; i < urls.length; i += BATCH) {
    await del(urls.slice(i, i + BATCH));
    deleted += Math.min(BATCH, urls.length - i);
  }
  process.stdout.write(JSON.stringify(deleted));
} else {
  console.error("usage: node blob-cleanup.mjs list|delete");
  process.exit(2);
}
