// A person's review of why the tasks of an OSWorld full-list pass failed (KAN-681): the database table run_reviews
// (dashboard/schema/run_reviews.sql), written by hand. The site only reads it.
import { typedRows, WAIT_MS, within } from "./db.js";

const KINDS = new Set(["misread the screen", "misclick", "acted too early", "went in circles", "surprise on screen",
  "blocked or had no access", "did something other than asked", "should have said it can't be done",
  "stopped without checking", "ran out of steps or money", "the test's own fault", "can't tell"]);

const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const isText = (v) => typeof v === "string" && v.trim() !== "";
const isLine = (v) => isText(v) && !/[\r\n]/.test(v);
const noStep = (v) => v === undefined || v === null || v === "";
const isDate = (v) => /^\d{4}-\d{2}-\d{2}$/.test(v) && !Number.isNaN(Date.parse(v)) && new Date(v).toISOString().startsWith(v);

// The sorted run ids, as the page's keys are written.
const isKey = (id) => /^\d+(,\d+)*$/.test(id) && [...new Set(id.split(","))].sort().join(",") === id;

// Why one task of a review is wrong, or null.
function taskProblem(t, seen) {
  if (!isObject(t)) return "not an object";
  if (!isText(t.task)) return "task must be text";
  if (seen.has(t.task)) return "the task is listed twice";
  seen.add(t.task);
  if (!KINDS.has(t.kind)) return "kind is not on the list";
  if (!isLine(t.why)) return "why must be one line of text";
  if (!isLine(t.note)) return "note must be one line of text";
  if (!noStep(t.step) && !(Number.isInteger(t.step) && t.step >= 1)) return "step must be a whole number, 1 or more, or empty";
  if (typeof t.sure !== "boolean") return "sure must be true or false";
  return null;
}

// Why an entry is skipped, or null. A reason never repeats stored text.
function problem(id, entry) {
  if (!isKey(id)) return "the key is not run ids, sorted and joined by commas";
  if (!isObject(entry)) return "the value is not an object";
  if (typeof entry.reviewed !== "string" || !isDate(entry.reviewed)) return "reviewed must be a date, YYYY-MM-DD";
  if (entry.not_run_why !== undefined && !isText(entry.not_run_why)) return "not_run_why must be text";
  if (!Array.isArray(entry.tasks)) return "tasks must be a list";
  const seen = new Set();
  for (const [i, t] of entry.tasks.entries()) {
    const reason = taskProblem(t, seen);
    if (reason) return `task ${i + 1}: ${reason}`;
  }
  return null;
}

const sent = ({ reviewed, not_run_why, tasks }) => ({
  reviewed,
  ...(not_run_why === undefined ? {} : { not_run_why }),
  tasks: tasks.map(({ task, kind, why, note, step, sure }) => ({ task, kind, why, note, step: noStep(step) ? null : step, sure })),
});

// {run ids: {reviewed, not_run_why?, tasks}}, {} without the table, or null when it could not be read. Never throws.
export async function readReviews() {
  let rows;
  try {
    rows = await within(WAIT_MS, typedRows("SELECT run_ids, entry FROM run_reviews"));
  } catch (err) {
    console.error("Could not read the run reviews:", err.code ?? err.name);
    return null;
  }
  const reviews = {};
  for (const { run_ids: id, entry } of rows ?? []) {
    const reason = problem(id, entry);
    if (reason) console.error(`run_reviews: ${id} is skipped: ${reason}`);
    else reviews[id] = sent(entry);
  }
  return reviews;
}
