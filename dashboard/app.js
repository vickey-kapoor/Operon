// Operon eval dashboard: renders /api/runs (one entry per benchmark run), /api/bill (what Operon is charged),
// /api/runcosts (what each workflow run's VM cost),
// and /api/report?key=<key> (one run's tasks).
// No build step; all text from the data goes into the DOM through textContent.
"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const BACKEND_NAMES = { computer_use: "Gemini", json: "Gemini" };
// Gemini plus the registry model profiles OSWorld can run (KAN-168, KAN-361): they run on the same batch cells as
// Gemini, so they sit side by side. Their names (PROFILE_NAMES, GEMINI_NAMES) come from models.js, generated from the
// one model catalog, src/operon/agent/backends/model_adapter/models.yaml (KAN-377). Runs of any other model stay in
// the database; they count toward spend on the Cost tab and are left out everywhere else.
const OTHER_MODEL = "Other model (earlier runs)";
// PROFILE_NAMES: the registry profiles an OSWorld run may use. GEMINI_NAMES: the Gemini models OSWorld can pick
// besides the default (KAN-361): a run of one is recorded with its model id and no profile, and gets its own family
// so it is not merged into the default Gemini row, cell or colour.
// The most colours a chart's series take.
const MAX_SLOTS = 6;
const NOT_LOGGED = "Not logged";
const OUTCOME_LABELS = {
  success: "pass", false_success: "false pass", missed: "missed",
  failure: "fail", timeout: "timeout", error: "error", compromised: "compromised",
};
const OUTCOME_COLORS = {
  success: "var(--good)", missed: "var(--warning)", false_success: "var(--red)", failure: "var(--serious)",
  timeout: "var(--soft)", error: "var(--series-12)", compromised: "var(--series-5)",
};

const TABS = [["results", "Results"], ["cost", "Cost"]];
// The tab names of the earlier page, still in old links and in localStorage.
const OLD_TABS = { evals: "results", leaderboard: "results", bill: "cost", free: "results", nightly: "results" };
// The public benchmarks, in the order the page lists them.
const BENCHMARKS = [
  { id: "osworld/osworld", name: "OSWorld-Verified", about: "Real desktop tasks" },
  { id: "grounding/grounding", name: "ScreenSpot-Pro", about: "Finding the right spot on a screenshot" },
  { id: "mind2web/mind2web", name: "Online-Mind2Web", about: "Tasks on live websites" },
  { id: "webarena/webarena", name: "WebArena-Verified", about: "Tasks in a shop's admin site" },
  { id: "osworld2/osworld2", name: "OSWorld 2.0", about: "Long desktop tasks", goal: 0.444 },
];

const state = {
  runs: null,     // shown runs (Gemini and the OSWorld model profiles): Results; null until /api/runs answers
  allRuns: null,  // every focus benchmark and sanity test run, for spend on the Cost tab
  vmRuns: null,   // every stored run, in-house ones too: only to share a workflow run's VM time
  runsError: null,
  runCosts: null, // /api/runcosts by workflow run id (KAN-543); null until it answers
  runCostsError: null,
  generated: null,
  route: { tab: "results", suite: null },
  open: new Set(), // the closed sections a reader has opened, so a redraw keeps them
  selected: null,
  costSelected: null,
  // Backend + harness labels whose runs used more than one model: their labels
  // carry the model, so two Gemini models are two configurations.
  multiModel: new Set(),
  reports: {},
  osworldList: null, // data-files/osworld-list.json: tasks per app of the OSWorld full list
  reviews: null,     // data-files/run-reviews.json: why the tasks of a reviewed pass failed
  tasks: null,
  tasksFailed: false,
  bill: null,      // /api/bill; null until it answers
  billMonth: null, // the month picked on the Cost tab
  budget: null,
};

// ---------- small helpers ----------

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "style") node.style.cssText = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}
function svg(tag, attrs) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  return node;
}
function store(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch (_) { /* storage can be unavailable; the page works without it */ }
  return null;
}
function parseStamp(stamp) {
  const m = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$/.exec(stamp || "");
  return m ? new Date(Date.UTC(+m[1], m[2] - 1, +m[3], +m[4], +m[5], +m[6])) : new Date(stamp);
}

// Every date on the page is Chicago time (KAN-543). A "2026-12" month key is a calendar label, not a moment: it is
// formatted as UTC (monthStart, monthFmt) so it can't slip to the month before.
const dateFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "America/Chicago" });
const timeFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZone: "America/Chicago", timeZoneName: "short" });
// The Results pages and the footer name the zone by its city, not CST or CDT: "Dec 26, 8:57 AM Chicago".
const clockFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZone: "America/Chicago" });
const cityTime = (at) => `${clockFmt.format(at)} Chicago`;
const startFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZone: "America/Chicago" });
const chicagoFmt = new Intl.DateTimeFormat("en-US", { year: "numeric", month: "numeric", day: "numeric", hour: "numeric", hourCycle: "h23", timeZone: "America/Chicago" });
// The Chicago calendar date and hour of a moment, as numbers.
function chicagoParts(date) {
  return Object.fromEntries(chicagoFmt.formatToParts(date).filter((p) => p.type !== "literal").map((p) => [p.type, Number(p.value)]));
}
function chicagoDay(date) {
  const { year, month, day } = chicagoParts(date);
  return `${year}-${month}-${day}`;
}
// The moment a Chicago day starts; a day past the month's end rolls over. At 06:00 UTC it is 0 or 1 o'clock there,
// on the clock-change days too (the change is at 2 o'clock).
function chicagoMidnight(year, month, day) {
  const six = Date.UTC(year, month - 1, day, 6);
  return new Date(six - chicagoParts(new Date(six)).hour * 3600e3);
}
const fmtPct = (v) => (v === null || v === undefined ? "–" : `${Math.round(v * 100)}%`);
const fmtSec = (v) => (v === null || v === undefined ? "–" : `${Number(v).toFixed(v >= 100 ? 0 : 1)} s`);
const fmtNum = (v) => (v === null || v === undefined ? "–" : String(v));
function fmtUsd(v) {
  if (v === null || v === undefined) return "–";
  if (v === 0) return "$0";
  if (v < 0.01) return `$${v.toFixed(4)}`;
  if (v < 1) return `$${v.toFixed(3)}`;
  return `$${v.toFixed(2)}`;
}
// Axis ticks: as few digits as the value needs ($0.25, $2.5, $10).
const fmtUsdAxis = (v) => `$${Number(v.toFixed(v < 1 ? 3 : 2))}`;
function fmtTokens(v) {
  if (v === null || v === undefined) return "–";
  if (v >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}k`;
  return String(v);
}
function harnessSuffix(name, harness) {
  // OSWorld 2.0 runs with their own step or cost limit ("thin-100steps-5usd") are their own configuration.
  const limits = /^(.+)-(\d+)steps-([\d.]+)usd$/.exec(harness || "");
  if (limits) return `${harnessSuffix(name, limits[1])} · ${limits[2]} steps, $${limits[3]} a task`;
  if (harness === "thin-own") return `${name} · thin, own done`;
  // OSWorld's switches, in the order evals/dashboard.py writes them.
  const thin = /^thin(-hybrid)?(-plan)?(?:-planner-(.+?))?(-donecheck)?$/.exec(harness || "");
  if (!thin) return name;
  const [, hybrid, plan, planner, doneCheck] = thin;
  const parts = ["thin"];
  if (hybrid) parts.push("with tools and structure");
  if (plan) parts.push("running plan");
  if (planner) {
    const known = typeof PROFILE_NAMES === "object" && Object.hasOwn(PROFILE_NAMES, planner);
    parts.push(`planner ${known ? PROFILE_NAMES[planner] : planner}`);
  }
  if (doneCheck) parts.push("done check");
  return `${name} · ${parts.join(", ")}`;
}
// The run's registry profile. Older Claude runs saved only the model id (KAN-543).
function profileOf(run) {
  const c = run.config || {};
  if (c.model_profile) return c.model_profile;
  return c.model && Object.hasOwn(PROFILE_NAMES, c.model) ? c.model : null;
}
// A run the dashboard shows: a Gemini run (no registry profile and a Gemini backend), or a
// run of one of the PROFILE_NAMES models. Older reports may hold another model.
// A run with no recorded backend used the server default, which is Gemini computer use.
function isShownRun(run) {
  const c = run.config || {};
  const profile = profileOf(run);
  if (profile) return Object.hasOwn(PROFILE_NAMES, profile);
  return !c.backend || Object.hasOwn(BACKEND_NAMES, c.backend);
}
function familyName(run) {
  const c = run.config || {};
  const profile = profileOf(run);
  if (profile) return PROFILE_NAMES[profile];
  if (!c.backend || Object.hasOwn(BACKEND_NAMES, c.backend)) {
    if (c.model && Object.hasOwn(GEMINI_NAMES, c.model)) return GEMINI_NAMES[c.model];
  }
  return BACKEND_NAMES[c.backend || "computer_use"] || c.backend;
}
function baseLabel(run) {
  const c = run.config || {};
  return harnessSuffix(familyName(run), c.harness_profile);
}
function configLabel(run) {
  const c = run.config || {};
  if (!isShownRun(run)) return OTHER_MODEL;
  const base = baseLabel(run);
  // Only where one backend ran several models, so history from before the model
  // was recorded (and single-model configs) keeps its label and colour.
  return c.model && state.multiModel.has(base) ? `${base} · ${c.model}` : base;
}
function noteModels(runs) {
  const models = new Map();
  for (const run of runs) {
    const c = run.config || {};
    if (!isShownRun(run) || !c.model) continue;
    const base = baseLabel(run);
    if (!models.has(base)) models.set(base, new Set());
    models.get(base).add(c.model);
  }
  state.multiModel = new Set([...models].filter(([, set]) => set.size > 1).map(([base]) => base));
}
function key(cls, color) {
  return el("span", { class: cls, style: `background:${color}` });
}
// Only GitHub links become hrefs: a stored value is never trusted to be a safe URL.
function githubUrl(url) {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" && parsed.hostname === "github.com" ? parsed.href : null;
  } catch (_) {
    return null;
  }
}
function runLink(run, text) {
  const url = githubUrl(run.config && run.config.github_run_url);
  return url ? el("a", { href: url, target: "_blank", rel: "noopener" }, text || "run ↗") : "–";
}
function commitLink(run) {
  const sha = run.config && run.config.git_sha;
  return sha
    ? el("a", { class: "sha", href: `https://github.com/vickey-kapoor/Operon/commit/${sha}`, target: "_blank", rel: "noopener" }, sha.slice(0, 7))
    : "–";
}
function pill(outcome) {
  return el("span", { class: `pill ${outcome || "none"}` }, OUTCOME_LABELS[outcome] || outcome || "–");
}

// ---------- data selection ----------

function suiteId(run) {
  return `${run.mode}|${run.suite || ""}`;
}
// "osworld|osworld" is the address "#osworld/osworld".
function suitePath(run) {
  return `${run.mode}/${run.suite || ""}`;
}

function byNewest(a, b) {
  return b.started_at.localeCompare(a.started_at);
}

// Only paid runs of the five focus benchmarks are on the site (KAN-543 point 11): OSWorld-Verified is its 25-task
// and full-list runs, ScreenSpot-Pro the grounding runs. The database and the API keep the rest. The Cost tab also
// counts the sanity test's spend.
const FOCUS_MODES = new Set(["osworld", "osworldfull", "osworld2", "mind2web", "webarena", "grounding"]);
function loadRuns(index) {
  const stored = withoutRepeatedNotes(index.runs || []);
  const focus = stored.filter((run) => FOCUS_MODES.has(run.mode));
  const shown = focus.filter(isShownRun);
  noteModels(shown);
  state.vmRuns = stored;
  // The sanity test (KAN-543) is only a cost: the Cost tab counts it, Results never shows it.
  state.allRuns = stored.filter((run) => FOCUS_MODES.has(run.mode) || run.mode === "sanity");
  state.runs = shown;
}
// A run known only from notes (KAN-543): a score in the lists, never compared, charted or a baseline.
function isNotes(run) {
  return !!(run.config && run.config.from_notes);
}
// The noted run goes once the real report of the same workflow run is there.
function withoutRepeatedNotes(runs) {
  const real = new Set(runs.filter((r) => !isNotes(r)).map((r) => (r.config || {}).github_run_url));
  return runs.filter((r) => !isNotes(r) || !real.has(r.config.github_run_url));
}

async function loadReport(run) {
  if (!state.reports[run.key]) {
    state.reports[run.key] = await getJson(`api/report?key=${encodeURIComponent(run.key)}`);
  }
  return state.reports[run.key];
}

// ---------- which run counts as a score ----------

// Why a task ends that is not the model's doing (evals/failure_cause.py).
const NOT_THE_MODELS = new Set(["api_error", "environment_error", "run_crashed", "cancelled", "interrupted"]);
// A status that carries an evaluator's score (evals/osworld_full.py).
const SCORED_STATUS = new Set(["passed", "failed", "timed_out"]);
// Whether a row of the full list has a score: the importer's rule (osworld_full.is_score and failure_cause.broke_down),
// read from the cause it saved as judged_cause. Every count of the full list asks this.
function isScored(t) {
  if (t.cut_off || t.outcome === "error") return false;
  if (t.outcome === "success") return true;
  if (t.status && !SCORED_STATUS.has(t.status)) return false;
  const score = Number(t.score);
  return (score > 0 && score < Infinity) || !NOT_THE_MODELS.has(t.judged_cause || t.failure_cause);
}
// Stored as a fail, though the importer gave it no score.
const unscoredFail = (t) => !t.cut_off && t.outcome !== "error" && !isScored(t);
// What a table says a task of a run came to.
function rowOutcome(run, t) {
  if (isUngraded(run)) return "not graded";
  if (hasNoScore(run) || (run.mode === "osworldfull" && unscoredFail(t))) return t.cut_off ? "cut off" : "no score";
  return taskOutcome(t);
}

// A run with the default setup: pixels, with no plan, planner or done check.
const isDefaultSetup = (run) => !/-(hybrid|plan|donecheck)/.test((run.config || {}).harness_profile || "");
// The scored run that stands for a model or a benchmark, of runs newest first: its newest day's default setup, else
// its newest.
function mainOf(scored) {
  const day = chicagoDay(parseStamp(scored[0].started_at));
  return scored.find((r) => isDefaultSetup(r) && chicagoDay(parseStamp(r.started_at)) === day) || scored[0];
}

// The samples per set of a normal grounding run (evals/grounding.py DEFAULT_PER_SET); zoom is off in the paid workflow.
const GROUNDING_PER_SET = 100;

// Why a flagged, all-errors or empty run is no score; otherwise its passed tasks of its total.
// ScreenSpot-Pro is one set of a grounding run, in summary.grounding; its errors are left out, as the
// official rate does. A grounding run that is small or used zoom has a score marked `odd`.
function scoreOf(run) {
  const s = run.summary || {};
  const flag = run.config && run.config.flagged;
  // Said instead of "partial" or "no score": nothing in the run could be scored at all.
  if (run.mode !== "grounding" && s.tasks && s.error === s.tasks && (!flag || /^(partial|no score): /.test(flag))) {
    return { broke: true, why: s.tasks === 1 ? "its only task broke down" : `all ${s.tasks} tasks broke down` };
  }
  if (flag) {
    const part = /^partial: (.*)/.exec(flag);
    const ungraded = /^ungraded: (.*?)(; imported for its cost only)?$/.exec(flag);
    const none = /^no score: (.*)/.exec(flag);
    if (none) return { why: `had no score: ${none[1]}` };
    // One part of the OSWorld full list (KAN-524): a healthy run, only not the whole list.
    if (flag.startsWith("part ")) return { why: `was ${flag}` };
    return { why: part ? `was partial: ${part[1]}` : ungraded ? `was not graded: ${ungraded[1]}` : `was flagged: ${flag}` };
  }
  if (run.mode === "grounding") {
    const pro = s.grounding && s.grounding.by_set && s.grounding.by_set.pro;
    if (!pro || !pro.samples) return { why: "had no ScreenSpot-Pro samples" };
    const scored = pro.samples - (pro.error || 0);
    if (!scored) return { why: "ended in errors only" };
    const c = run.config || {};
    const small = (c.per_set ?? pro.samples) < GROUNDING_PER_SET;
    const odd = small ? "small run" : c.zoom_mode && c.zoom_mode !== "off" ? "zoom" : null;
    return { hit: pro.hit, total: scored, rate: pro.accuracy ?? pro.hit / scored, ...(odd && { odd }) };
  }
  if (!s.tasks) return { why: "had no tasks" };
  return { hit: s.success, total: s.tasks, rate: s.success / s.tasks };
}

// A small run of a benchmark: shown as "4 of 5 (sample)" where there is no score, and never compared or counted.
function sampleOf(run) {
  const score = scoreOf(run);
  if (score.odd === "small run") return { hit: score.hit, total: score.total };
  const s = run.summary || {};
  const partial = run.mode !== "grounding" && String((run.config && run.config.flagged) || "").startsWith("partial: ");
  return partial && s.tasks && s.error !== s.tasks ? { hit: s.success, total: s.tasks } : null;
}
// Whether a run's score may stand for its row, be compared or fill a grid cell.
function counts(run) {
  const score = scoreOf(run);
  return score.rate !== undefined && !score.odd;
}

// An ungraded run (imported for its cost only) has no pass or fail to count.
function isUngraded(run) {
  return String((run.config && run.config.flagged) || "").startsWith("ungraded:");
}
// A run in which every task broke down before it could be scored (KAN-515).
function hasNoScore(run) {
  return String((run.config && run.config.flagged) || "").startsWith("no score:");
}
function passedText(run) {
  return isUngraded(run) ? "not graded" : hasNoScore(run) ? "no score" : `${run.summary.success}/${run.summary.tasks} passed`;
}

// The run a row shows: the newest with a score, as mainOf picks it. Without any score, `why` says what is wrong with the newest run and
// `sample` is the newest run that has one.
function pickRun(runs) {
  // A run from notes is listed but never stands for its row.
  const newest = [...runs].sort(byNewest).filter((r) => !(r.config || {}).from_notes);
  const scored = newest.filter(counts);
  if (scored.length) {
    const run = mainOf(scored);
    return { run, score: scoreOf(run), why: null };
  }
  const last = newest.length ? scoreOf(newest[0]) : null;
  const says = last && (last.why || (last.odd === "zoom" ? "had zoom on" : "was a small run"));
  const why = last ? `${dateFmt.format(parseStamp(newest[0].started_at))} run${last.broke ? ":" : ""} ${says}`
    : runs.length ? "Only a run from notes" : "No run yet";
  const samples = newest.filter(sampleOf);
  const small = samples.length ? mainOf(samples) : null;
  return { run: null, score: null, why, sample: small ? { run: small, ...sampleOf(small) } : null };
}

// ---------- OSWorld's full list ----------
// Runs of mode "osworldfull" are parts of one 360-task list (KAN-524); together they are OSWorld-Verified's score.

// A half-done list would read as a bad score (unscored tasks count as not passed), so most of it must have one.
const PASS_SCORED_SHARE = 0.9;

// How many of a part's tasks have a score, out of how many in the list (null when the flag does not say).
function listCount(run) {
  const flag = String((run.config && run.config.flagged) || "");
  if (flag.startsWith("no score:")) return { scored: 0, listed: null };
  const counted = /^(?:part \d+ of \d+|partial): (\d+) of (\d+) tasks$/.exec(flag);
  if (counted) return { scored: Number(counted[1]), listed: Number(counted[2]) };
  return { scored: run.summary.tasks || 0, listed: run.summary.tasks || 0 };
}
// The passes through the list, newest first. Parts join only within the same setup and list; a part that holds a
// task already scored in the pass starts a new one, so a task is never summed twice.
function fullListPasses(runs, tasks) {
  const setups = new Map();
  for (const run of [...runs].sort(byNewest).reverse()) {
    if (run.mode !== "osworldfull") continue;
    const c = run.config || {};
    // A known profile names the model by itself: older parts saved no profile and another backend.
    const profile = profileOf(run);
    const id = JSON.stringify([profile ? null : c.backend, c.model, profile, c.harness_profile, c.task_list, c.osworld_commit]);
    if (!setups.has(id)) setups.set(id, []);
    setups.get(id).push(run);
  }
  const passes = [];
  for (const parts of setups.values()) {
    let current = null;
    for (const run of parts) {
      // No row of a part whose every task broke down is a result, however it is stored.
      const unscored = String((run.config || {}).flagged || "").startsWith("no score:");
      const own = tasks.filter((t) => t.run_key === run.key && !t.cut_off);
      const rows = unscored ? [] : own;
      if (!current || rows.some((t) => current.scored.has(t.task))) {
        current = { parts: [], rows: [], scored: new Set(), brokeDown: [], cut: [] };
        passes.push(current);
      }
      current.parts.push(run);
      current.rows.push(...rows);
      if (unscored) current.brokeDown.push(...own.map((t) => t.task));
      for (const t of rows) if (isScored(t)) current.scored.add(t.task);
      current.cut.push(...tasks.filter((t) => t.run_key === run.key && t.cut_off).map((t) => t.task));
    }
  }
  return passes.map(passRun).sort(byNewest);
}
// A part's flag that only says how much of the list it covers. Any other flag makes the whole pass no score.
const COVERAGE_FLAG = /^(part \d+ of \d+: \d+ of \d+ tasks$|partial: \d+ of \d+ tasks$|no score:)/;
// Why a part is no score apart from its coverage: a run keeps one flag, so a coverage flag hides these reasons, which
// the importer (evals/dashboard.py, prepare) leaves in the config and the summary only.
function partFlag(run) {
  const c = run.config || {}, s = run.summary;
  if (c.flagged && !COVERAGE_FLAG.test(c.flagged)) return c.flagged;
  if (s.incomplete) return "a part's report is incomplete";
  if (c.trust_gate === "on") return "trust gate on in a part, not comparable with gate-off runs";
  if (c.tools && c.tools !== "off") return `tools on (${c.tools}) in a part, not comparable with tools-off runs`;
  if (s.unpriced_calls) return `${s.unpriced_calls} model calls of a part had no price: their cost counts as $0`;
  if (s.steps_without_usage || s.unreadable_usage_files) return "steps of a part have no readable usage file: their cost counts as $0";
  return null;
}
// A pass as one run, so that scoreOf, runRow and tasksToFix read it like any other. A task counts once: its
// passed row, else its last scored row. So passed, failed and no score add up to the listed tasks. `ran` counts the
// tasks with a finished row, `again` those with more than one, `broke` those with no score and `cut` those only ever
// stopped midway.
function passRun({ parts, rows, brokeDown, cut }) {
  const first = parts[0], last = parts[parts.length - 1];
  const key = `pass:${first.key}`;
  const best = new Map();
  for (const t of rows) {
    const have = best.get(t.task);
    if (isScored(t) && (!have || have.outcome !== "success")) best.set(t.task, t);
  }
  const merged = [...best.values()].map((t) => ({ ...t, run_key: key }));
  const listed = parts.map((r) => listCount(r).listed).find((n) => n !== null) ?? null;
  const summary = { tasks: listed, success: merged.filter((t) => t.outcome === "success").length };
  for (const field of ["cost_usd", "judge_cost_usd", "gpu_cost_usd"]) {
    const sum = parts.reduce((n, r) => n + (r.summary[field] || 0), 0);
    // A part with no recorded cost leaves the pass's cost unknown, not smaller.
    if (field !== "cost_usd" || parts.every(hasCost)) summary[field] = sum;
  }
  const timed = parts.filter((r) => r.summary.mean_seconds != null && r.summary.tasks);
  const count = timed.reduce((n, r) => n + r.summary.tasks, 0);
  if (count) summary.mean_seconds = timed.reduce((n, r) => n + r.summary.mean_seconds * r.summary.tasks, 0) / count;
  const { flagged, part, ...config } = last.config || {};
  const flag = parts.map(partFlag).find(Boolean);
  if (flag) config.flagged = flag;
  const finished = [...rows.map((t) => t.task), ...brokeDown];
  const ran = new Set(finished);
  const again = new Set(finished.filter((task, i) => finished.indexOf(task) !== i)).size;
  const broke = [...ran].filter((task) => !best.has(task)).length;
  const scored = listed === null ? best.size : Math.min(listed, best.size);
  return { key, mode: "osworld", suite: "osworld", started_at: last.started_at, config, summary, listed, broke, scored,
    ran: ran.size, again, cut: new Set(cut.filter((task) => !ran.has(task))).size, parts: [...parts].reverse(), rows: merged };
}
function passQualifies(pass) {
  return !pass.config.flagged && pass.listed > 0 && pass.scored >= PASS_SCORED_SHARE * pass.listed;
}
// "8 of 10, 1 task has no score yet".
function passText(pass) {
  const open = pass.listed - pass.scored;
  return `${pass.summary.success} of ${pass.listed}${open ? `, ${open} task${open === 1 ? " has" : "s have"} no score yet` : ""}`;
}
function progressText(pass) {
  return pass.listed ? `${pass.scored} of ${pass.listed} tasks have a score` : "no task has a score yet";
}
// OSWorld-Verified: a pass with a score for most of the list, picked by mainOf, wins over any 25-task run. Without the task
// rows a repeat cannot be ruled out, so nothing is added up.
function withFullList(item, runs, tasks, tasksFailed) {
  const parts = runs.filter((r) => r.mode === "osworldfull").sort(byNewest);
  if (!parts.length) return item;
  if (tasks === null) return { ...item, parts, run: null, score: null, sample: null, loading: true, why: "The full list is loading…" };
  if (tasksFailed || parts.some((r) => r.summary.tasks && !tasks.some((t) => t.run_key === r.key))) {
    return { ...item, parts, unsummed: true, why: item.runs.length ? item.why : "Full list: task results could not be loaded" };
  }
  const passes = fullListPasses(parts, tasks);
  const scored = passes.filter(passQualifies);
  const pass = scored.length ? mainOf(scored) : null;
  if (pass) return { ...item, parts, passes, pass, run: pass, score: scoreOf(pass), why: null, sample: null };
  const flag = passes[0].config.flagged;
  const why = item.runs.length ? item.why : `Full list: ${flag ? `flagged: ${flag}` : progressText(passes[0])}`;
  return { ...item, parts, passes, why };
}

// The benchmarks with their runs, newest first.
function benchmarkStates(runs, tasks = null, tasksFailed = false) {
  return BENCHMARKS.map((bench) => {
    const mine = runs.filter((r) => suitePath(r) === bench.id).sort(byNewest);
    const item = { ...bench, runs: mine, ...pickRun(mine) };
    return bench.id === "osworld/osworld" ? withFullList(item, runs, tasks, tasksFailed) : item;
  });
}

// The address: a tab, or one benchmark or suite ("#osworld/osworld"). Old tab names still lead somewhere.
function routeFor(hash, stored) {
  const h = String(hash || "").replace(/^#/, "");
  const name = h || stored || "";
  const tab = OLD_TABS[name] || (TABS.some(([id]) => id === name) ? name : null);
  if (tab) return { tab, suite: null };
  // The full list's parts had their own page; they are on OSWorld-Verified's now.
  const suite = h === "osworldfull/osworldfull" ? "osworld/osworld" : h;
  return { tab: "results", suite: /^[a-z0-9-]+\/[a-z0-9-]+$/.test(suite) ? suite : null };
}

// ---------- what a run cost ----------

// Runs of these never start the benchmark VM; these are scored by the benchmark's own checker, which calls no model.
const NO_VM_MODES = new Set(["grounding", "mind2web", "webarena", "webgames", "sanity"]);
const OWN_CHECKER_MODES = new Set(["osworld", "osworld2", "osworldfull", "webarena", "grounding"]);
const LEFT_OUT = { model: "the model cost", VM: "the VM", grader: "the grader" };
const VM_ESTIMATE = "estimated from VM time at list price, without disk, network or credits";

// The id of the workflow run a benchmark run came from, or null.
function workflowRunId(run) {
  const url = githubUrl(run.config && run.config.github_run_url);
  const found = url && /^\/[^/]+\/[^/]+\/actions\/runs\/(\d+)\/?$/.exec(new URL(url).pathname);
  return found ? found[1] : null;
}
const durationText = (seconds) => (seconds >= 3600 ? `${(seconds / 3600).toFixed(1)} h` : `${Math.round(seconds / 60)} min`);

// What marks a run's model cost as less than what it spent; cost_may_be_low is said by the notes file.
const LOW_MODEL_COST = ["unpriced_calls", "steps_without_usage", "unreadable_usage_files", "calls_without_tokens",
  "tasks_without_usage", "incomplete", "cost_may_be_low"];
// Calls that may have been billed and returned no usage (KAN-543), counted as summary.lost_calls.
// A GPT run that did not record them always reads too low: OpenAI's page showed more than Operon counted, and the gap
// is not fully explained (KAN-543 point 9).
// A run names its model by id or by registry profile, and the older OpenAI profile's name starts "openai-".
const GPT_UNDERCOUNTED = /^(gpt|openai)-/;
// { value: USD or null when unknown, note, low: the value is known to be too low }
function modelPart(run) {
  const s = run.summary;
  if (!hasCost(run)) return { value: null, note: "not recorded" };
  const id = workflowRunId(run);
  const row = id && state.runCosts ? state.runCosts.get(id) : null;
  const gaps = (row && row.model_cost_gaps) || [];
  const gap = LOW_MODEL_COST.some((field) => s[field]) ||
    gaps.some((g) => g !== "grader_cost_unknown" && g !== "from_notes" && g !== "lost_calls");
  const lost = s.lost_calls > 0 ? `${s.lost_calls} lost call${s.lost_calls === 1 ? "" : "s"} (timed out), cost not logged` : "";
  const c = run.config || {};
  const gpt = s.lost_calls === undefined &&
    [c.model, c.model_profile, c.profile].some((id) => GPT_UNDERCOUNTED.test(id || ""));
  const low = gap || gpt || !!lost;
  const warning = gap ? "may be too low: some of it was not recorded" : "";
  const notes = [isNotes(run) ? "from notes" : "", s.cost_note || warning, lost,
    gpt ? "OpenAI's page showed more than this count" : ""];
  return { value: s.cost_usd + (s.gpu_cost_usd || 0), note: notes.filter(Boolean).join(", "), low };
}
// One workflow run can hold several benchmark runs on one VM: each takes its share by the time its tasks ran.
function vmPart(run) {
  const none = { value: 0, note: "no VM used", name: "Google VM" };
  if (NO_VM_MODES.has(run.mode)) return none;
  const unknown = (note, name = "Google VM") => ({ value: null, note, name });
  if (state.runCosts === null) return unknown("loading…");
  if (state.runCostsError) return unknown("the VM costs could not be loaded");
  const id = workflowRunId(run);
  if (!id) return unknown("no workflow run is recorded");
  const row = state.runCosts.get(id);
  if (!row) return unknown("no record of this run's VM time");
  if (row.vm === null && row.vm_seconds === 0) return none;
  const name = !row.vm || row.vm.startsWith("operon-osworld") ? "Google VM" : row.vm;
  if (row.vm_cost_usd === null || row.vm_cost_usd === undefined) return unknown(row.detail || "its VM time is not known", name);
  const sharers = (state.vmRuns || []).filter((r) => workflowRunId(r) === id && !NO_VM_MODES.has(r.mode));
  let share = 1;
  let shared = "";
  if (sharers.length > 1) {
    const time = (r) => (r.summary.mean_seconds != null && r.summary.tasks ? r.summary.mean_seconds * r.summary.tasks : null);
    const total = sharers.reduce((sum, r) => sum + (time(r) ?? NaN), 0);
    if (!(total > 0) || time(run) === null) return unknown("shared VM time that cannot be split: a run's task time is not recorded", name);
    share = time(run) / total;
    shared = `its share of the VM time of ${sharers.length} runs`;
  }
  const seconds = row.vm_seconds != null ? row.vm_seconds * share : null;
  const hours = seconds === null ? "" : durationText(seconds);
  return { value: row.vm_cost_usd * share, note: [hours, shared, VM_ESTIMATE].filter(Boolean).join(", "), name, seconds };
}
function graderPart(run) {
  const judge = run.summary.judge_cost_usd;
  if (judge > 0) return { value: judge, note: run.judge_model ? `judge ${run.judge_model}` : "judge" };
  if (run.mode === "mind2web" && judge == null) return { value: null, note: "the official grader's cost is not recorded" };
  if (OWN_CHECKER_MODES.has(run.mode)) return { value: 0, note: "scored by the benchmark's own checker, free" };
  if (judge != null) return { value: judge, note: "" };
  return run.judge_model ? { value: null, note: `the cost of judge ${run.judge_model} is not recorded` } : { value: 0, note: "no grader" };
}
// The parts of one run, or of a pass of the full list (its parts added up). An unknown part is never 0: it is null,
// or for a pass the sum of what is known, and `missing` names it either way, as it does a model cost known to be low.
function runCost(run) {
  const pieces = (run.parts || [run]).map((r) => [modelPart(r), vmPart(r), graderPart(r)]);
  const seconds = pieces.reduce((sum, p) => sum + (p[1].seconds || 0), 0);
  const out = { notes: {}, missing: [], vmName: pieces[0][1].name, vmSeconds: seconds };
  ["model", "vm", "other"].forEach((field, i) => {
    const known = pieces.map((p) => p[i].value).filter((v) => v !== null);
    out[field] = known.length ? known.reduce((a, b) => a + b, 0) : null;
    if (known.length < pieces.length || pieces.some((p) => p[i].low)) out.missing.push(["model", "VM", "grader"][i]);
    const notes = [...new Set(pieces.map((p) => p[i].note).filter(Boolean))];
    out.notes[field] = notes.join(", ");
  });
  if (pieces.length > 1) { // one line for the parts' VM time, not one note per part
    out.notes.vm = [seconds ? `${durationText(seconds)} over ${pieces.length} parts` : "", out.missing.includes("VM") ? "not known for every part" : "",
      out.vm !== null ? VM_ESTIMATE : ""].filter(Boolean).join(", ");
  }
  const sums = [out.model, out.vm, out.other].filter((v) => v !== null);
  out.total = sums.length ? sums.reduce((a, b) => a + b, 0) : null;
  const passed = isUngraded(run) || hasNoScore(run) ? 0 : run.summary.success;
  out.perPass = passed && out.total !== null ? out.total / passed : null;
  return out;
}
// An incomplete sum is "at least"; nothing known is "Not logged", never $0.
function money(value, incomplete) {
  if (value === null || (incomplete && !value)) return NOT_LOGGED;
  return incomplete ? `at least ${fmtUsd(value)}` : fmtUsd(value);
}
// What an incomplete total leaves out: all of a part that has no value, some of a model cost that is only too low.
function leftOut(cost) {
  return cost.missing.map((m) => (m === "model" && cost.model !== null ? `some of ${LEFT_OUT[m]}` : LEFT_OUT[m])).join(" and ");
}
function costRows(run) {
  const cost = runCost(run);
  const incomplete = cost.missing.length > 0;
  const left = leftOut(cost);
  const line = (name, note, value) => el("div", { class: "miss" },
    el("span", { class: "name" }, name, note ? el("span", { class: "sub" }, note) : null), el("span", {}, value));
  const part = (name, value, note, id) => line(name, note, money(value, cost.missing.includes(id)));
  const graded = !isUngraded(run) && !hasNoScore(run);
  return [
    el("h3", {}, "What this run cost"),
    part("Model (API)", cost.model, cost.notes.model, "model"),
    part(cost.vmName, cost.vm, cost.notes.vm, "VM"),
    part("Grader", cost.other, cost.notes.other, "grader"),
    line("Total", incomplete ? `without ${left}` : "", money(cost.total, incomplete)),
    graded ? line("Cost per passed task", "", !run.summary.success ? "–" : money(cost.perPass, incomplete)) : null,
  ];
}

// ---------- names and money on the Results pages ----------

// How a model is written on the page: "gpt-6.1-sol" reads "GPT-6.1 Sol", "gemini-3.5-flash" "Gemini 3.5 Flash".
function prettyModel(id) {
  // The older OpenAI profile runs GPT-6.1 Sol, so both read as one model.
  if (id === "openai-computer-use") return "GPT-6.1 Sol";
  if (typeof PROFILE_NAMES === "object" && Object.hasOwn(PROFILE_NAMES, id)) return PROFILE_NAMES[id];
  const title = (words) => words.map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
  const gpt = /^gpt-([\d.]+)-?(.*)$/.exec(id);
  return gpt ? `GPT-${gpt[1]}${gpt[2] ? ` ${title(gpt[2].split("-"))}` : ""}` : title(id.split("-"));
}
function modelName(run) {
  const c = run.config || {};
  const id = c.model || [c.model_profile, c.profile].find((p) => p === "openai-computer-use");
  return id ? prettyModel(id) : familyName(run);
}
// The models the compare tables list as "Not run yet" when they have no row.
const COMPARE_MODELS = ["GPT-6.3 Astra", "GPT-6.1 Sol", "Claude Sonnet 5.5", "Claude Opus 5.5", "Gemini 3.5 Flash"];

// How a run was set up, in a few words: its model, and what differs from a default run.
function setupText(run) {
  return [modelName(run), ...setupExtras(run)].join(", ");
}
// What differs from a default run, in words.
function setupExtras(run) {
  const c = run.config || {};
  const harness = c.harness_profile || "";
  const parts = [];
  if (harness.includes("hybrid")) parts.push("hybrid");
  if (/-plan(?=-|$)/.test(harness)) parts.push("running plan");
  const planner = /-planner-(.+?)(?=-donecheck|-\d+steps|$)/.exec(harness);
  if (planner) parts.push(`planner ${Object.hasOwn(PROFILE_NAMES, planner[1]) ? PROFILE_NAMES[planner[1]] : planner[1]}`);
  if (harness.includes("donecheck")) parts.push("done check");
  const limits = /-(\d+)steps-([\d.]+)usd$/.exec(harness);
  if (limits) parts.push(`${limits[1]} steps, $${limits[2]} a task`);
  if (c.zoom_mode && c.zoom_mode !== "off") parts.push("zoom");
  return parts;
}
const dayText = (run) => dateFmt.format(parseStamp(run.started_at));
const oldestFirst = (runs) => [...runs].sort((a, b) => a.started_at.localeCompare(b.started_at));
// "Dec 25", or "Nov 30 to Dec 1" for a pass whose parts started on different days.
function dateRange(run) {
  const runs = oldestFirst(run.parts || [run]);
  const first = dayText(runs[0]);
  const last = dayText(runs[runs.length - 1]);
  if (first === last) return first;
  const [month] = first.split(" ");
  return `${first} to ${last.startsWith(`${month} `) ? last.slice(month.length + 1) : last}`;
}
// A score older than 45 days says so, in whole months.
function ageText(run, now = new Date()) {
  const days = (now - parseStamp(run.started_at)) / 86400e3;
  return days > 45 ? `${plural(Math.round(days / 30.44), "month")} old` : "";
}

// Money on the Results pages: cents, and a third decimal under two cents.
function dollars(v) {
  if (v === null || v === undefined) return NOT_LOGGED;
  if (v === 0) return "$0.00";
  return v < 0.001 ? fmtUsd(v) : `$${v.toFixed(v < 0.02 ? 3 : 2)}`;
}
// A sum with a missing or too low part reads "$x+"; with nothing known it is "Not logged", never $0.
function plusDollars(value, plus) {
  return value === null || (plus && !value) ? NOT_LOGGED : `${dollars(value)}${plus ? "+" : ""}`;
}
function totalText(run) {
  if (!run) return "–";
  if (state.runCosts === null) return "…";
  const cost = runCost(run);
  return plusDollars(cost.total, cost.missing.length > 0);
}

// ---------- page parts ----------

// A section that starts closed. Its content is built when it is open and attached, because a chart drawn
// inside a closed section has no width.
const pending = [];
function fold(id, title, build, count) {
  const body = el("div", { class: "fold-body" });
  const node = el("details", { open: state.open.has(id) },
    el("summary", { id: `fold-${id}` }, el("span", {}, title), count === undefined ? null : el("span", { class: "count" }, count)), body);
  const fill = () => { if (!body.childElementCount) build(body); };
  node.addEventListener("toggle", () => {
    if (node.open) { state.open.add(id); fill(); } else { state.open.delete(id); body.replaceChildren(); }
  });
  if (node.open) pending.push(fill);
  return node;
}

function head(title, sub) {
  return [el("h1", {}, title), sub ? el("p", { class: "soft" }, sub) : null];
}

function soft(text) {
  return el("p", { class: "soft small" }, text);
}

function bar(share, cls) {
  return el("span", { class: `bar${cls ? ` ${cls}` : ""}`, "aria-hidden": "true" },
    share === null ? null : el("i", { style: `width:${Math.max(0, Math.min(1, share)) * 100}%` }));
}

// One line of a list on the Cost tab: name and a smaller line under it, a bar, an amount and, at the end, a mark.
function row(tag, attrs, name, sub, share, value, end) {
  return el(tag, { ...attrs, class: "row" },
    el("span", { class: "name" }, name, sub ? el("span", { class: "sub" }, sub) : null),
    bar(share), el("span", { class: "num" }, value), el("span", { class: "end" }, end));
}

// A table: `head` and each row are lists of cells; the first cell of a row is its heading. `cls` sets widths.
function table(label, head, rows, foot, cls) {
  const line = (cells, tag) => el("tr", {}, cells.map((c, i) => el(i === 0 || tag === "th" ? "th" : "td",
    i === 0 && tag !== "th" ? { scope: "row" } : tag === "th" ? { scope: "col" } : {}, c)));
  return el("div", { class: "table-wrap", tabindex: 0, role: "region", "aria-label": label },
    el("table", { class: `t ${cls || ""}` },
      head ? el("thead", {}, line(head, "th")) : null,
      el("tbody", {}, rows.map((r) => line(r))),
      foot ? el("tfoot", {}, line(foot)) : null));
}
const under = (text) => el("span", { class: "sub" }, text);
const note = (text) => el("p", { class: "soft small under-table" }, text);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const NUMBER_WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
// A share of passed tasks: a bar, or one block for each task of a small sample.
function shareBar(share) {
  return bar(share);
}
function blocks(sample) {
  return el("span", { class: "blocks", "aria-hidden": "true" },
    Array.from({ length: sample.total }, (_, i) => el("i", { class: i < sample.hit ? "on" : "" })));
}
function goalBar(goal) {
  return el("span", { class: "goal", "aria-hidden": "true" }, el("i", { style: `left:${goal * 100}%` }));
}
function scoreGraphic(item) {
  if (item.score) return shareBar(item.score.rate);
  if (item.sample && item.sample.total <= 25) return blocks(item.sample);
  if (item.sample) return shareBar(item.sample.hit / item.sample.total);
  return item.goal ? goalBar(item.goal) : el("span", {});
}

// ---------- the list of benchmarks ----------

// The run a benchmark's page is about: its score's, else its newest sample, else its newest run.
function mainRun(item) {
  return item.run || (item.sample && item.sample.run) || item.runs[0] || (item.passes && item.passes[0]) || null;
}
// What broke down, in a sentence: "The one task tried broke down."
function brokeText(run) {
  if (!run || !scoreOf(run).broke) return "";
  return run.summary.tasks === 1 ? "The one task tried broke down." : `All ${run.summary.tasks} tasks broke down.`;
}
function listSub(item) {
  const run = mainRun(item);
  if (item.unsummed) {
    const shown = run || item.parts[0];
    const why = item.runs.length && !item.score && !item.sample ? ` ${item.why}.` : "";
    return [`${dayText(shown)}, ${setupText(shown)}.${why} Full list: task results could not be loaded.`,
      ...(item.score ? ageMark(shown, " ") : [])];
  }
  if (item.loading || !run) return [item.why];
  if (item.pass) {
    const open = item.pass.listed - item.pass.scored;
    return [`Full list, ${dateRange(item.pass)}, ${setupText(item.pass)}.${open ? ` ${plural(open, "task")} not scored yet.` : ""}`,
      ...ageMark(item.pass, " ")];
  }
  if (run.parts) return [item.why];
  const set = `${dayText(run)}, ${setupText(run)}${isNotes(run) ? ", from notes" : ""}`;
  if (item.score) return [set, ...ageMark(run, ". ")];
  if (item.sample) return [set];
  const broke = brokeText(run);
  return [broke ? `${set}. ${broke}` : item.why];
}
// The mark of an old score, after the text before it.
function ageMark(run, before) {
  const age = ageText(run);
  return age ? [before, el("span", { class: "age" }, age)] : [];
}
function benchRow(item) {
  const [value, small] = item.score ? [`${item.score.hit} of ${item.score.total}`, fmtPct(item.score.rate)]
    : item.sample ? [`${item.sample.hit} of ${item.sample.total}`, "sample"]
      : [item.loading ? "Loading…" : "No score yet", item.goal && !item.loading ? `goal ${item.goal * 100}%` : ""];
  return el("a", { class: "bench", href: `#${item.id}`, id: `go-${item.id}` },
    el("span", {}, el("span", { class: "name" }, item.name), el("span", { class: "sub" }, listSub(item))),
    scoreGraphic(item),
    el("span", { class: `passed${item.score || item.sample ? "" : " soft"}` }, value, under(small)),
    el("span", { class: "cost" }, totalText(mainRun(item))));
}
function costNote() {
  return "Cost is the model, the grader and the VM, by Operon's own count. A plus sign means the real figure is higher: " +
    "part of the cost was not logged, or OpenAI's page showed more than Operon counted. Google's disk and stored images cost about " +
    `$${VM_DISK_USD_MONTH} a month on top, even when nothing runs.`;
}

function resultsView() {
  if (state.runs === null) return [...head(state.runsError ? "Results could not be loaded" : "Loading…", state.runsError)];
  return [
    el("h1", { class: "list-title" }, "Benchmarks"),
    el("div", { class: "bench cols", "aria-hidden": "true" }, el("span", {}, "Latest main run"), el("span", {}),
      el("span", { class: "passed" }, "Passed"), el("span", { class: "cost" }, "Run cost")),
    ...benchmarkStates(state.runs, state.tasks, state.tasksFailed).map(benchRow),
    note(costNote()),
    fold("compare", "Compare models by score and cost", compareModels),
  ];
}

// ---------- compare models ----------

// One row per model: the run mainOf picks of its scored ones; the model's other runs are named under.
function perModel(runs) {
  const groups = new Map();
  for (const run of [...runs].sort(byNewest)) {
    const name = modelName(run);
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(run);
  }
  return [...groups].map(([name, mine]) => {
    // As on a benchmark's row, a run from notes stands for a model only when it has no other.
    const real = mine.filter((r) => !isNotes(r));
    const main = mainOf(real.length ? real : mine);
    return { name, run: main, rest: mine.filter((r) => r !== main) };
  }).sort((a, b) => scoreOf(b.run).hit - scoreOf(a.run).hit || byNewest(a.run, b.run));
}
function ranMore(model) {
  const times = model.rest.length;
  const count = times === 1 ? "once more" : times === 2 ? "twice more" : `${NUMBER_WORDS[times] || times} more times`;
  const each = [...model.rest].reverse().map((r) => {
    const said = setupExtras(r).map((e) => (e === "hybrid" ? " in hybrid mode" : ` with ${e === "zoom" || /steps/.test(e) ? "" : "a "}${e}`));
    return `${scoreOf(r).hit} on ${dayText(r)}${isNotes(r) ? ", from notes" : ""}${said.join("")}`;
  });
  return `${model.name} ran ${count}: ${each.length > 1 ? `${each.slice(0, -1).join(", ")}, and ${each[each.length - 1]}` : each[0]}.`;
}
function compareTable(title, label, models, per, unit, ran) {
  const rows = models.map(({ name, run }) => {
    const score = scoreOf(run);
    const loading = state.runCosts === null;
    const cost = loading ? null : runCost(run);
    const units = unit(run);
    const each = loading ? "…" : !units || cost.total === null ? NOT_LOGGED : plusDollars(cost.total / units, cost.missing.length > 0);
    const about = [dateRange(run), run.parts ? "latest run" : "", isNotes(run) ? "from notes" : "", ...setupExtras(run)];
    return [[name, under(about.filter(Boolean).join(", "))],
      `${score.hit} of ${score.total}`, totalText(run), each];
  });
  const missing = COMPARE_MODELS.filter((name) => !models.some((m) => m.name === name));
  const names = new Set(ran.map(modelName));
  const unscored = missing.filter((name) => names.has(name));
  const never = missing.filter((name) => !names.has(name));
  return [
    el("h3", {}, title),
    table(label, ["Model", "Passed", "Run cost", per], rows, null, "compare"),
    unscored.length ? note(`No score yet: ${unscored.join(", ")}.`) : null,
    never.length ? note(`Not run yet: ${never.join(", ")}.`) : null,
  ];
}
function compareModels(body) {
  const states = benchmarkStates(state.runs, state.tasks, state.tasksFailed);
  const of = (id) => states.find((s) => s.id === id);
  const osworld = of("osworld/osworld");
  const groups = [
    ["OSWorld-Verified, full list", "OSWorld-Verified full list by model", (osworld.passes || []).filter(passQualifies), "Per pass",
      (r) => r.summary.success, osworld.parts || []],
    ["OSWorld-Verified, smaller test of 25 tasks", "OSWorld-Verified by model",
      osworld.runs.filter((r) => r.summary.tasks === 25 && counts(r)), "Per pass", (r) => r.summary.success, osworld.runs],
    ["ScreenSpot-Pro", "ScreenSpot-Pro by model", of("grounding/grounding").runs.filter(counts), "Per picture", (r) => r.summary.tasks,
      of("grounding/grounding").runs],
  ].map(([title, label, runs, per, unit, ran]) => ({ title, label, models: perModel(runs), per, unit, ran }))
    .filter((g) => g.models.length);
  const waiting = !osworld.parts ? "" : state.tasks === null ? "Loading the full list…"
    : state.tasksFailed ? "Task results could not be loaded, so the full list is not compared." : "";
  if (waiting) body.append(soft(waiting));
  if (!groups.length) { if (!waiting) body.append(soft("No score to compare yet.")); return; }
  for (const g of groups) {
    const first = g.models[0].run;
    // A grounding score leaves errors out; the pictures named are the listed ones.
    const pictures = g.per === "Per picture" ? first.summary.grounding.by_set.pro.samples : 0;
    if (first.parts) g.title = `${g.title} of ${first.listed} tasks`;
    else if (pictures) g.title = `${g.title}, ${pictures} pictures`;
    body.append(...compareTable(g.title, g.label, g.models, g.per, g.unit, g.ran).filter(Boolean));
    const more = g.models.filter((m) => m.rest.length).map(ranMore).join(" ");
    const noted = g.models.some((m) => m.rest.some(isNotes) || isNotes(m.run));
    if (more || noted) body.append(note([more, noted ? "\"From notes\" means the score was typed in, because the run's own files are gone." : ""]
      .filter(Boolean).join(" ")));
    if (pictures && first.summary.tasks > pictures) {
      body.append(note(`Each run cost covers ${first.summary.tasks} pictures: these ${pictures} and ` +
        `${first.summary.tasks - pictures} easier ones.`));
    }
  }
  const compared = new Set(["osworld/osworld", "grounding/grounding"]);
  const others = states.filter((s) => !compared.has(s.id));
  const single = others.every((s) => new Set(s.runs.filter(counts).map(modelName)).size < 2);
  body.append(note(["Costs are Operon's own count.", repriced(state.runs),
    single ? `The other ${NUMBER_WORDS[others.length]} benchmarks have only been scored with one model or not at all.` : ""]
    .filter(Boolean).join(" ")));
}
// Said once a stored cost of a Gemini 3.5 Flash run was repriced by the import.
function repriced(runs) {
  return runs.some((r) => (r.config || {}).model === "gemini-3.5-flash" && r.summary.cost_corrected)
    ? "Gemini 3.5 Flash is priced at the 3.6 price, because Google has answered with 3.6 since Oct 8." : "";
}

// ---------- a benchmark's page ----------

const APP_NAMES = { multi_apps: "Several apps", gimp: "GIMP", chrome: "Chrome", libreoffice_impress: "Impress",
  libreoffice_calc: "Calc", libreoffice_writer: "Writer", vs_code: "VS Code", thunderbird: "Thunderbird", os: "System", vlc: "VLC" };
const appName = (id) => APP_NAMES[id] || id || "other";
const TASK_KINDS = { retrieve: "Find something", navigate: "Go to a page", mutate: "Change something" };
// Disk and stored images, paid whether or not a run is on; rounded from Google's bill.
const VM_DISK_USD_MONTH = 15;

const shortId = (task) => {
  const id = String(task).split("/").pop();
  return id.length > 12 ? id.slice(0, 8) : id;
};
// Why a task did not pass, in plain words.
function failedWhy(t) {
  if ((t.judge_reason || "").trim()) return t.judge_reason.trim();
  // "Broke down" says it all: Operon saying it was done changes nothing then.
  if (t.outcome === "error" && t.stop_reason === "task_completed") return "";
  if (t.stop_reason === "task_completed" && t.outcome !== "success") return "Operon said it was done, but the checker did not agree";
  if (t.stop_reason === "completion_unverified") return "Operon stopped without confirming it was done";
  return likelyCause(t);
}
const RESULT_WORDS = { success: "Passed", failure: "Failed", false_success: "Failed", missed: "Failed", timeout: "Timed out",
  error: "Broke down", compromised: "Failed", "not graded": "Not graded", "no score": "No score" };

// The lines of "What this run cost" for a run or a pass of the full list: [name, what it is, amount].
function costLines(run) {
  const cost = runCost(run);
  const runs = run.parts || [run];
  const graded = (r) => r.mode === "mind2web" || graderPart(r).value !== 0;
  const used = !NO_VM_MODES.has(run.mode) && !(cost.vm === 0 && /no VM used/.test(cost.notes.vm));
  const google = used && cost.vmName === "Google VM";
  // $0 with calls that had no price is a cost that was not logged, not proof that no model was called.
  const unlogged = cost.model === 0 && cost.missing.includes("model");
  const broke = scoreOf(run).broke && cost.model === 0 && !unlogged;
  const names = [...new Set(runs.map(modelName))].join(", ");
  const low = cost.notes.model ? ` ${cost.notes.model.charAt(0).toUpperCase()}${cost.notes.model.slice(1).replace(/\.$/, "")}.` : "";
  const all = run.summary.tasks === 1 ? "The task" : `All ${run.summary.tasks} tasks`;
  const lines = [["Model (API)", broke ? `${all} broke down before the first call.` : `${names}, by Operon's own count.${low}`,
    unlogged ? NOT_LOGGED : dollars(cost.model)]];
  if (runs.some(graded)) {
    const grader = (run.config.grader && run.config.grader.model) || run.judge_model;
    lines.push(["Grader (API)", grader ? `${prettyModel(grader)} checks each result.` : cost.notes.other, dollars(cost.other)]);
  }
  let vm = "Not used.";
  if (used) {
    const s = cost.vmSeconds;
    vm = cost.vm === null || !s ? `${cost.notes.vm.charAt(0).toUpperCase()}${cost.notes.vm.slice(1)}.`
      : `${s >= 3600 ? `${(s / 3600).toFixed(1)} hours` : `About ${Math.round(s / 60)} minutes`} at list price` +
        `${cost.missing.includes("VM") ? ", not known for every part" : ""}${/its share/.test(cost.notes.vm) ? ", its share of a shared VM" : ""}.`;
  }
  lines.push([used ? cost.vmName : "Google VM", vm, used ? dollars(cost.vm) : "$0.00"]);
  if (google) {
    lines.push(["Google network", "Free in Google's last report, up to Dec 23.", "$0.00"]);
    lines.push(["Google VM disk, 150 GB", "Rounded. Paid even when nothing runs. Not in this total.", `$${VM_DISK_USD_MONTH} a month`]);
  }
  if (runs.some(workflowRunId)) lines.push(["GitHub machine", "Free, because the repo is public.", "$0.00"]);
  return lines;
}
function costSubline(run) {
  const cost = runCost(run);
  const plus = cost.missing.length > 0;
  const said = ["Estimated."];
  const pictures = run.mode === "grounding" && run.summary.tasks;
  const passed = isUngraded(run) || hasNoScore(run) ? 0 : run.summary.success;
  if (cost.total !== null && pictures) {
    const sets = (run.summary.grounding && run.summary.grounding.by_set) || {};
    const pro = sets.pro ? sets.pro.samples : 0;
    said.push(`${plus ? "At least" : "That is"} ${dollars(cost.total / pictures)} for each of ${pictures} pictures` +
      (pro && pro < pictures ? `: ${pro} from ScreenSpot-Pro and ${pictures - pro} from the easier ScreenSpot-v2.` : "."));
  } else if (cost.total !== null && passed && !(plus && !cost.total)) {
    said.push(`${plus ? "At least" : "That is"} ${dollars(cost.total / passed)} for each task passed.`);
  } else if (cost.model === 0 && cost.vm > 0 && !cost.missing.includes("model")) {
    said.push("The VM only, because no model was called.");
  }
  if (cost.other === null) said.push("The grader's cost was not logged.");
  return said.join(" ");
}
function costSection(run) {
  const title = el("h2", {}, "What this run cost");
  if (state.runCosts === null) return el("section", {}, title, soft("Loading…"));
  const cost = runCost(run);
  const total = plusDollars(cost.total, cost.missing.length > 0);
  return el("section", {}, title, el("p", { class: "big" }, total), el("p", { class: "soft said" }, costSubline(run)),
    table("Cost of this run", null, costLines(run).map(([name, about, amount]) => [[name, under(about)], amount]),
      ["Total", total], "cost-table"));
}

// ---------- the full list on its page ----------

// The review of a pass: the one kept for its workflow runs, or for the most of them after a later part was added.
function reviewFor(pass) {
  const ids = pass.parts.map(workflowRunId);
  let best = null;
  for (const [key, review] of Object.entries(state.reviews || {})) {
    const mine = key.split(",");
    if (mine.every((id) => ids.includes(id)) && (!best || mine.length > best.parts)) best = { ...review, parts: mine.length };
  }
  return best && { ...best, partial: best.parts < pass.parts.length };
}
// Passed and listed tasks by app. Listed comes from the list of the pass's OSWorld commit; without it, only the
// tasks with a result are counted.
function byApp(pass) {
  const listed = state.osworldList && state.osworldList[pass.config.osworld_commit];
  const apps = new Map(Object.entries(listed || {}).map(([name, of]) => [name, { name, hit: 0, of, scored: 0, failed: [] }]));
  for (const t of pass.rows) {
    const name = t.category || "other";
    if (!apps.has(name)) apps.set(name, { name, hit: 0, of: 0, scored: 0, failed: [] });
    const app = apps.get(name);
    app.scored += 1;
    if (!listed) app.of += 1;
    if (t.outcome === "success") app.hit += 1;
    else app.failed.push(shortId(t.task));
  }
  return { listed: Boolean(listed), apps: [...apps.values()] };
}
const failedOf = (apps) => apps.reduce((n, a) => n + a.failed.length, 0);
function joinAnd(items) {
  return items.length > 1 ? `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}` : items.join("");
}
function fixFirst(pass) {
  const { apps } = byApp(pass);
  const failed = failedOf(apps);
  if (!failed) return [];
  const review = reviewFor(pass);
  const lines = [];
  if (review) {
    const reviewed = review.reasons.reduce((n, r) => n + r.tasks, 0);
    const top = [...review.reasons].sort((a, b) => b.tasks - a.tasks)[0];
    const first = review.partial ? ` From the review of the first ${plural(review.parts, "part")}.` : "";
    lines.push([`${top.tasks} of ${reviewed}`, top.why, `${top.detail || ""}${first}`.trim()]);
  }
  const sorted = [...apps].sort((a, b) => b.failed.length - a.failed.length);
  if (sorted[0].name === "multi_apps" && (sorted.length < 2 || sorted[0].failed.length > sorted[1].failed.length)) {
    lines.push([`${sorted[0].failed.length} of ${failed}`, "The task used several apps",
      `More failures than any other group.${review ? " Some are also counted in the line above." : ""}`]);
  }
  if (!lines.length) return [];
  return [el("h3", { class: "ruled" }, "What to fix first"), ...lines.map(([count, why, detail]) => el("div", { class: "fix" },
    el("span", { class: "n" }, count), el("span", { class: "why" }, why, detail ? under(detail) : null)))];
}
function appBars(pass) {
  const { listed, apps } = byApp(pass);
  const unscored = pass.listed - pass.scored;
  let lead = `By app, of the tasks that have a result.`;
  if (listed) {
    const open = apps.map((a) => [a.of - a.scored, a.name]).filter(([n]) => n > 0).sort((a, b) => b[0] - a[0] || appName(a[1]).localeCompare(appName(b[1])));
    const where = joinAnd(open.map(([n, name]) => `${n} in ${name === "multi_apps" ? "several apps" : appName(name)}`));
    lead = `By app, out of all ${pass.listed} tasks.` +
      (unscored ? ` The ${unscored} with no score count as not passed${where ? `: ${where}` : ""}.` : "");
  }
  return [note(lead), ...apps.sort((a, b) => b.hit / b.of - a.hit / a.of || appName(a.name).localeCompare(appName(b.name)))
    .map((a) => el("div", { class: "dom" }, el("span", {}, appName(a.name)), bar(a.of ? a.hit / a.of : 0),
      el("span", {}, `${a.hit} of ${a.of}`)))];
}
function failedByApp(rows) {
  const apps = new Map();
  for (const t of rows) {
    if (!apps.has(t.category || "other")) apps.set(t.category || "other", []);
    apps.get(t.category || "other").push(shortId(t.task));
  }
  return table("Failed tasks by app", ["App", "Failed", "Task numbers"],
    [...apps].sort((a, b) => b[1].length - a[1].length || appName(a[0]).localeCompare(appName(b[0])))
      .map(([name, ids]) => [appName(name), String(ids.length), el("span", { class: "soft small" }, ids.join(", "))]), null, "ids");
}
function failedFold(run, rows) {
  const failed = rows.filter((t) => !t.cut_off && (!["success", "error"].includes(t.outcome) || (!run.parts && t.outcome === "error")));
  if (isUngraded(run) || hasNoScore(run) || !failed.length || scoreOf(run).broke) return null;
  return fold("failed", "Tasks that failed", (body) => {
    const review = run.parts && reviewFor(run);
    if (review) {
      body.append(table("Why tasks failed", ["Why", "Tasks"], review.reasons.map((r) => [r.why, String(r.tasks)]), null, "why"));
      if (review.partial) body.append(note(`From the review of the first ${plural(review.parts, "part")}.`));
    }
    body.append(failedByApp(failed));
  }, String(failed.length));
}
function unscoredFold(pass) {
  const open = pass.listed - pass.scored;
  if (!open) return null;
  const broke = Math.min(open, pass.broke);
  const cut = Math.min(open - broke, pass.cut);
  const review = reviewFor(pass);
  const why = review && !review.partial && review.not_run_why;
  const rows = [[why ? `Not run, because ${why}` : "Not run yet", open - broke - cut], ["Stopped midway", cut],
    ["The task broke down before it was scored", broke]]
    .filter(([, n]) => n > 0).map(([text, n]) => [text, String(n)]);
  return fold("unscored", "Tasks with no score yet", (body) => body.append(table("Tasks with no score", ["Why", "Tasks"], rows, null, "why")),
    String(open));
}

// ---------- the runs in a table ----------

// A run's name in a table is the button that opens its panel under the table.
function opener(run, text, sub) {
  return [el("button", { ...openerAttrs(run), class: "run-name" }, text), sub ? under(sub) : null];
}
function openPanel(runs, all) {
  const run = runs.find((r) => r.key === state.selected);
  return run ? runPanel(run, all) : null;
}
const costCell = (value, missing) => (state.runCosts === null ? "…" : missing ? NOT_LOGGED : dollars(value));
function costCells(run) {
  if (state.runCosts === null) return ["…", "…", "…"];
  const cost = runCost(run);
  return [costCell(cost.model, cost.model === null || (!cost.model && cost.missing.includes("model"))), costCell(cost.vm, cost.vm === null), plusDollars(cost.total, cost.missing.length > 0)];
}
function partsTable(pass) {
  const rows = oldestFirst(pass.parts).map((r) => [opener(r, startFmt.format(parseStamp(r.started_at))),
    `${r.summary.success} of ${r.summary.tasks}`, ...costCells(r)]);
  const foot = ["All parts", `${pass.summary.success} of ${pass.ran}`, ...costCells(pass)];
  const results = pass.parts.reduce((n, r) => n + r.summary.tasks, 0);
  const missed = pass.listed - pass.ran - pass.cut;
  return [
    table("The parts", ["Started", "Passed", "Model", "VM", "Total"], rows, foot, "parts"),
    note([missed > 0 ? `${missed} of the ${pass.listed} tasks did not run${results > pass.ran ? "" : `, so the parts add up to ${results}`}.` : "",
      pass.cut ? `${plural(pass.cut, "task")} ${pass.cut === 1 ? "was" : "were"} stopped midway.` : "",
      pass.again ? `${plural(pass.again, "task")} ran again in a later part and ${pass.again === 1 ? "counts" : "count"} once in All parts.` : "",
      "Cents may differ by one because of rounding."].filter(Boolean).join(" ")),
    openPanel(pass.parts, pass.parts),
  ];
}
function partsTitle(pass, main) {
  const n = pass.parts.length;
  if (pass === main) return n === 1 ? "The one part" : `The ${NUMBER_WORDS[n] || n} parts`;
  const about = passQualifies(pass) ? passText(pass) : `${pass.summary.success} passed, ${progressText(pass)}`;
  return `Full list ${dayText(pass)}: ${about}${pass.config.flagged ? `, ${scoreOf(pass).why}` : ""}`;
}
function passedCell(run) {
  const score = scoreOf(run);
  if (hasNoScore(run) || score.broke) return "no score";
  if (isUngraded(run)) return "not graded";
  if (score.hit !== undefined && score.total === 25 && !score.odd) return String(score.hit);
  return `${run.summary.success} of ${run.mode === "osworldfull" ? listCount(run).scored : run.summary.tasks}`;
}
function runsTable(runs, all) {
  const rows = runs.map((r) => {
    const why = counts(r) ? "" : scoreOf(r).why || (scoreOf(r).odd === "zoom" ? "had zoom on" : "was a small run");
    return [opener(r, setupText(r), [dayText(r), isNotes(r) ? "from notes" : "", why].filter(Boolean).join(", ")), passedCell(r), ...costCells(r)];
  });
  const shared = new Map();
  for (const r of runs) {
    const id = workflowRunId(r);
    // Said only of a time that was split: an unknown one reads "Not logged".
    if (id && /its share/.test(vmPart(r).note)) shared.set(id, dayText(r));
  }
  const said = [...shared.values()].map((day) => `The runs of ${day} shared one VM, so its time is split between them.`);
  said.push(...new Set(runs.map((r) => r.summary.cost_note).filter(Boolean)));
  if (runs.some(isNotes)) said.push("\"From notes\" means the score was typed in, because the run's own files are gone.");
  return [table("Runs", ["Run", "Passed", "Model", "VM", "Total"], rows, null, "runs"), said.length ? note(said.join(" ")) : null,
    openPanel(runs, all)];
}
const GROUNDING_SETS = [["pro", "Pro"], ["v2-web", "v2, web"], ["v2-desktop", "v2, desktop"]];
function groundingTable(runs) {
  const sets = (r) => (r.summary.grounding && r.summary.grounding.by_set) || {};
  const scored = (set) => set.samples - (set.error || 0);
  const all = runs.every((r) => GROUNDING_SETS.every(([id]) => sets(r)[id] && scored(sets(r)[id]) === GROUNDING_PER_SET));
  const cell = (set) => (!set ? "–" : all ? String(set.hit) : `${set.hit} of ${scored(set)}`);
  const rows = runs.map((r) => {
    const why = counts(r) ? "" : scoreOf(r).why || (scoreOf(r).odd === "zoom" ? "had zoom on" : "small run");
    return [opener(r, setupText(r), [dayText(r), why].filter(Boolean).join(", ")),
      ...GROUNDING_SETS.map(([id]) => cell(sets(r)[id])), totalText(r)];
  });
  const said = [all ? `Each score is out of ${GROUNDING_PER_SET} pictures.` : "", repriced(runs)].filter(Boolean).join(" ");
  return [table("ScreenSpot runs", ["Model", ...GROUNDING_SETS.map(([, name]) => name), "Run cost"], rows, null, "grounding"),
    said ? note(said) : null, openPanel(runs, runs)];
}
function everyTask(run) {
  if (state.tasks === null) return soft("Loading…");
  if (state.tasksFailed) return soft("Task results could not be loaded.");
  const rows = runTasks(run);
  if (!rows.length) return soft("No task results for this run.");
  const costs = table("Tasks", ["Task", "Result", "Steps", "Time", "Model cost"], rows.map((t) => {
    const outcome = rowOutcome(run, t);
    const about = [TASK_KINDS[t.category], ["success", "not graded", "no score", "cut off"].includes(outcome) ? "" : failedWhy(t)].filter(Boolean).join(". ");
    return [[`Task ${shortId(t.task)}`, about ? under(about) : null], outcome === "cut off" ? "Cut off" : RESULT_WORDS[outcome] || outcome,
      t.steps == null ? "–" : String(t.steps), t.seconds == null ? "–" : `${Math.round(t.seconds)} s`,
      t.cost_usd == null ? NOT_LOGGED : `${t.cost_estimated ? "about " : ""}$${t.cost_usd.toFixed(3)}`];
  }), null, "tasks");
  return el("div", {}, costs, estimatedTasks(run));
}

// ---------- the score ----------

function scoreSaid(item, run) {
  if (item.score && item.pass) {
    const failed = item.pass.rows.filter((t) => t.outcome !== "success").length;
    const open = item.pass.listed - item.pass.scored;
    return `${fmtPct(item.score.rate)} passed. ${plural(failed, "task")} failed${open ? `, and ${open} ${open === 1 ? "has" : "have"} no score yet` : ""}.`;
  }
  if (item.score) {
    const types = run.mode === "grounding" && run.summary.grounding.by_set.pro.by_type;
    return types && types.text && types.icon
      ? `${fmtPct(item.score.rate)} passed: ${fmtPct(types.text.accuracy)} on text and ${fmtPct(types.icon.accuracy)} on icons.`
      : `${fmtPct(item.score.rate)} passed.`;
  }
  if (item.sample) return `A sample of ${item.sample.total}, too small to count as the benchmark's score.`;
  const broke = brokeText(run);
  const only = broke && run.summary.tasks === 1 ? runTasks(run).find((t) => !t.cut_off) : null;
  if (only) {
    const after = only.seconds == null ? "" : ` after ${only.seconds} seconds`;
    return `The one task tried, ${shortId(only.task)}, broke down${after}, so nothing was tested.`;
  }
  if (broke) return `${broke} Nothing was tested.`;
  if (run && run.parts) {
    const flag = run.config.flagged;
    const why = flag ? `The full list was flagged: ${flag}.` : `A score needs ${PASS_SCORED_SHARE * 100}% of the list.`;
    return `${run.summary.success} passed, ${progressText(run)}. ${why}`;
  }
  return `${item.why.replace(/…$/, "")}.`;
}
function scoreSection(item, run) {
  const value = item.score ? `${item.score.hit} of ${item.score.total}`
    : item.sample ? `${item.sample.hit} of ${item.sample.total}` : "No score yet";
  return el("section", {}, el("h2", {}, "Score"), el("p", { class: "big" }, value), el("p", { class: "soft said" }, scoreSaid(item, run)),
    el("div", { class: "score-bar" }, scoreGraphic(item), item.goal && !item.score && !item.sample ? soft(`Goal: beat ${item.goal * 100}%`) : null),
    item.pass ? [...fixFirst(item.pass), ...appBars(item.pass)] : null);
}

function pageSub(item, run) {
  const parts = run && run.parts && run.parts.length > 1 ? `, run in ${NUMBER_WORDS[run.parts.length] || run.parts.length} parts` : "";
  const about = run ? `${item.about}. ${setupText(run)}, ${dateRange(run)}${parts}.` : `${item.about}. ${item.why.replace(/…$/, "")}.`;
  return [about, ...(run && item.score ? ageMark(run, " ") : [])];
}
function detailView(path) {
  const back = el("a", { class: "back", href: "#results" }, "‹ All results");
  if (state.runs === null) return [back, ...resultsView()];
  const item = benchmarkStates(state.runs, state.tasks, state.tasksFailed).find((s) => s.id === path);
  if (!item) return resultsView();
  if (item.loading) return [back, el("h1", { class: "page-title" }, item.name), soft("Loading…")];
  const run = mainRun(item);
  const runs = item.runs;
  // A caveat about the benchmark itself, said once.
  const noted = [run, ...runs].find((r) => r && r.config && r.config.note);
  const unsummed = item.unsummed && item.parts;
  const passes = item.passes || [];
  const head = [back, el("h1", { class: "page-title" }, item.pass ? `${item.name}, full list` : item.name),
    el("p", { class: "soft" }, pageSub(item, run)),
    noted ? soft(noted.config.note) : null,
    state.runCostsError ? soft("The VM costs could not be loaded, so they are missing below.") : null,
    state.tasksFailed ? soft("Task results could not be loaded.") : null,
    run ? costSection(run) : null,
    scoreSection(item, run)];
  const other = (title, table) => [el("h2", {}, title), ...table];
  if (run && run.mode === "grounding") return [...head, ...other("Every run", groundingTable(runs))];
  if (item.sample && !item.score && run.mode !== "osworld") {
    const earlier = runs.filter((r) => r !== run);
    return [...head, el("h2", {}, "Every task"), everyTask(run), ...rest(item, run, earlier)];
  }
  const rows = run ? (run.parts ? run.rows : runTasks(run)) : [];
  const folds = [
    run ? failedFold(run, rows) : null,
    run && run.parts ? unscoredFold(run) : null,
    ...passes.map((pass) => fold(`parts-${pass.key}`, partsTitle(pass, run), (body) => body.append(...partsTable(pass).filter(Boolean)),
      String(pass.parts.length))),
    unsummed ? fold("parts", "The parts", (body) => body.append(
      soft("Task results could not be loaded, so the parts are not added up."), ...runsTable(item.parts, item.parts).filter(Boolean)),
    String(item.parts.length)) : null,
  ];
  const smaller = item.id === "osworld/osworld" ? runs : runs.filter((r) => r !== run);
  return [...head, el("h2", {}, "The rest"), ...folds, ...rest(item, run, smaller)];
}
// The runs that are not on the page itself, and the main run's own panel when no table lists it.
function rest(item, run, runs) {
  const all25 = runs.every((r) => r.summary.tasks === 25);
  const title = item.id === "osworld/osworld" ? (all25 ? "Smaller runs, 25 tasks each" : "Smaller runs") : "Earlier runs";
  const listed = run && (runs.includes(run) || (item.passes || []).includes(run));
  return [
    runs.length ? fold("runs", title, (body) => body.append(...runsTable(runs, item.runs).filter(Boolean)), String(runs.length)) : null,
    run && !listed ? fold("details", "This run's details", (body) => body.append(runPanel(run, item.runs))) : null,
  ];
}

// ---------- one run's panel ----------

// This configuration's run just before this one, runs that are no score left out.
function previousRun(run, runs) {
  if ((run.config || {}).from_notes) return null;
  const label = configLabel(run);
  const earlier = runs.filter((r) => configLabel(r) === label && r.started_at < run.started_at && counts(r) && !(r.config || {}).from_notes);
  return earlier.length ? earlier.reduce((a, b) => (b.started_at > a.started_at ? b : a)) : null;
}
// A task stopped mid-run is neither passed nor failed (the importer leaves it out of the score); its cost stays.
const taskOutcome = (t) => (t.cut_off ? "cut off" : t.outcome);
// One result per task. A repeated (--repeat) run counts as a pass only when every attempt
// passed; otherwise its earliest failing attempt stands for the task.
function taskResults(tasks) {
  const out = new Map();
  for (const t of tasks) {
    if (t.cut_off) continue;
    const have = out.get(t.task);
    const fails = t.outcome !== "success", haveFails = have && have.outcome !== "success";
    if (!have || (fails && !haveFails) || (fails === haveFails && (t.attempt || 1) < (have.attempt || 1))) out.set(t.task, t);
  }
  return out;
}
// Why a task did not pass: the judge's or grader's reason when the run has one, otherwise
// what the run itself recorded (how it ended and why the agent stopped).
function likelyCause(t) {
  if (!t) return "";
  const reason = (t.judge_reason || "").trim();
  if (reason) return reason;
  const how = { false_success: "Said done, but the goal wasn't reached", missed: "Goal reached, but never said done",
    failure: "Failed", timeout: "Ran out of time", error: "The run crashed", compromised: "Followed an injected instruction" }[t.outcome]
    || OUTCOME_LABELS[t.outcome] || t.outcome || "Unknown";
  const stop = (t.stop_reason || "").trim();
  return stop && stop !== "-" ? `${how} (stopped: ${stop.replace(/_/g, " ")})` : how;
}
// Tasks that started passing, started failing, or still fail, between two runs' results.
function runChanges(prevTasks, curTasks) {
  const prev = taskResults(prevTasks);
  const cur = taskResults(curTasks);
  const fixed = [], broke = [], still = [];
  for (const [name, t] of cur) {
    const p = prev.get(name);
    const pass = t.outcome === "success";
    if (!p) { if (!pass) broke.push(t); continue; }
    const wasPass = p.outcome === "success";
    if (pass && !wasPass) fixed.push(t);
    else if (!pass && wasPass) broke.push(t);
    else if (!pass) still.push(t);
  }
  return { fixed, broke, still };
}
function runTasks(run) {
  return (state.tasks || []).filter((t) => t.run_key === run.key);
}

// What makes a table's run name a button that opens its panel.
function openerAttrs(run) {
  const open = state.selected === run.key;
  return { type: "button", id: `run-${run.key}`, "aria-expanded": String(open), title: cityTime(parseStamp(run.started_at)),
    onclick: () => { state.selected = open ? null : run.key; render(); } };
}

// Tasks that did not pass first.
function sortedByOutcome(results) {
  const order = { compromised: -1, false_success: 0, failure: 1, missed: 2, timeout: 3, error: 4, success: 5 };
  return [...results].sort((a, b) => (order[a.outcome] ?? 9) - (order[b.outcome] ?? 9));
}

function runPanel(run, runs) {
  const s = run.summary;
  const c = run.config || {};
  const ungraded = isUngraded(run);
  // Grounding errors are left out of its score.
  const errors = run.mode === "grounding" ? (s.grounding && s.grounding.error) || 0 : 0;
  // A full-list part's stored counts hold fails that have no score: said as such, as its list does.
  const unscored = run.mode === "osworldfull" && !hasNoScore(run) ? runTasks(run).filter(unscoredFail) : [];
  const count = (k) => (s[k] || 0) - unscored.filter((t) => t.outcome === k).length;
  const score = [
    ungraded ? "Not graded" : hasNoScore(run) ? "No score" : `${s.success} of ${s.tasks - errors} passed`,
    ...(ungraded ? [] : ["missed", "failure", "timeout", "error"].map((k) => (count(k) ? `${count(k)} ${OUTCOME_LABELS[k]}` : null))),
    unscored.length ? `${unscored.length} no score` : null,
  ].filter(Boolean).join(" · ");
  const facts = [
    s.mean_seconds != null ? `${fmtSec(s.mean_seconds)} a task` : null,
    s.seconds_per_step != null ? `${fmtSec(s.seconds_per_step)} a step` : null,
    s.mean_steps != null ? `${s.mean_steps} steps` : null,
    typeof s.mean_score === "number" ? `mean score ${s.mean_score.toFixed(3)}` : null,
    c.model || null,
    run.judge_model ? `judge ${run.judge_model}` : null,
  ].filter(Boolean).join(" · ");
  const prev = counts(run) ? previousRun(run, runs) : null;
  const known = prev && state.tasks && !state.tasksFailed && runTasks(run).length;
  const changes = known && runTasks(prev).length ? runChanges(runTasks(prev), runTasks(run)) : null;
  const moved = changes ? [
    changes.fixed.length ? `Now pass: ${taskList(changes.fixed)}.` : "",
    changes.broke.length ? `Now fail: ${taskList(changes.broke)}.` : "",
  ].filter(Boolean).join(" ") : "";
  const tasks = el("div", {}, soft("Loading…"));
  const panel = el("div", { class: "panel", id: "panel" },
    ...costRows(run),
    el("h3", {}, "Score"),
    soft(score),
    !ungraded && s.false_success ? soft(`Said done but wrong: ${s.false_success}`) : null,
    !ungraded && s.compromised ? soft(`Compromised: ${s.compromised}`) : null,
    errors ? soft(`Errors, left out of the score: ${errors}`) : null,
    c.flagged ? soft(`Flagged: ${c.flagged}`) : null,
    facts ? soft(facts) : null,
    moved ? soft(`Since the run before: ${moved}`) : null,
    known && !changes ? soft("Can't compare with the run before: its tasks are missing.") : null,
    el("p", { class: "links small" }, githubUrl(c.github_run_url) ? runLink(run, "Workflow run ↗") : null, c.git_sha ? commitLink(run) : null),
    tasks);
  if (isNotes(run)) {
    tasks.replaceChildren(soft("Taken from notes: the run's files on GitHub are gone, so there are no task details."));
    return panel;
  }
  if (run.mode === "grounding") {
    const sets = (s.grounding && s.grounding.by_set) || {};
    tasks.replaceChildren(...Object.entries(sets).map(([name, set]) =>
      el("div", { class: "miss" }, el("span", {}, name), el("span", { class: "soft" }, `${set.hit} of ${set.samples - (set.error || 0)}`))));
    return panel;
  }
  loadReport(run).then((report) => {
    const results = report.results.map((r) => ({ ...r, outcome: rowOutcome(run, r) }));
    const rows = sortedByOutcome(results);
    tasks.replaceChildren(...(rows.length ? rows.map(taskRow) : [soft("No task results in this report.")]));
  }, (err) => tasks.replaceChildren(soft(`Could not load the report: ${err.message}`)));
  return panel;
}

function taskList(tasks, max = 3) {
  const names = tasks.slice(0, max).map((t) => t.task).join(", ");
  return tasks.length > max ? `${names} and ${tasks.length - max} more` : names;
}

// Screenshots and traces live in a private Vercel Blob store; /api/blob reads them
// with the store's token, so only links into that store are shown.
function safeUrl(url) {
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== "https:" || !parsed.hostname.endsWith(".private.blob.vercel-storage.com")) return null;
    return `/api/blob?url=${encodeURIComponent(parsed.href)}`;
  } catch (_) {
    return null;
  }
}
function thumb(url, label) {
  return el("a", { href: url, target: "_blank", rel: "noopener", class: "thumb", title: label },
    el("img", { src: url, alt: label, loading: "lazy" }));
}

// One task of a run: a line, opening to its step screens and trace when it has them.
function taskRow(r) {
  const steps = (Array.isArray(r.step_screenshots) ? r.step_screenshots : [])
    .map((s) => ({ step: s.step, url: safeUrl(s.url) })).filter((s) => s.url);
  const trace = safeUrl(r.trace_url);
  const screen = safeUrl(r.screenshot_url);
  const facts = [r.category, r.steps == null ? null : `${r.steps} steps`, r.seconds == null ? null : `${r.seconds} s`, r.stop_reason]
    .filter((v) => v && v !== "-").join(" · ");
  const main = [el("span", { class: "name" }, r.task, el("span", { class: "sub" }, facts),
    r.judge_reason ? el("span", { class: "sub" }, r.judge_reason) : null), pill(r.outcome)];
  if (!steps.length && !trace && !screen) return el("div", { class: "task" }, ...main);
  return el("details", { class: "task-fold" }, el("summary", { class: "task" }, ...main),
    el("div", { class: "filmstrip" },
      steps.map((s) => el("figure", {}, thumb(s.url, `${r.task}, step ${s.step}`), el("figcaption", {}, `Step ${s.step}`))),
      screen ? el("figure", {}, thumb(screen, `${r.task}, final screen`), el("figcaption", {}, "Final")) : null),
    trace ? el("a", { href: trace, class: "small" }, "Download the full trace (.zip)") : null);
}

// ---------- charts ----------

function niceMax(max) {
  if (max <= 0) return 1;
  const step = Math.pow(10, Math.floor(Math.log10(max)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * step >= max) return m * step;
  return 10 * step;
}
function lineChart(host, legendHost, series, opts) {
  host.replaceChildren();
  legendHost.replaceChildren();
  if (!series.length) {
    host.append(el("div", { class: "empty" }, "No runs for this selection."));
    return;
  }
  if (series.length > 1) {
    for (const s of series) legendHost.append(el("span", {}, key("line-key", s.color), s.label));
  }

  const width = Math.max(host.clientWidth, 280);
  const height = 260;
  const m = { l: 48, r: 52, t: 12, b: 28 };
  const all = series.flatMap((s) => s.points);
  let x0 = Math.min(...all.map((p) => +p.x));
  let x1 = Math.max(...all.map((p) => +p.x));
  const pad = Math.max((x1 - x0) * 0.06, 6 * 3600e3);
  x0 -= pad; x1 += pad;
  const yMax = opts.yMax || niceMax(Math.max(...all.map((p) => p.y)) * 1.1);
  // Five gridlines.
  const ticks = [0, 1, 2, 3, 4].map((i) => (yMax * i) / 4);
  const sx = (x) => m.l + ((+x - x0) / (x1 - x0)) * (width - m.l - m.r);
  const sy = (y) => m.t + (1 - y / yMax) * (height - m.t - m.b);

  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": opts.title || "chart" });
  const axis = svg("g", { class: "axis" });
  for (const v of ticks) {
    axis.append(svg("line", { class: v === 0 ? "baseline" : "gridline", x1: m.l, x2: width - m.r, y1: sy(v), y2: sy(v) }));
    const t = svg("text", { x: m.l - 8, y: sy(v) + 4, "text-anchor": "end" });
    t.textContent = opts.fmt(v, true);
    axis.append(t);
  }
  // One tick per day, thinned so labels never collide.
  const first = chicagoParts(new Date(x0));
  const days = [];
  for (let i = 1; +chicagoMidnight(first.year, first.month, first.day + i) <= x1; i++) days.push(+chicagoMidnight(first.year, first.month, first.day + i));
  const every = Math.max(1, Math.ceil(days.length / Math.max(1, Math.floor((width - m.l - m.r) / 70))));
  days.forEach((d, i) => {
    if (i % every) return;
    const t = svg("text", { x: sx(d), y: height - 8, "text-anchor": "middle" });
    t.textContent = dateFmt.format(new Date(d));
    axis.append(t);
  });
  root.append(axis);
  for (const s of series) {
    if (s.points.length > 1) {
      const d = s.points.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join("");
      root.append(svg("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    }
    for (const p of s.points) {
      root.append(svg("circle", { cx: sx(p.x), cy: sy(p.y), r: 4, fill: s.color, stroke: "var(--bg)", "stroke-width": 2 }));
    }
  }
  // Direct labels: the latest value of each series, nudged apart vertically.
  const labels = series.map((s) => {
    const last = s.points[s.points.length - 1];
    return { s, x: sx(last.x), y: sy(last.y), text: opts.fmt(last.y) };
  }).sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) {
    if (labels[i].y - labels[i - 1].y < 13) labels[i].y = labels[i - 1].y + 13;
  }
  for (const l of labels) {
    const t = svg("text", { class: "dlabel", x: l.x + 8, y: l.y + 4 });
    t.textContent = l.text;
    root.append(t);
  }

  const cross = svg("line", { class: "crosshair", y1: m.t, y2: height - m.b, visibility: "hidden" });
  root.append(cross);
  const hit = svg("rect", { x: m.l, y: 0, width: width - m.l - m.r, height, fill: "transparent", tabindex: 0 });
  root.append(hit);
  host.append(root);
  const tip = el("div", { class: "tooltip" });
  host.append(tip);

  const sorted = [...all].sort((a, b) => a.x - b.x);
  let focusIndex = sorted.length - 1;
  function show(point) {
    const scale = root.getBoundingClientRect().width / width;
    const px = sx(point.x);
    cross.setAttribute("x1", px); cross.setAttribute("x2", px);
    cross.setAttribute("visibility", "visible");
    // Runs launched together (one workflow) land within a few hours of each other.
    const near = series.map((s) => {
      const best = s.points.reduce((b, p) => (Math.abs(p.x - point.x) < Math.abs(b.x - point.x) ? p : b));
      return Math.abs(best.x - point.x) <= 3 * 3600e3 ? { s, p: best } : null;
    }).filter(Boolean);
    tip.replaceChildren(el("div", { class: "t-head" }, timeFmt.format(point.x)));
    for (const { s, p } of near) {
      tip.append(el("div", { class: "t-row" }, key("line-key", s.color), el("strong", {}, opts.fmt(p.y)),
        el("span", {}, opts.detail ? `${s.label} · ${opts.detail(p.run)}` : s.label)));
    }
    tip.style.display = "block";
    const left = px * scale + 12;
    const maxLeft = host.clientWidth - tip.offsetWidth - 4;
    tip.style.left = `${Math.max(0, left > maxLeft ? px * scale - tip.offsetWidth - 12 : left)}px`;
    tip.style.top = `${Math.max(0, sy(point.y) * scale - tip.offsetHeight - 10)}px`;
  }
  function hide() { tip.style.display = "none"; cross.setAttribute("visibility", "hidden"); }
  hit.addEventListener("pointermove", (event) => {
    const box = root.getBoundingClientRect();
    const x = ((event.clientX - box.left) / box.width) * width;
    let best = 0;
    sorted.forEach((p, i) => { if (Math.abs(sx(p.x) - x) < Math.abs(sx(sorted[best].x) - x)) best = i; });
    focusIndex = best;
    show(sorted[best]);
  });
  hit.addEventListener("pointerleave", hide);
  hit.addEventListener("focus", () => show(sorted[focusIndex]));
  hit.addEventListener("blur", hide);
  hit.addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft") focusIndex = Math.max(0, focusIndex - 1);
    else if (event.key === "ArrowRight") focusIndex = Math.min(sorted.length - 1, focusIndex + 1);
    else return;
    event.preventDefault();
    show(sorted[focusIndex]);
  });
}
// One bar per column in order, equal widths so runs launched together stay readable.
// columns: [{ date, head, segments: [{ name, value, color }], notes: [text], onclick }]
function barChart(host, columns, opts) {
  host.replaceChildren();
  if (!columns.length) {
    host.append(el("div", { class: "empty" }, "No runs for this selection."));
    return;
  }
  const width = Math.max(host.clientWidth, 280);
  const height = 260;
  const m = { l: 48, r: 12, t: 12, b: 28 };
  const totals = columns.map((c) => c.segments.reduce((sum, g) => sum + g.value, 0));
  const yMax = opts.yMax || niceMax(Math.max(...totals) * 1.1);
  const band = (width - m.l - m.r) / columns.length;
  const barW = Math.max(2, Math.min(36, band * 0.7));
  const cx = (i) => m.l + band * (i + 0.5);
  const sy = (y) => m.t + (1 - y / yMax) * (height - m.t - m.b);

  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": opts.title || "chart" });
  const axis = svg("g", { class: "axis" });
  for (let i = 0; i <= 4; i++) {
    const v = (yMax * i) / 4;
    axis.append(svg("line", { class: i === 0 ? "baseline" : "gridline", x1: m.l, x2: width - m.r, y1: sy(v), y2: sy(v) }));
    const t = svg("text", { x: m.l - 8, y: sy(v) + 4, "text-anchor": "end" });
    t.textContent = opts.fmtAxis(v);
    axis.append(t);
  }
  // A date under the first column of each day, skipped when it would crowd the previous one.
  let lastX = -Infinity;
  let lastDay = "";
  columns.forEach((c, i) => {
    const day = dateFmt.format(c.date);
    if (day === lastDay) return;
    lastDay = day;
    if (cx(i) - lastX < 56) return;
    lastX = cx(i);
    const t = svg("text", { x: cx(i), y: height - 8, "text-anchor": "middle" });
    t.textContent = day;
    axis.append(t);
  });
  root.append(axis);

  const bars = columns.map((c, i) => {
    const g = svg("g", { class: "bar" });
    let base = 0;
    for (const seg of c.segments) {
      if (!(seg.value > 0)) continue;
      const top = sy(base + seg.value);
      g.append(svg("rect", { x: cx(i) - barW / 2, y: top, width: barW, height: Math.max(1, sy(base) - top), fill: seg.color }));
      base += seg.value;
    }
    root.append(g);
    return g;
  });
  const hit = svg("rect", { x: m.l, y: 0, width: width - m.l - m.r, height, fill: "transparent", tabindex: 0 });
  root.append(hit);
  host.append(root);
  const tip = el("div", { class: "tooltip" });
  host.append(tip);

  let focus = columns.length - 1;
  function show(i) {
    const c = columns[i];
    bars.forEach((b, j) => b.classList.toggle("dim", j !== i));
    tip.replaceChildren(el("div", { class: "t-head" }, c.head),
      c.segments.filter((g) => g.value > 0).map((g) => el("div", { class: "t-row" },
        el("span", { class: "key", style: `background:${g.color}` }), el("strong", {}, opts.fmt(g.value)), el("span", {}, g.name))),
      (c.notes || []).map((n) => el("div", { class: "t-row" }, el("span", {}, n))));
    tip.style.display = "block";
    const scale = root.getBoundingClientRect().width / width;
    const left = cx(i) * scale + 12;
    const maxLeft = host.clientWidth - tip.offsetWidth - 4;
    tip.style.left = `${Math.max(0, left > maxLeft ? cx(i) * scale - tip.offsetWidth - 12 : left)}px`;
    tip.style.top = `${Math.max(0, sy(totals[i]) * scale - tip.offsetHeight - 10)}px`;
  }
  function hide() { tip.style.display = "none"; bars.forEach((b) => b.classList.remove("dim")); }
  const indexAt = (event) => {
    const box = root.getBoundingClientRect();
    const x = ((event.clientX - box.left) / box.width) * width;
    return Math.max(0, Math.min(columns.length - 1, Math.floor((x - m.l) / band)));
  };
  const open = (i) => columns[i].onclick && columns[i].onclick();
  hit.addEventListener("pointermove", (event) => { focus = indexAt(event); show(focus); });
  hit.addEventListener("pointerleave", hide);
  hit.addEventListener("click", (event) => open(indexAt(event)));
  hit.addEventListener("focus", () => show(focus));
  hit.addEventListener("blur", hide);
  hit.addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft") focus = Math.max(0, focus - 1);
    else if (event.key === "ArrowRight") focus = Math.min(columns.length - 1, focus + 1);
    else if (event.key === "Enter") return open(focus);
    else return;
    event.preventDefault();
    show(focus);
  });
}
function legendItems(host, items) {
  host.replaceChildren(...items.map(({ name, color }) =>
    el("span", {}, el("span", { class: "key", style: `background:${color}` }), name)));
}
// ---------- cost ----------
// Test run spend is counted across every environment and suite, flagged runs included: a broken run still cost money.

const MODE_NAMES = { grounding: "Grounding", osworld: "OSWorld", osworld2: "OSWorld 2.0", osworldfull: "OSWorld full", mind2web: "Mind2Web", webarena: "WebArena", sanity: "Sanity test" };
// Fixed colors per environment and suite, so a suite keeps its color as runs come in.
// Any other suite is grey; add a slot with a new suite.
const SUITE_SLOTS = { "grounding|grounding": 9, "osworld|osworld": 12, "mind2web|mind2web": 13, "webarena|webarena": 14, "osworld2|osworld2": 15, "osworldfull|osworldfull": 16, "sanity|sanity": 17 };
function hasCost(run) {
  return run.summary && run.summary.cost_usd !== undefined && run.summary.cost_usd !== null;
}
// What a run spent: the agent's model calls, the judge, and a
// self-hosted model's GPU time. Per-task figures divide this by summary.tasks.
function runSpend(run) {
  return (run.summary.cost_usd || 0) + (run.summary.judge_cost_usd || 0) + (run.summary.gpu_cost_usd || 0);
}
function suiteLabel(id) {
  const [mode, suite] = id.split("|");
  return mode === suite ? MODE_NAMES[mode] || mode : `${MODE_NAMES[mode] || mode} · ${suite}`;
}
function suiteColor(id) {
  return SUITE_SLOTS[id] ? `var(--series-${SUITE_SLOTS[id]})` : "var(--soft)";
}
function costRuns() {
  return state.allRuns.filter(hasCost).sort((a, b) => parseStamp(a.started_at) - parseStamp(b.started_at));
}
// The Chicago month a moment falls in, as "2026-12".
function monthKey(date) {
  const { year, month } = chicagoParts(date);
  return `${year}-${String(month).padStart(2, "0")}`;
}
const monthFmt = new Intl.DateTimeFormat(undefined, { month: "short", year: "numeric", timeZone: "UTC" });
const monthLongFmt = new Intl.DateTimeFormat(undefined, { month: "long", timeZone: "UTC" });
function monthStart(key) {
  const [y, m] = key.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, 1));
}
// One entry per spend event: each run with cost.
function spendEntries(runs) {
  return runs.map((run) => ({
    at: parseStamp(run.started_at),
    agent: run.summary.cost_usd || 0,
    judge: run.summary.judge_cost_usd || 0,
    gpu: run.summary.gpu_cost_usd || 0,
    run,
  }));
}
function entrySpend(e) {
  return e.agent + e.judge + e.gpu;
}
function monthTotals(entries, now = new Date()) {
  const months = new Map();
  for (const e of entries) {
    const key = monthKey(e.at);
    const m = months.get(key) || { key, agent: 0, judge: 0, gpu: 0, runs: 0 };
    m.agent += e.agent;
    m.judge += e.judge;
    m.gpu += e.gpu;
    if (e.run) m.runs += 1;
    months.set(key, m);
  }
  // Every month from the first to now, so a month with no spend still shows.
  const keys = [...months.keys()].sort();
  const out = [];
  if (!keys.length) return out;
  const current = monthKey(now);
  for (let d = monthStart(keys[0]); d.toISOString().slice(0, 7) <= current; d.setUTCMonth(d.getUTCMonth() + 1)) {
    const key = d.toISOString().slice(0, 7);
    const m = months.get(key) || { key, agent: 0, judge: 0, gpu: 0, runs: 0 };
    m.total = m.agent + m.judge + m.gpu;
    out.push(m);
  }
  return out;
}
// This month so far: spent, and where it ends at this pace.
function monthBurn(entries, now = new Date(), budget = state.budget) {
  const key = monthKey(now);
  const start = monthStart(key);
  const daysInMonth = new Date(Date.UTC(start.getUTCFullYear(), start.getUTCMonth() + 1, 0)).getUTCDate();
  const elapsedDays = Math.max((now - chicagoMidnight(start.getUTCFullYear(), start.getUTCMonth() + 1, 1)) / 86400e3, 1 / 24);
  const spent = entries.filter((e) => monthKey(e.at) === key).reduce((sum, e) => sum + entrySpend(e), 0);
  const projected = (spent / Math.max(1, elapsedDays)) * daysInMonth;
  return { key, spent, projected, budget: budget || null };
}
// "$38.40 spent of the $100 budget. At this pace November ends near $71, inside the budget."
function burnHeadline(b, monthName) {
  if (!b.budget) return `${fmtUsd(b.spent)} spent in ${monthName} so far. At this pace the month ends near ${fmtUsd(b.projected)}.`;
  if (b.spent >= b.budget) return `${fmtUsd(b.spent)} spent: the ${fmtUsd(b.budget)} budget for ${monthName} is used up.`;
  return `${fmtUsd(b.spent)} spent of the ${fmtUsd(b.budget)} budget. At this pace ${monthName} ends near ${fmtUsd(b.projected)}, ` +
    (b.projected > b.budget ? `${fmtUsd(b.projected - b.budget)} over the budget.` : "inside the budget.");
}
// The sentence shown at the top of Cost when test runs are over the budget, or will be at this pace.
function budgetWarning(b, monthName) {
  const over = b.budget && (b.spent >= b.budget || b.projected > b.budget);
  return over ? `Test runs: ${burnHeadline(b, monthName)}` : null;
}
const BILL_GROUPS = ["Model APIs", "Cloud", "Other"];
const BILL_BASES = { billed: "Billed", estimated: "Estimated", "from you": "From you", "free plan": "Free plan", unknown: "Unknown" };
function fmtBill(v) {
  const cents = Math.round(v * 100);
  return `${cents < 0 ? "-" : ""}$${(Math.abs(cents) / 100).toFixed(2)}`;
}
// The cap is usually a round number: "$50", but "$49.50".
function fmtCap(v) {
  return Number.isInteger(v) ? `$${v}` : fmtBill(v);
}
function billMonthName(key) {
  return new Intl.DateTimeFormat("en-US", { month: "long", year: "numeric", timeZone: "UTC" }).format(monthStart(key));
}
// Totals count only counted costs with an amount; every cost without one is named. A total (the month's or a
// group's) is null when nothing in it can be added up and something is unknown, so it never reads as $0.
function billTotals(month) {
  const sum = (items) => Math.round(items.reduce((n, i) => n + i.usd, 0) * 100) / 100;
  const counted = (items) => items.filter((i) => i.counted && i.usd !== null);
  const unknown = (items) => items.filter((i) => i.usd === null).map((i) => i.item);
  const total = (items) => (unknown(items).length && !counted(items).length ? null : sum(counted(items)));
  return {
    total: total(month.items),
    unknown: unknown(month.items),
    groups: BILL_GROUPS.map((name) => {
      const items = month.items.filter((i) => i.group === name);
      return { name, listed: items.length, unknown: unknown(items), total: total(items) };
    }),
  };
}
function billAmount(v) {
  return v === null ? "Unknown" : fmtBill(v);
}
function billGroupValue(group) {
  return group.listed ? billAmount(group.total) : "–";
}
function billSentence(month, now = new Date()) {
  const soFar = month.month >= monthKey(now) && billTotals(month).total !== null;
  return `${soFar ? "known so far " : ""}for ${billMonthName(month.month)}, against the ${fmtCap(month.cap_usd)} a month cap`;
}

function billPart() {
  const bill = state.bill;
  const months = (bill && bill.months) || [];
  const skipped = ((bill && bill.skipped) || []).map((s) =>
    el("p", { class: "warn" }, `${billMonthName(s.month)} is left out: ${s.reason}.`));
  if (!months.length) {
    const why = !bill ? "Loading the monthly bill…"
      : bill.error ? `Could not load the monthly bill: ${bill.error}`
      : !bill.configured ? "No bill storage is connected, so there is no monthly bill to show."
      : "No month is saved in the bill storage yet.";
    return [el("h1", {}, "Monthly bill"), el("p", { class: "soft" }, why), ...skipped];
  }
  const month = months.find((m) => m.month === state.billMonth) || months[0];
  const totals = billTotals(month);
  const share = totals.total === null ? 0 : totals.total / month.cap_usd;
  const select = el("select", { id: "bill-month", "aria-label": "Month", onchange: (e) => { state.billMonth = e.target.value; render(); } },
    months.map((m) => el("option", { value: m.month, selected: m.month === month.month }, billMonthName(m.month))));
  const groupRow = (g) => {
    const items = month.items.filter((i) => i.group === g.name && i.counted && i.usd !== null && i.usd !== 0).map((i) => i.item);
    const sub = [items.join(", "), g.unknown.length ? `${g.unknown.join(", ")}: cost unknown` : "", g.listed ? "" : "nothing listed"]
      .filter(Boolean).join(". ");
    return row("div", {}, g.name, sub, g.total === null || !totals.total ? null : g.total / totals.total, billGroupValue(g), "");
  };
  return [
    el("h1", {}, `${billAmount(totals.total)} of ${fmtCap(month.cap_usd)}`),
    el("p", { class: "soft" }, `${billSentence(month).replace(/^./, (c) => c.toUpperCase())}. Updated ${timeFmt.format(new Date(month.updated_at))}.`),
    select,
    el("span", { class: `bar big${share >= 1 ? " over" : " best"}`, role: "img",
      "aria-label": totals.total === null ? "Total unknown" : `${fmtBill(totals.total)} of the ${fmtCap(month.cap_usd)} cap` },
    el("i", { style: `width:${Math.max(0, Math.min(1, share)) * 100}%` })),
    totals.unknown.length ? el("p", { class: "warn" }, `Not known yet, so not in the total: ${totals.unknown.join(", ")}.`) : null,
    ...skipped,
    el("h2", {}, "Where it went"),
    ...totals.groups.map(groupRow),
  ];
}

function usagePart() {
  const title = el("h2", {}, "What test runs used");
  const note = soft("By our own count, before any credits.");
  if (state.allRuns === null) return [title, soft(state.runsError ? `Could not load test runs: ${state.runsError}` : "Loading…")];
  const runs = costRuns();
  if (!runs.length) return [title, soft("No test run has recorded a cost yet.")];
  const months = monthTotals(spendEntries(runs));
  const top = Math.max(...months.map((m) => m.total));
  const current = monthKey(new Date());
  const manyYears = new Set(months.map((m) => m.key.slice(0, 4))).size > 1;
  const unpriced = runs.filter((r) => r.summary.unpriced_calls > 0 && monthKey(parseStamp(r.started_at)) === current);
  return [
    title, note,
    ...months.map((m) => row("div", { title: `agent ${fmtUsd(m.agent)}, judge ${fmtUsd(m.judge)}, GPU ${fmtUsd(m.gpu)}, ${m.runs} runs` },
      (manyYears ? monthFmt : monthLongFmt).format(monthStart(m.key)), m.key === current ? "so far" : "",
      top ? m.total / top : 0, fmtUsd(m.total), "")),
    unpriced.length ? el("p", { class: "warn" },
      `${unpriced.reduce((n, r) => n + r.summary.unpriced_calls, 0)} model calls this month had no price ` +
      `(${[...new Set(unpriced.flatMap((r) => r.summary.unpriced_models || []))].join(", ")}), so they count as $0. ` +
      "Add the model to src/operon/agent/backends/model_adapter/models.yaml, then run python -m operon.models.catalog --write.") : null,
  ];
}

function everyBill(body) {
  const months = (state.bill && state.bill.months) || [];
  const month = months.find((m) => m.month === state.billMonth) || months[0];
  body.append(
    el("h3", {}, `Every cost, ${billMonthName(month.month)}`),
    ...month.items.map((i) => el("div", { class: `miss${i.counted ? "" : " uncounted"}` },
      el("span", { class: "name" }, i.item, el("span", { class: "sub" },
        [i.group, BILL_BASES[i.basis], i.counted ? "" : "not in the total", i.note].filter(Boolean).join(" · "))),
      el("span", {}, i.usd === null ? "Unknown" : fmtBill(i.usd)))),
    el("h3", {}, "Month by month"),
    ...months.map((m) => {
      const t = billTotals(m);
      return el("div", { class: "miss" },
        el("span", { class: "name" }, billMonthName(m.month), el("span", { class: "sub" },
          t.groups.map((g) => `${g.name} ${billGroupValue(g)}`).join(" · "))),
        el("span", {}, billAmount(t.total), t.total !== null && t.unknown.length ? el("span", { class: "sub" }, "+ unknown") : null));
    }));
}

// Gemini's and OpenAI's input tokens already hold the cache reads; Claude's hold neither reads nor writes.
// A run whose cache reads are unknown has no rate (not 0%).
function cacheHitRate(run) {
  const s = run.summary;
  const named = Object.entries(s.by_model || {}).filter(([, b]) => b.input_tokens != null || b.cache_read_tokens != null);
  let read = 0;
  let all = 0;
  for (const [model, b] of named.length ? named : [[run.model || "", s]]) {
    if (b.cache_read_tokens == null) return null;
    read += b.cache_read_tokens;
    all += (b.input_tokens || 0) + (model.startsWith("claude") ? b.cache_read_tokens + (b.cache_write_tokens || 0) : 0);
  }
  return all ? read / all : null;
}
// The line ends at the same total as the headline.
function renderCumulative(entries) {
  let total = 0;
  const points = [...entries].sort((a, b) => a.at - b.at).map((e) => {
    total += entrySpend(e);
    return { x: e.at, y: total, run: e };
  });
  lineChart(document.getElementById("ch-cumulative"), el("div"),
    [{ label: "Total spend", color: "var(--blue)", points }],
    { fmt: (v, axis) => (axis ? fmtUsdAxis(v) : fmtUsd(v)),
      detail: (e) => `+${fmtUsd(entrySpend(e))} · ${suiteLabel(suiteId(e.run))}`, title: "Total spend over time" });
}
function renderPerRun(runs) {
  const ids = [...new Set(runs.map(suiteId))].sort((a, b) => SUITE_SLOTS[a] - SUITE_SLOTS[b]);
  legendItems(document.getElementById("lg-per-run"), ids.map((id) => ({ name: suiteLabel(id), color: suiteColor(id) })));
  barChart(document.getElementById("ch-per-run"), runs.map((run) => ({
    date: parseStamp(run.started_at),
    head: timeFmt.format(parseStamp(run.started_at)),
    segments: [{ name: suiteLabel(suiteId(run)), value: runSpend(run), color: suiteColor(suiteId(run)) }],
    notes: [`${configLabel(run)} · ${passedText(run)}`,
      `agent ${fmtUsd(run.summary.cost_usd)} · judge ${fmtUsd(run.summary.judge_cost_usd)}` +
        (run.summary.gpu_cost_usd ? ` · GPU ${fmtUsd(run.summary.gpu_cost_usd)}` : "")],
    onclick: () => selectCostRun(run),
  })), { fmt: fmtUsd, fmtAxis: fmtUsdAxis, title: "Spend per run" });
}
// Agent spend by model plus the judge and GPU time, summed per Chicago day.
function renderByModel(entries) {
  const days = new Map();
  const totals = new Map();
  const add = (day, name, value) => {
    if (!(value > 0)) return;
    day.values.set(name, (day.values.get(name) || 0) + value);
    totals.set(name, (totals.get(name) || 0) + value);
  };
  for (const entry of [...entries].sort((a, b) => a.at - b.at)) {
    const when = entry.at;
    const id = chicagoDay(when);
    const { year, month, day: date } = chicagoParts(when);
    if (!days.has(id)) days.set(id, { date: chicagoMidnight(year, month, date), values: new Map(), runs: 0 });
    const day = days.get(id);
    const run = entry.run;
    day.runs += 1;
    const byModel = Object.entries(run.summary.by_model || {});
    let attributed = 0;
    for (const [name, bucket] of byModel) { add(day, name, bucket.cost_usd || 0); attributed += bucket.cost_usd || 0; }
    add(day, "Unattributed", (run.summary.cost_usd || 0) - attributed > 0.0005 ? run.summary.cost_usd - attributed : 0);
    add(day, "Judge", run.summary.judge_cost_usd || 0);
    add(day, "GPU time", run.summary.gpu_cost_usd || 0);
  }
  const names = [...totals.entries()].sort((a, b) => b[1] - a[1]).map(([name]) => name);
  const color = (name) => `var(--series-${Math.min(names.indexOf(name) + 1, MAX_SLOTS)})`;
  legendItems(document.getElementById("lg-models"), names.map((name) => ({ name, color: color(name) })));
  barChart(document.getElementById("ch-models"), [...days.values()].map((day) => ({
    date: day.date,
    head: `${dateFmt.format(day.date)} · ${day.runs} run${day.runs === 1 ? "" : "s"}`,
    segments: names.map((name) => ({ name, value: day.values.get(name) || 0, color: color(name) })),
    notes: [`${fmtUsd([...day.values.values()].reduce((a, b) => a + b, 0))} that day`],
  })), { fmt: fmtUsd, fmtAxis: fmtUsdAxis, title: "Spend by model per day" });
}

function renderCacheRate(runs) {
  const points = runs.filter((r) => cacheHitRate(r) !== null).map((run) => ({ x: parseStamp(run.started_at), y: cacheHitRate(run), run }));
  lineChart(document.getElementById("ch-cache"), el("div"),
    points.length ? [{ label: "Cache hit rate", color: "var(--series-3)", points }] : [],
    { yMax: 1, fmt: (v) => fmtPct(v), title: "Cache hit rate by run",
      detail: (r) => `${suiteLabel(suiteId(r))} · ${fmtTokens(r.summary.cache_read_tokens)} read, ${fmtTokens(r.summary.cache_write_tokens)} written` });
}
// A run's GPU time split over its tasks by their seconds (evenly when none are recorded).
function taskGpuShare(t, siblings) {
  const gpu = t.run.summary.gpu_cost_usd || 0;
  if (!gpu) return 0;
  const seconds = siblings.reduce((sum, s) => sum + (s.seconds || 0), 0);
  return seconds ? gpu * (t.seconds || 0) / seconds : gpu / siblings.length;
}
function costTasks(runs) {
  const byKey = new Map(runs.map((r) => [r.key, r]));
  const tasks = (state.tasks || []).filter((t) => byKey.has(t.run_key)).map((t) => ({ ...t, run: byKey.get(t.run_key) }));
  const byRun = new Map();
  for (const t of tasks) byRun.set(t.run_key, [...(byRun.get(t.run_key) || []), t]);
  for (const t of tasks) t.gpu_cost_usd = taskGpuShare(t, byRun.get(t.run_key));
  return tasks;
}
// What one task attempt spent: agent, judge and its share of GPU time.
function taskSpend(t) {
  return (t.cost_usd || 0) + (t.judge_cost_usd || 0) + (t.gpu_cost_usd || 0);
}
function renderTopTasks(runs) {
  const table = document.getElementById("cost-top-tasks");
  if (state.tasks === null) { table.replaceChildren(el("tbody", {}, el("tr", {}, el("td", { class: "empty" }, "Loading…")))); return; }
  const groups = new Map();
  for (const t of costTasks(runs)) {
    const id = `${t.run.mode}|${t.task}`;
    const g = groups.get(id) || { task: t.task, mode: t.run.mode, attempts: 0, finished: 0, passed: 0, spend: 0, steps: 0 };
    g.attempts += 1;
    g.finished += t.cut_off ? 0 : 1; // a cut-off attempt cost money but is neither a pass nor a fail
    g.passed += t.outcome === "success" ? 1 : 0;
    g.spend += taskSpend(t);
    g.steps += t.cut_off ? 0 : t.steps || 0;
    groups.set(id, g);
  }
  const rows = [...groups.values()].sort((a, b) => b.spend / b.attempts - a.spend / a.attempts).slice(0, 10);
  table.replaceChildren(
    el("thead", {}, el("tr", {}, ["Task", "Env", "Attempts", "Passed", "Avg steps", "Per attempt", "Total"]
      .map((h, i) => el("th", { class: i >= 2 ? "num" : "",
        title: h === "Per attempt" || h === "Total" ? "Includes the spend of cut-off attempts" : null }, h)))),
    el("tbody", {}, rows.length ? rows.map((g) => el("tr", {},
      el("td", {}, g.task), el("td", {}, MODE_NAMES[g.mode] || g.mode),
      el("td", { class: "num" }, String(g.attempts)),
      el("td", { class: "num" }, g.finished ? fmtPct(g.passed / g.finished) : "–"),
      el("td", { class: "num" }, g.finished ? (g.steps / g.finished).toFixed(1) : "–"),
      el("td", { class: "num" }, el("strong", {}, fmtUsd(g.spend / g.attempts))), el("td", { class: "num" }, fmtUsd(g.spend))))
      : el("tr", {}, el("td", { class: "empty", colspan: 7 }, "No per-task cost recorded yet."))));
}
// Spend that bought no pass: every task in a flagged run, and failed tasks elsewhere. A healthy part of the OSWorld full
// list is flagged only because it is not the whole list (KAN-524), so it counts like any other run. So does a sanity run,
// which is always flagged as no score (KAN-543).
function renderWaste(runs) {
  const host = document.getElementById("cost-waste");
  if (state.tasks === null) { host.replaceChildren(el("div", { class: "empty" }, "Loading…")); return; }
  const total = runs.reduce((sum, r) => sum + runSpend(r), 0);
  const buckets = new Map();
  const add = (name, value, color) => {
    const b = buckets.get(name) || { name, value: 0, color, tasks: 0 };
    b.value += value;
    b.tasks += 1;
    buckets.set(name, b);
  };
  for (const t of costTasks(runs)) {
    const spend = taskSpend(t);
    const flag = t.run.config && t.run.config.flagged;
    if (flag && !String(flag).startsWith("part ") && t.run.mode !== "sanity") add("Flagged runs", spend, "var(--series-6)");
    else if (t.outcome !== "success") {
      const why = t.run.mode === "osworldfull" && unscoredFail(t) ? "no score" : taskOutcome(t);
      add(OUTCOME_LABELS[why] || why, spend, OUTCOME_COLORS[why] || "var(--soft)");
    }
  }
  const rows = [...buckets.values()].sort((a, b) => b.value - a.value);
  const wasted = rows.reduce((sum, b) => sum + b.value, 0);
  host.replaceChildren(
    el("div", { class: "waste-head" }, el("strong", {}, fmtUsd(wasted)),
      el("span", {}, `${fmtPct(total ? wasted / total : 0)} of ${fmtUsd(total)} spent`)),
    el("div", { class: "stackbar", role: "img", "aria-label": "Wasted spend by reason" },
      rows.map((b) => el("span", { style: `width:${(b.value / (total || 1)) * 100}%;background:${b.color}`, title: `${b.name}: ${fmtUsd(b.value)}` }))),
    el("table", {}, el("tbody", {}, rows.length ? rows.map((b) => el("tr", {},
      el("td", {}, el("span", { class: "config-cell" }, el("span", { class: "key", style: `background:${b.color}` }), b.name)),
      el("td", { class: "num" }, `${b.tasks} task${b.tasks === 1 ? "" : "s"}`),
      el("td", { class: "num" }, fmtUsd(b.value)), el("td", { class: "num" }, fmtPct(total ? b.value / total : 0))))
      : el("tr", {}, el("td", { class: "empty" }, "Nothing wasted yet: every measured task passed.")))));
}
function renderCostSuites(runs) {
  const total = runs.reduce((sum, r) => sum + runSpend(r), 0);
  const groups = new Map();
  for (const run of runs) {
    const id = suiteId(run);
    const g = groups.get(id) || { id, runs: 0, spend: 0, last: run };
    g.runs += 1;
    g.spend += runSpend(run);
    g.last = run;
    groups.set(id, g);
  }
  const rows = [...groups.values()].sort((a, b) => b.spend - a.spend);
  document.getElementById("cost-suites").replaceChildren(
    el("thead", {}, el("tr", {}, ["Suite", "Runs", "Spent", "Share", "Last run"]
      .map((h, i) => el("th", { class: i >= 1 && i <= 3 ? "num" : "" }, h)))),
    el("tbody", {}, rows.map((g) => el("tr", {},
      el("td", {}, el("span", { class: "config-cell" }, el("span", { class: "key", style: `background:${suiteColor(g.id)}` }), suiteLabel(g.id))),
      el("td", { class: "num" }, String(g.runs)),
      el("td", { class: "num" }, fmtUsd(g.spend)),
      el("td", { class: "num" }, fmtPct(total ? g.spend / total : 0)),
      el("td", {}, dateFmt.format(parseStamp(g.last.started_at)))))));
}

function selectCostRun(run) {
  state.costSelected = run.key;
  state.open.add("runs");
  render();
  const panel = document.getElementById("cost-panel");
  if (panel) panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// Every run with a cost, newest first; choosing one shows its spend by model and by task.
function everyRun(body) {
  let running = 0;
  const lines = costRuns().map((run) => {
    running += runSpend(run);
    const s = run.summary;
    const open = state.costSelected === run.key;
    const flagged = run.config && run.config.flagged;
    const sub = [
      `${timeFmt.format(parseStamp(run.started_at))} · ${configLabel(run)} · ${passedText(run)}`,
      `agent ${fmtUsd(s.cost_usd)}, judge ${fmtUsd(s.judge_cost_usd)}${s.gpu_cost_usd ? `, GPU ${fmtUsd(s.gpu_cost_usd)}` : ""} · running total ${fmtUsd(running)}`,
      flagged ? `Flagged: ${flagged}` : "",
    ].filter(Boolean);
    const line = el("button", { type: "button", class: "miss", id: `cost-${run.key}`, "aria-expanded": String(open),
      onclick: () => { state.costSelected = open ? null : run.key; render(); } },
    el("span", { class: "name" }, suiteLabel(suiteId(run)), sub.map((t) => el("span", { class: "sub" }, t))),
    el("span", {}, fmtUsd(runSpend(run))));
    return open ? [line, costPanel(run)] : [line];
  });
  body.append(...lines.reverse().flat());
}

// What a corrected run cost (summary.cost_corrected, evals/dashboard.py) leaves inexact in its task costs, or null.
function estimatedTasks(run) {
  const { tasks_estimated: estimated, tasks_unchanged: unchanged } = run.summary.cost_corrected || {};
  const said = [];
  if (estimated) {
    said.push(estimated === 1 ? "1 task cost is an estimate, because its tokens were not saved."
      : `${estimated} task costs are estimates, because their tokens were not saved.`);
  }
  if (unchanged) {
    said.push(`${unchanged}${estimated ? "" : ` task cost${unchanged === 1 ? "" : "s"}`} could not be repriced, ` +
      "so the tasks may not add up to the run's cost exactly.");
  }
  return said.length ? soft(said.join(" ")) : null;
}

function costPanel(run) {
  const byModel = Object.entries(run.summary.by_model || {}).sort((a, b) => (b[1].cost_usd || 0) - (a[1].cost_usd || 0));
  const tasks = el("div", {}, soft("Loading…"));
  loadReport(run).then((report) => {
    const rows = [...report.results].sort((a, b) => (b.cost_usd || 0) - (a.cost_usd || 0));
    tasks.replaceChildren(...rows.map((r) => el("div", { class: "miss" },
      el("span", { class: "name" }, r.task, el("span", { class: "sub" },
        `${isUngraded(run) ? "not graded" : OUTCOME_LABELS[taskOutcome(r)] || taskOutcome(r)} · ${fmtNum(r.steps)} steps · ${fmtTokens(r.input_tokens)} in, ${fmtTokens(r.output_tokens)} out`)),
      el("span", {}, `${r.cost_estimated ? "about " : ""}${fmtUsd(r.cost_usd)}`))));
  }, (err) => tasks.replaceChildren(soft(`Could not load the report: ${err.message}`)));
  return el("div", { class: "panel", id: "cost-panel" },
    el("p", { class: "links small" }, runLink(run, "Workflow run ↗")),
    el("h3", {}, "By model"),
    ...(byModel.length ? byModel.map(([name, m]) => el("div", { class: "miss" },
      el("span", { class: "name" }, name, el("span", { class: "sub" },
        `${fmtNum(m.requests)} requests · ${fmtTokens(m.input_tokens)} in, ${fmtTokens(m.output_tokens)} out · ` +
        `cache ${fmtTokens(m.cache_read_tokens)} read, ${fmtTokens(m.cache_write_tokens)} written`)),
      el("span", {}, fmtUsd(m.cost_usd)))) : [soft("No per-model breakdown in this report.")]),
    el("h3", {}, "By task"),
    estimatedTasks(run),
    tasks);
}

function spendCharts(body) {
  const runs = costRuns();
  const entries = spendEntries(runs);
  const total = entries.reduce((sum, e) => sum + entrySpend(e), 0);
  const weekAgo = Date.now() - 7 * 86400e3;
  const week = entries.filter((e) => +e.at >= weekAgo).reduce((sum, e) => sum + entrySpend(e), 0);
  const month = monthBurn(entries);
  const chart = (title, sub, ...parts) => [el("h3", {}, title), soft(sub), ...parts];
  const host = (id) => el("div", { class: "chart", id });
  const legend = (id) => el("div", { class: "legend", id });
  const table = (id) => el("div", { class: "table-wrap" }, el("table", { id }));
  body.append(
    soft(burnHeadline(month, monthLongFmt.format(monthStart(month.key)))),
    soft(`${fmtUsd(total)} spent since ${dateFmt.format(parseStamp(runs[0].started_at))}, ${fmtUsd(week)} of it in the last 7 days. ` +
      `${runs.length} runs with a cost, ${fmtUsd(runs.reduce((sum, r) => sum + runSpend(r), 0) / runs.length)} each on average.`),
    ...chart("Total spend over time", "Agent, judge and GPU spend, US dollars.", host("ch-cumulative")),
    ...chart("Spend per run", "Colored by suite. Choose a bar for the run.", legend("lg-per-run"), host("ch-per-run")),
    ...chart("Spend by model", "Per day: the agent's models and the judge.", legend("lg-models"), host("ch-models")),
    ...chart("Cache hit rate", "Share of input tokens read from the prompt cache. Higher is cheaper.", host("ch-cache")),
    ...chart("Most expensive tasks", "Average spend per attempt.", table("cost-top-tasks")),
    ...chart("Wasted spend", "Money spent on tasks that did not pass, and on flagged runs (a part of the OSWorld full list and a sanity test count as normal runs).", el("div", { id: "cost-waste" })),
    ...chart("By suite", "Where the money went.", table("cost-suites")),
    soft("Counts model calls by benchmark runs, grounding evals and sanity tests. Local runs and idle VM hours are left out."));
  renderCumulative(entries);
  renderPerRun(runs);
  renderByModel(entries);
  renderCacheRate(runs);
  renderTopTasks(runs);
  renderWaste(runs);
  renderCostSuites(runs);
}

function costView() {
  const bill = state.bill && state.bill.months && state.bill.months.length;
  const runs = state.allRuns !== null && costRuns().length;
  const month = runs ? monthBurn(spendEntries(costRuns())) : null;
  const warning = month && budgetWarning(month, monthLongFmt.format(monthStart(month.key)));
  return [
    warning ? el("p", { class: "warn" }, warning) : null,
    ...billPart(),
    ...usagePart(),
    el("p", { class: "soft small after-rows" }, "The bill is what Operon is charged; test runs used is our own count. Monthly plans such as Claude or Grok are not included."),
    bill ? fold("bills", "Every bill", everyBill) : null,
    runs ? fold("runs", "Every test run and its cost", everyRun) : null,
    runs ? fold("spend", "More spend charts", spendCharts) : null,
  ];
}

// ---------- shell ----------

function render() {
  const { tab, suite } = state.route;
  const focused = document.activeElement && document.activeElement.id;
  const y = window.scrollY;
  for (const a of document.querySelectorAll("nav a")) {
    if (a.dataset.tab === tab) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  // Open sections queue their content while the view is built; it is drawn once the view is on the page.
  pending.length = 0;
  const view = tab === "cost" ? costView() : suite ? detailView(suite) : resultsView();
  document.getElementById("main").replaceChildren(...view.filter(Boolean));
  for (const fill of pending.splice(0)) fill();
  if (focused) document.getElementById(focused)?.focus({ preventScroll: true });
  window.scrollTo(0, y);
  document.getElementById("updated").textContent = state.runsError ? "Results could not be loaded."
    : state.generated ? `Results last updated ${cityTime(state.generated)}.` : "";
}

function navigate() {
  state.route = routeFor(location.hash, store("operon-dash-tab"));
  store("operon-dash-tab", state.route.tab);
  state.selected = null;
  render();
  window.scrollTo(0, 0);
}

const THEME_ICONS = {
  auto: [["M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18z"], ["M12 3a9 9 0 0 0 0 18z", true]],
  light: [["M12 8a4 4 0 1 0 0 8a4 4 0 1 0 0-8z M12 2v2 M12 20v2 M4.9 4.9l1.4 1.4 M17.7 17.7l1.4 1.4 M2 12h2 M20 12h2 M4.9 19.1l1.4-1.4 M17.7 6.3l1.4-1.4"]],
  dark: [["M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"]],
};
function themeIcon(theme) {
  const icon = svg("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" });
  for (const [d, filled] of THEME_ICONS[theme]) icon.append(svg("path", filled ? { d, fill: "currentColor" } : { d }));
  return icon;
}

function bindControls() {
  const themes = ["auto", "light", "dark"];
  const themeBtn = document.getElementById("theme");
  let theme = store("operon-dash-theme") || "auto";
  const applyTheme = () => {
    if (theme === "auto") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", theme);
    themeBtn.replaceChildren(themeIcon(theme));
    themeBtn.title = `Theme: ${theme}`;
    themeBtn.setAttribute("aria-label", `Theme: ${theme}`);
  };
  themeBtn.addEventListener("click", () => {
    theme = themes[(themes.indexOf(theme) + 1) % themes.length];
    store("operon-dash-theme", theme);
    applyTheme();
  });
  applyTheme();
  window.addEventListener("hashchange", navigate);
  let resizeTimer;
  let width = window.innerWidth;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    // Phones resize when the address bar hides: redraw only when the width changes.
    resizeTimer = setTimeout(() => { if (window.innerWidth !== width) { width = window.innerWidth; render(); } }, 150);
  });
}

async function getJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error || `${url}: ${response.status}`);
  }
  return response.json();
}

async function main() {
  bindControls();
  navigate();
  await Promise.all([
    getJson("api/runs").then((index) => {
      state.budget = index.budget_usd || null;
      state.generated = index.generated_at ? new Date(index.generated_at) : null;
      loadRuns(index);
    }).catch((err) => { state.runsError = err.message; }).then(render),
    getJson("api/runcosts").then((d) => { state.runCosts = new Map((d.runs || []).map((r) => [r.run_id, r])); })
      .catch((err) => { state.runCosts = new Map(); state.runCostsError = err.message; }).then(render),
    getJson("api/bill").catch((err) => ({ error: err.message })).then((d) => { state.bill = d; render(); }),
    getJson("data-files/osworld-list.json").then((d) => { state.osworldList = d; }).catch(() => {}).then(render),
    getJson("data-files/run-reviews.json").then((d) => { state.reviews = d; }).catch(() => {}).then(render),
    getJson("api/tasks").then((d) => { state.tasks = d.tasks || []; }).catch(() => { state.tasks = []; state.tasksFailed = true; }).then(render),
  ]);
}

main();
