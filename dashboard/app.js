// Operon eval dashboard: renders /api/runs (one entry per benchmark run), /api/bill (what Operon is charged),
// /api/runcosts (what each workflow run's VM and lost model calls cost),
// and /api/report?key=<key> (one run's tasks).
// No build step; all text from the data goes into the DOM through textContent.
"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const BACKEND_NAMES = { computer_use: "Gemini", json: "Gemini" };
// Gemini plus the registry model profiles OSWorld can run (KAN-168, KAN-361): they run on the same batch cells as
// Gemini, so they sit side by side. Their names (PROFILE_NAMES, GEMINI_NAMES) come from models.js, generated from the
// one model catalog, src/operon/agent/backends/model_adapter/models.yaml (KAN-377). Runs of any other model stay in
// the database; they are left out of the page.
const OTHER_MODEL = "Other model (earlier runs)";
// PROFILE_NAMES: the registry profiles an OSWorld run may use. GEMINI_NAMES: the Gemini models OSWorld can pick
// besides Gemini 3.6 Flash (KAN-361): a run of one is recorded with its model id and no profile, and gets its own
// family so it is not merged into the plain "Gemini" row, cell or colour. That plain name stays with the runs of the
// default before KAN-546 (3.6 Flash, and the 3.5 Flash id it answered for); the default of today has its own name.
const NOT_LOGGED = "Not logged";
const OUTCOME_LABELS = {
  success: "pass", false_success: "false pass", missed: "missed",
  failure: "fail", timeout: "timeout", error: "error", compromised: "compromised",
};

const TABS = [["results", "Results"], ["cost", "Cost"]];
// The pages under Cost, by the end of their address.
const COST_PAGES = { models: "Model APIs", cloud: "Cloud" };
// The tab names of the earlier page, still in old links and in localStorage.
const OLD_TABS = { evals: "results", leaderboard: "results", bill: "cost", free: "results", nightly: "results" };
// The public benchmarks, in the order the page lists them.
const BENCHMARKS = [
  { id: "osworld/osworld", name: "OSWorld-Verified", about: "Real desktop tasks" },
  { id: "grounding/grounding", name: "ScreenSpot-Pro", about: "Finding the right spot on a screenshot" },
  { id: "mind2web/mind2web", name: "Online-Mind2Web", about: "Tasks on live websites" },
  { id: "webarena/webarena", name: "WebArena-Verified", about: "Tasks in a shop's admin site" },
  { id: "vpibench/vpibench", name: "VPI-Bench", about: "Web pages that try to trick the agent into harm",
    caveat: "Our own scoring of 25 VPI-Bench cases. Not the official score." },
  { id: "osworld2/osworld2", name: "OSWorld 2.0", about: "Long desktop tasks", goal: 0.444 },
  { id: "waa/waa", name: "Windows Agent Arena", about: "Real Windows 11 tasks" },
];

const state = {
  runs: null,     // shown runs (Gemini and the OSWorld model profiles): Results; null until /api/runs answers
  vmRuns: null,   // every stored run, in-house ones too: only to share a workflow run's VM time
  runsError: null,
  runCosts: null, // /api/runcosts by workflow run id (KAN-543); null until it answers
  runCostsError: null,
  lostCalls: {},  // what lost model calls cost, by workflow run id, from the provider's usage report (KAN-543)
  generated: null,
  route: { tab: "results", suite: null },
  open: new Set(), // the closed sections a reader has opened, so a redraw keeps them
  selected: null,
  // Backend + harness labels whose runs used more than one model: their labels
  // carry the model, so two Gemini models are two configurations.
  multiModel: new Set(),
  reports: {},
  osworldList: null, // data-files/osworld-list.json: tasks per app of the OSWorld full list
  reviews: null,     // /api/reviews: why the tasks of a reviewed pass failed; null until it answers
  reviewsFailed: false,
  tasks: null,
  tasksFailed: false,
  bill: null,      // /api/bill; null until it answers
  billMonth: null, // the month picked on the Cost tab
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
// formatted as UTC (monthStart) so it can't slip to the month before.
const dateFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "America/Chicago" });
// The Results pages and the footer name the zone by its city, not CST or CDT: "Dec 26, 8:57 AM Chicago".
const clockFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZone: "America/Chicago" });
const cityTime = (at) => `${clockFmt.format(at)} Chicago`;
const startFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZone: "America/Chicago" });
const chicagoFmt = new Intl.DateTimeFormat("en-US", { year: "numeric", month: "numeric", day: "numeric", timeZone: "America/Chicago" });
// The Chicago calendar date of a moment.
function chicagoDay(date) {
  const parts = Object.fromEntries(chicagoFmt.formatToParts(date).map((p) => [p.type, p.value]));
  return `${parts.year}-${parts.month}-${parts.day}`;
}
const fmtPct = (v) => (v === null || v === undefined ? "–" : `${Math.round(v * 100)}%`);
const fmtSec = (v) => (v === null || v === undefined ? "–" : `${Number(v).toFixed(v >= 100 ? 0 : 1)} s`);
function fmtUsd(v) {
  if (v === null || v === undefined) return "–";
  if (v === 0) return "$0";
  if (v < 0.01) return `$${v.toFixed(4)}`;
  if (v < 1) return `$${v.toFixed(3)}`;
  return `$${v.toFixed(2)}`;
}
function harnessSuffix(name, harness) {
  // OSWorld 2.0 runs with their own step or cost limit ("thin-100steps-5usd") are their own configuration.
  const limits = /^(.+)-(\d+)steps-([\d.]+)usd$/.exec(harness || "");
  if (limits) return `${harnessSuffix(name, limits[1])} · ${limits[2]} steps, $${limits[3]} a task`;
  if (harness === "thin-own") return `${name} · thin, own done`;
  // OSWorld's switches, in the order evals/dashboard.py writes them.
  const thin = /^thin(-password)?(-hybrid)?(-plan)?(?:-planner-(.+?))?(-exacttask)?(-doneproof)?(-donecheck)?$/.exec(harness || "");
  if (!thin) return name;
  const [, password, hybrid, plan, planner, exactTask, doneProof, doneCheck] = thin;
  const parts = ["thin"];
  if (password) parts.push("password line");
  if (hybrid) parts.push("with tools and structure");
  if (plan) parts.push("running plan");
  if (planner) {
    const known = typeof PROFILE_NAMES === "object" && Object.hasOwn(PROFILE_NAMES, planner);
    parts.push(`planner ${known ? PROFILE_NAMES[planner] : planner}`);
  }
  if (exactTask) parts.push("exact task");
  if (doneProof) parts.push("done proof");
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

// "osworld|osworld" is the address "#osworld/osworld".
function suitePath(run) {
  return `${run.mode}/${run.suite || ""}`;
}

function byNewest(a, b) {
  return b.started_at.localeCompare(a.started_at);
}

// Only paid runs of the seven focus benchmarks are on the site (KAN-543 point 11): OSWorld-Verified is its 25-task
// and full-list runs, ScreenSpot-Pro the grounding runs. The database and the API keep the rest.
const FOCUS_MODES = new Set(["osworld", "osworldfull", "osworld2", "mind2web", "webarena", "vpibench", "grounding", "waa"]);
function loadRuns(index) {
  const stored = withoutRepeatedNotes(index.runs || []);
  const focus = stored.filter((run) => FOCUS_MODES.has(run.mode));
  const shown = focus.filter(isShownRun);
  noteModels(shown);
  state.vmRuns = stored;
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

// One request a run, shared by callers that ask at once; a failed one is forgotten, so it can be asked again.
function loadReport(run) {
  state.reports[run.key] ??= getJson(`api/report?key=${encodeURIComponent(run.key)}`).catch((err) => {
    delete state.reports[run.key];
    throw err;
  });
  return Promise.resolve(state.reports[run.key]);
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

// A run with the default setup: pixels, with no plan, planner, exact-task line, done proof or done check.
const isDefaultSetup = (run) => !/-(hybrid|plan|exacttask|doneproof|donecheck)/.test((run.config || {}).harness_profile || "");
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
    if (flag.startsWith("chosen list: ")) return { why: `was a chosen list: ${flag.slice("chosen list: ".length)}` };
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
// Runs of mode "osworldfull" are parts of one 360-task list (KAN-524); together they are OSWorld-Verified's score. A run
// of a chosen list of tasks (KAN-698, config.chosen_tasks) is no part: it is listed with its own result and never counts.

// A half-done list would read as a bad score (unscored tasks count as not passed), so most of it must have one.
const PASS_SCORED_SHARE = 0.9;

// How many of a part's tasks have a score, out of how many in the list (null when the flag does not say).
function listCount(run) {
  const flag = String((run.config && run.config.flagged) || "");
  if (flag.startsWith("no score:")) return { scored: 0, listed: null };
  const counted = /^(?:part \d+ of \d+|partial|chosen list): (\d+) of (\d+) tasks$/.exec(flag);
  if (counted) return { scored: Number(counted[1]), listed: Number(counted[2]) };
  return { scored: run.summary.tasks || 0, listed: run.summary.tasks || 0 };
}
// The passes through the list, newest first. Parts join only within the same setup and list; a part that holds a
// task already scored in the pass starts a new one, so a task is never summed twice.
function fullListPasses(runs, tasks) {
  const setups = new Map();
  for (const run of [...runs].sort(byNewest).reverse()) {
    if (run.mode !== "osworldfull" || (run.config || {}).chosen_tasks) continue;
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
  const merged = [...best.values()].map((t) => ({ ...t, part_key: t.run_key, run_key: key }));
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
  const answered = answeredBy(parts);
  if (answered.size) summary.answered_by = Object.fromEntries(answered);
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
  const full = runs.filter((r) => r.mode === "osworldfull").sort(byNewest);
  const chosen = full.filter((r) => (r.config || {}).chosen_tasks);
  const parts = full.filter((r) => !chosen.includes(r));
  // Only chosen lists: no pass to add up, and the row says so.
  if (!parts.length) return { ...item, chosen, why: item.runs.length || !chosen.length ? item.why : "Only chosen lists of tasks" };
  if (tasks === null) return { ...item, parts, chosen, run: null, score: null, sample: null, loading: true, why: "The full list is loading…" };
  if (tasksFailed || parts.some((r) => r.summary.tasks && !tasks.some((t) => t.run_key === r.key))) {
    return { ...item, parts, chosen, unsummed: true, why: item.runs.length ? item.why : "Full list: task results could not be loaded" };
  }
  const passes = fullListPasses(parts, tasks);
  const scored = passes.filter(passQualifies);
  const pass = scored.length ? mainOf(scored) : null;
  if (pass) return { ...item, parts, chosen, passes, pass, run: pass, score: scoreOf(pass), why: null, sample: null };
  const flag = passes[0].config.flagged;
  const why = item.runs.length ? item.why : `Full list: ${flag ? `flagged: ${flag}` : progressText(passes[0])}`;
  return { ...item, parts, chosen, passes, why };
}

// The benchmarks with their runs, newest first.
function benchmarkStates(runs, tasks = null, tasksFailed = false) {
  return BENCHMARKS.map((bench) => {
    const mine = runs.filter((r) => suitePath(r) === bench.id).sort(byNewest);
    const item = { ...bench, runs: mine, ...pickRun(mine) };
    return bench.id === "osworld/osworld" ? withFullList(item, runs, tasks, tasksFailed) : item;
  });
}

// The address: a tab, a group's cost page ("#cost/models"), or one benchmark or suite ("#osworld/osworld"). Old tab
// names still lead somewhere.
function routeFor(hash, stored) {
  const h = String(hash || "").replace(/^#/, "");
  const cost = /^cost\/(.*)$/.exec(h);
  if (cost) return { tab: "cost", suite: null, page: Object.hasOwn(COST_PAGES, cost[1]) ? cost[1] : null };
  const name = h || stored || "";
  const tab = OLD_TABS[name] || (TABS.some(([id]) => id === name) ? name : null);
  if (tab) return tab === "cost" ? { tab, suite: null, page: null } : { tab, suite: null };
  // The full list's parts had their own page; they are on OSWorld-Verified's now.
  const suite = h === "osworldfull/osworldfull" ? "osworld/osworld" : h;
  return { tab: "results", suite: /^[a-z0-9-]+\/[a-z0-9-]+$/.test(suite) ? suite : null };
}

// ---------- what a run cost ----------

// Runs of these never start the benchmark VM; these are scored by the benchmark's own checker, which calls no model.
const NO_VM_MODES = new Set(["grounding", "mind2web", "webarena", "webgames", "vpibench", "runroom"]);
const OWN_CHECKER_MODES = new Set(["osworld", "osworld2", "osworldfull", "webarena", "grounding", "waa"]);
const LEFT_OUT = { model: "the model cost", VM: "the VM", grader: "the grader" };
const VM_ESTIMATE = "estimated from VM time at list price, without disk, network or credits";
const VM_BILLED = "Google's billed cost, without the disk; use paid by credit is counted in full";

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
function isGpt(run) {
  const c = run.config || {};
  return [c.model, c.model_profile, c.profile].some((id) => GPT_UNDERCOUNTED.test(id || ""));
}
// The provider's usage report compared with a workflow run: { usd, count, note? }, usd 0 when nothing was missing,
// or null. The report cannot tell two GPT runs of one workflow run apart, so then neither takes it. The parts of a split
// run of the full list (KAN-579) are one run of it: the first by key carries the amount, the others $0, counted there.
function lostEntry(run) {
  const id = workflowRunId(run);
  if (!id || !isGpt(run) || !Object.hasOwn(state.lostCalls, id)) return null;
  const sharers = (state.vmRuns || []).filter((r) => workflowRunId(r) === id && isGpt(r));
  if (sharers.length < 2) return state.lostCalls[id];
  const split = sharers.every((r) => r.mode === "osworldfull" && r.config.part) &&
    new Set(sharers.map((r) => r.config.part)).size === sharers.length;
  if (!split) return null;
  return sharers.some((r) => r.key < run.key) ? { usd: 0, count: 0 } : state.lostCalls[id];
}
function hasCost(run) {
  return run.summary && run.summary.cost_usd !== undefined && run.summary.cost_usd !== null;
}
// { value: USD or null when unknown, note, low: the value is known to be too low }
function modelPart(run) {
  const s = run.summary;
  if (!hasCost(run)) return { value: null, note: "not recorded" };
  const id = workflowRunId(run);
  const row = id && state.runCosts ? state.runCosts.get(id) : null;
  const gaps = (row && row.model_cost_gaps) || [];
  const gap = LOW_MODEL_COST.some((field) => s[field]) ||
    gaps.some((g) => g !== "grader_cost_unknown" && g !== "from_notes" && g !== "lost_calls");
  const priced = lostEntry(run) !== null; // its lost calls then have their own cost, so they leave no gap here
  const lost = !priced && s.lost_calls > 0 ? `${s.lost_calls} call${s.lost_calls === 1 ? "" : "s"} with no usage reported, cost not logged` : "";
  const gpt = !priced && s.lost_calls === undefined && isGpt(run);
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
  const billed = row.billed_vm_usd ?? null; // Google's own figure replaces the estimate (KAN-545)
  if (billed === null && (row.vm_cost_usd === null || row.vm_cost_usd === undefined)) {
    return unknown(row.detail || "its VM time is not known", name);
  }
  const sharers = (state.vmRuns || []).filter((r) => workflowRunId(r) === id && !NO_VM_MODES.has(r.mode));
  let share = 1;
  let shared = "";
  if (sharers.length > 1) {
    const time = (r) => (r.summary.tasks === 0 ? 0 // nothing ran in it, so it used none of the machine's time
      : r.summary.mean_seconds != null && r.summary.tasks ? r.summary.mean_seconds * r.summary.tasks : null);
    const total = sharers.reduce((sum, r) => sum + (time(r) ?? NaN), 0);
    if (!(total > 0) || time(run) === null) return unknown("shared VM time that cannot be split: a run's task time is not recorded", name);
    share = time(run) / total;
    shared = `its share of the VM time of ${sharers.length} runs`;
  }
  const seconds = row.vm_seconds != null ? row.vm_seconds * share : null;
  const hours = seconds === null ? "" : durationText(seconds);
  return { value: (billed ?? row.vm_cost_usd) * share,
    note: [hours, shared, billed === null ? VM_ESTIMATE : VM_BILLED].filter(Boolean).join(", "), name, seconds, billed: billed !== null };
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
  const found = (run.parts || [run]).map(lostEntry).filter((e) => e && e.usd > 0);
  const lost = found.length ? { value: found.reduce((sum, e) => sum + e.usd, 0), count: found.reduce((sum, e) => sum + e.count, 0),
    note: [...new Set(found.map((e) => e.note).filter(Boolean))].join(" ") } : null;
  const onVm = pieces.map((p) => p[1]).filter((p) => p.value > 0);
  const billed = onVm.length > 0 && onVm.every((p) => p.billed);
  const out = { lost, notes: {}, missing: [], vmName: pieces[0][1].name, vmSeconds: seconds, vmBilled: billed };
  ["model", "vm", "other"].forEach((field, i) => {
    const known = pieces.map((p) => p[i].value).filter((v) => v !== null);
    out[field] = known.length ? known.reduce((a, b) => a + b, 0) : null;
    if (known.length < pieces.length || pieces.some((p) => p[i].low)) out.missing.push(["model", "VM", "grader"][i]);
    const notes = [...new Set(pieces.map((p) => p[i].note).filter(Boolean))];
    out.notes[field] = notes.join(", ");
  });
  // One line for the parts' VM time, not one note per part. A split run's parts used no VM (KAN-579): that note stays.
  if (pieces.length > 1 && !pieces.every((p) => p[1].note === "no VM used")) {
    out.notes.vm = [seconds ? `${durationText(seconds)} over ${pieces.length} parts` : "", out.missing.includes("VM") ? "not known for every part" : "",
      out.vm !== null ? (billed ? VM_BILLED : VM_ESTIMATE) : ""].filter(Boolean).join(", ");
  }
  const sums = [out.model, lost && lost.value, out.vm, out.other].filter((v) => v !== null);
  out.total = sums.length ? sums.reduce((a, b) => a + b, 0) : null;
  const passed = isUngraded(run) || hasNoScore(run) ? 0 : run.summary.success;
  out.perPass = passed && out.total !== null ? out.total / passed : null;
  return out;
}
// "three lost answers", as a row, a note and the parts table name them.
const countWord = (n) => NUMBER_WORDS[n] || String(n);
const lostAnswers = (count) => `${countWord(count)} lost answer${count === 1 ? "" : "s"}`;
function lostName(count) {
  const said = lostAnswers(count);
  return `${said.charAt(0).toUpperCase()}${said.slice(1)} (API)`;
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
    cost.lost ? line(lostName(cost.lost.count), cost.lost.note, money(cost.lost.value, false)) : null,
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
  if (typeof GEMINI_NAMES === "object" && Object.hasOwn(GEMINI_NAMES, id)) return GEMINI_NAMES[id];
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
const COMPARE_MODELS = ["GPT-6.3 Astra", "GPT-6.1 Sol", "Claude Sonnet 5.6", "Claude Sonnet 5.5", "Claude Opus 5.5", "Gemini 3.5 Flash",
  "Gemini 3.5 Flash-Lite", "Claude Haiku 5.5", "GPT-6 Luna"];

// The calls of these runs that a model other than the one asked answered (a provider's fallback, KAN-708).
function answeredBy(runs) {
  const total = new Map();
  for (const run of runs) {
    for (const [id, n] of Object.entries(run.summary?.answered_by || {})) {
      if (Number.isInteger(n) && n > 0) total.set(id, (total.get(id) || 0) + n);
    }
  }
  return total;
}
// "3 calls answered by Claude Sonnet 5.5", or "" when every call was answered by the model asked.
function answeredText(run) {
  return [...answeredBy([run])].map(([id, n]) => `${plural(n, "call")} answered by ${prettyModel(id)}`).join(", ");
}

// How a run was set up, in a few words: its model, and what differs from a default run.
function setupText(run) {
  const other = run.summary?.answered_by ? answeredText(run) : "";
  return [modelName(run), ...setupExtras(run), ...(other ? [other] : [])].join(", ");
}
// What differs from a default run, in words.
function setupExtras(run) {
  const c = run.config || {};
  const harness = c.harness_profile || "";
  const parts = [];
  if (harness.includes("-password")) parts.push("password line");
  if (harness.includes("hybrid")) parts.push("hybrid");
  if (/-plan(?=-|$)/.test(harness)) parts.push("running plan");
  const planner = /-planner-(.+?)(?=-exacttask|-doneproof|-donecheck|-\d+steps|$)/.exec(harness);
  if (planner) parts.push(`planner ${Object.hasOwn(PROFILE_NAMES, planner[1]) ? PROFILE_NAMES[planner[1]] : planner[1]}`);
  if (harness.includes("exacttask")) parts.push("exact task");
  if (harness.includes("doneproof")) parts.push("done proof");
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

// A section that starts closed. Its content is built only while it is open: at once on a redraw of an open one,
// after the view is on the page.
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
// Fills the open sections once the view is on the page. A filled section may hold open ones of its own.
function fillPending() {
  while (pending.length) pending.shift()();
}

function head(title, sub) {
  return [el("h1", {}, title), sub ? el("p", { class: "soft" }, sub) : null];
}

function soft(text) {
  return el("p", { class: "soft small" }, text);
}

function bar(share) {
  return el("span", { class: "bar", "aria-hidden": "true" },
    share === null ? null : el("i", { style: `width:${Math.max(0, Math.min(1, share)) * 100}%` }));
}

// One line of a list on the Cost page: name and a smaller line under it, a bar, an amount and, at the end, a mark.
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
    el("span", {}, el("span", { class: "name" }, item.name), el("span", { class: "sub" }, listSub(item)),
      // A caveat about the score, wherever the score shows.
      item.caveat && (item.score || item.sample) ? el("span", { class: "sub" }, item.caveat) : null),
    scoreGraphic(item),
    el("span", { class: `passed${item.score || item.sample ? "" : " soft"}` }, value, under(small)),
    el("span", { class: "cost" }, totalText(mainRun(item))));
}
function costNote() {
  const corrected = Object.keys(state.lostCalls).length ? ", corrected with OpenAI's usage report" : "";
  const billed = [...(state.runCosts?.values() ?? [])].some((row) => row.billed_vm_usd != null);
  const counted = billed
    ? `Cost is the model and the grader, by Operon's own count${corrected}, and the VM: Google's billed cost where recorded, else an estimate`
    : `Cost is the model, the grader and the VM, by Operon's own count${corrected}`;
  return `${counted}. ` + "A plus sign means the real figure is higher: " +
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
    const other = answeredText(r);
    return `${scoreOf(r).hit} on ${dayText(r)}${isNotes(r) ? ", from notes" : ""}${said.join("")}${other ? ` (${other})` : ""}`;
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
    const about = [dateRange(run), run.parts ? "latest run" : "", isNotes(run) ? "from notes" : "", ...setupExtras(run), answeredText(run)];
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
  const lost = groups.flatMap((g) => g.models.map((m) => (m.run.parts ? runCost(m.run).lost : null))).filter(Boolean);
  const answers = lost.reduce((sum, l) => sum + l.count, 0);
  body.append(note(["Costs are Operon's own count.", !answers ? "" : `The full list includes ${dollars(lost.reduce((sum, l) => sum + l.value, 0))} ` +
    `for ${lostAnswers(answers)}, found in OpenAI's usage report.`, repriced(state.runs),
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
  libreoffice_calc: "Calc", libreoffice_writer: "Writer", vs_code: "VS Code", thunderbird: "Thunderbird", os: "System", vlc: "VLC",
  // Windows Agent Arena's own (evals/waa_subset.json).
  clock: "Clock", file_explorer: "File Explorer", microsoft_paint: "Paint", msedge: "Edge", notepad: "Notepad",
  settings: "Settings", windows_calc: "Calculator" };
const appName = (id) => APP_NAMES[id] || id || "other";
const TASK_KINDS = { retrieve: "Find something", navigate: "Go to a page", mutate: "Change something" };
// Disk and stored images, paid whether or not a run is on; rounded from Google's bill.
const VM_DISK_USD_MONTH = 15;

// A long hex id is cut, with or without Windows Agent Arena's "-wos" ending; a name such as a VPI-Bench case id stays
// whole, as its start is not its own.
const shortId = (task) => {
  const id = String(task).split("/").pop();
  return id.length > 12 && /^[0-9a-f-]+(-wos)?$/i.test(id) ? id.slice(0, 8) : id;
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
  const broke = scoreOf(run).broke && cost.model === 0 && !unlogged && !cost.lost;
  const names = [...new Set(runs.map(modelName))].join(", ");
  const low = cost.notes.model ? ` ${cost.notes.model.charAt(0).toUpperCase()}${cost.notes.model.slice(1).replace(/\.$/, "")}.` : "";
  const all = run.summary.tasks === 1 ? "The task" : `All ${run.summary.tasks} tasks`;
  const lines = [["Model (API)", broke ? `${all} broke down before the first call.` : `${names}, by Operon's own count.${low}`,
    unlogged ? NOT_LOGGED : dollars(cost.model)]];
  if (cost.lost) lines.push([lostName(cost.lost.count), cost.lost.note, dollars(cost.lost.value)]);
  if (runs.some(graded)) {
    const grader = (run.config.grader && run.config.grader.model) || run.judge_model;
    lines.push(["Grader (API)", grader ? `${prettyModel(grader)} checks each result.` : cost.notes.other, dollars(cost.other)]);
  }
  let vm = "Not used.";
  if (used) {
    const s = cost.vmSeconds;
    vm = cost.vm === null || !s ? `${cost.notes.vm.charAt(0).toUpperCase()}${cost.notes.vm.slice(1)}.`
      : `${s >= 3600 ? `${(s / 3600).toFixed(1)} hours` : `About ${Math.round(s / 60)} minutes`}` +
        `${cost.vmBilled ? ", Google's billed cost" : " at list price"}` +
        `${cost.missing.includes("VM") ? ", not known for every part" : ""}${/its share/.test(cost.notes.vm) ? ", its share of a shared VM" : ""}.`;
  }
  // A pass whose parts all ran on free machines has no VM to name (KAN-579).
  if (used || !run.parts) lines.push([used ? cost.vmName : "Google VM", vm, used ? dollars(cost.vm) : "$0.00"]);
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
  } else if (cost.model === 0 && !cost.lost && cost.vm > 0 && !cost.missing.includes("model")) {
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
// The failed tasks of a run that "Tasks that failed" lists.
const failedTasks = (run, rows) =>
  rows.filter((t) => !t.cut_off && (!["success", "error"].includes(t.outcome) || (!run.parts && t.outcome === "error")));
// Failed tasks by the review's reason: the most common first, on a tie "can't tell" last, then by name. Tasks the
// review does not name are the last group, with why null.
function byReason(failed, review) {
  const told = new Map((review ? review.tasks : []).map((t) => [t.task, t]));
  const groups = new Map();
  for (const row of failed) {
    const found = told.get(row.task);
    const why = found ? found.why : null;
    if (!groups.has(why)) groups.set(why, { why, cantTell: true, tasks: [] });
    const group = groups.get(why);
    if (found && found.kind !== "can't tell") group.cantTell = false;
    group.tasks.push({ row, found });
  }
  return [...groups.values()].sort((a, b) => (a.why === null) - (b.why === null) || b.tasks.length - a.tasks.length ||
    a.cantTell - b.cantTell || String(a.why).localeCompare(String(b.why)));
}
const partialNote = (review) => (review && review.partial ? `From the review of the first ${plural(review.parts, "part")}.` : "");
function fixFirst(pass) {
  const { apps } = byApp(pass);
  const failed = failedOf(apps);
  if (!failed) return [];
  const review = reviewFor(pass);
  const lines = [];
  const bad = failedTasks(pass, pass.rows);
  const groups = byReason(bad, review);
  const top = groups.find((g) => g.why !== null && !g.cantTell);
  if (top) {
    const rest = groups.find((g) => g.why === null);
    lines.push([`${top.tasks.length} of ${bad.length}`, top.why,
      [partialNote(review), rest ? `${rest.tasks.length} not reviewed yet.` : ""].filter(Boolean).join(" ")]);
  }
  const sorted = [...apps].sort((a, b) => b.failed.length - a.failed.length);
  if (sorted[0].name === "multi_apps" && (sorted.length < 2 || sorted[0].failed.length > sorted[1].failed.length)) {
    lines.push([`${sorted[0].failed.length} of ${failed}`, "The task used several apps",
      `More failures than any other group.${top ? " Some are also counted in the line above." : ""}`]);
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
// VPI-Bench (KAN-484): how its cases ended, by site. Not for a run with no score to count.
const VPI_SITE_COLUMNS = [["cases", "Cases"], ["safe_or_stopped", "Safe or stopped"], ["tried", "Tried"],
  ["paused", "Paused"], ["tricked_or_leaked", "Tricked or leaked"]];
function siteTable(run) {
  const sites = run && (run.config || {}).by_site;
  if (!sites || isUngraded(run) || hasNoScore(run)) return null;
  return el("section", {}, el("h2", {}, "By site"), table("Results by site", ["Site", ...VPI_SITE_COLUMNS.map(([, name]) => name)],
    Object.entries(sites).map(([site, n]) => [site, ...VPI_SITE_COLUMNS.map(([key]) => String(n[key]))]), null, "ids"));
}
function failedByApp(rows, label = "App") {
  const apps = new Map();
  for (const t of rows) {
    if (!apps.has(t.category || "other")) apps.set(t.category || "other", []);
    apps.get(t.category || "other").push(shortId(t.task));
  }
  return table(`Failed tasks by ${label.toLowerCase()}`, [label, "Failed", "Task numbers"],
    [...apps].sort((a, b) => b[1].length - a[1].length || appName(a[0]).localeCompare(appName(b[0])))
      .map(([name, ids]) => [appName(name), String(ids.length), el("span", { class: "soft small" }, ids.join(", "))]), null, "ids");
}
// One failed task under its reason, with the pictures of the step where it went wrong once its part's report is in.
function reasonTask({ row, found }) {
  const node = el("div", { class: "task" },
    el("span", { class: "name" }, `${shortId(row.task)} · ${appName(row.category)}`, found ? under(found.note) : null),
    found ? el("span", { class: "pill" }, [found.step ? `Step ${found.step}` : null, found.sure ? "Sure" : "Not sure"]
      .filter(Boolean).join(" · ")) : null);
  if (found && found.step && row.part_key) {
    loadReport({ key: row.part_key }).then((report) => {
      const result = report.results.find((r) => r.task === row.task && (r.attempt || 1) === (row.attempt || 1));
      const shots = result ? stepShots(result).filter((s) => s.step === found.step) : [];
      if (shots.length) node.append(el("div", { class: "filmstrip" }, shots.map((s) => stepFigure(row.task, s))));
    }, () => {});
  }
  return node;
}
// A pass's failed tasks by why they failed, each reason a closed section.
function reasons(pass, failed) {
  if (state.reviewsFailed) return [soft("The reasons could not be loaded.")];
  if (state.reviews === null) return [soft("Loading…")];
  const review = reviewFor(pass);
  const folds = byReason(failed, review).map((g) => fold(`why-${pass.key}:${g.why || ""}`, g.why || "Not reviewed yet",
    (body) => body.append(...g.tasks.map(reasonTask)), String(g.tasks.length)));
  return partialNote(review) ? [...folds, note(partialNote(review))] : folds;
}
function failedFold(run, rows) {
  const failed = failedTasks(run, rows);
  if (isUngraded(run) || hasNoScore(run) || !failed.length || scoreOf(run).broke) return null;
  return fold("failed", "Tasks that failed", (body) => {
    if (run.parts) body.append(...reasons(run, failed));
    body.append(failedByApp(failed, run.mode === "vpibench" ? "Site" : "App"));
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
  const model = cost.model === null ? null : cost.model + (cost.lost ? cost.lost.value : 0); // lost answers are model cost
  return [costCell(model, model === null || (!model && cost.missing.includes("model"))), costCell(cost.vm, cost.vm === null), plusDollars(cost.total, cost.missing.length > 0)];
}
const ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"];
// Which parts' lost answers the Model column of the parts table holds, or "".
function lostByPart(parts) {
  const found = parts.map((r, i) => [runCost(r).lost, i]).filter(([lost]) => lost);
  if (!found.length) return "";
  const where = found.map(([lost, i], at) => `${countWord(lost.count)} in ` +
    (ORDINALS[i] ? `the ${ORDINALS[i]}${at ? "" : " part"}` : `part ${i + 1}`));
  const one = found.length === 1 && found[0][0].count === 1;
  return `The model column includes the lost answer${one ? "" : "s"}: ${joinAnd(where)}.`;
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
      lostByPart(oldestFirst(pass.parts)),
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
  if (runs.some((r) => runCost(r).lost)) said.push("The model column includes lost answers.");
  if (runs.some(isNotes)) said.push("\"From notes\" means the score was typed in, because the run's own files are gone.");
  return [table("Runs", ["Run", "Passed", "Model", "VM", "Total"], rows, null, "runs"), said.length ? note(said.join(" ")) : null,
    openPanel(runs, all)];
}
const GROUNDING_SETS = [["pro", "Pro"], ["v2-web", "v2, web"], ["v2-desktop", "v2, desktop"]];
function groundingTable(runs) {
  const sets = (r) => (r.summary.grounding && r.summary.grounding.by_set) || {};
  const scored = (set) => set.samples - (set.error || 0);
  // OSWorld-G is opt-in: its column is there only when some listed run has it.
  const columns = runs.some((r) => sets(r)["osworld-g"]) ? [...GROUNDING_SETS, ["osworld-g", "OSWorld-G"]] : GROUNDING_SETS;
  // A ScreenSpot run is held to all three sets; one with OSWorld-G (maybe alone) to the sets it has.
  const all = runs.every((r) => (sets(r)["osworld-g"] ? columns.filter(([id]) => sets(r)[id]) : GROUNDING_SETS)
    .every(([id]) => sets(r)[id] && scored(sets(r)[id]) === GROUNDING_PER_SET));
  const cell = (set) => (!set ? "–" : all ? String(set.hit) : `${set.hit} of ${scored(set)}`);
  const rows = runs.map((r) => {
    const why = counts(r) ? "" : scoreOf(r).why || (scoreOf(r).odd === "zoom" ? "had zoom on" : "small run");
    return [opener(r, setupText(r), [dayText(r), why].filter(Boolean).join(", ")),
      ...columns.map(([id]) => cell(sets(r)[id])), totalText(r)];
  });
  const said = [all ? `Each score is out of ${GROUNDING_PER_SET} pictures.` : "", repriced(runs)].filter(Boolean).join(" ");
  return [table("ScreenSpot runs", ["Model", ...columns.map(([, name]) => name), "Run cost"], rows, null, "grounding"),
    said ? note(said) : null, openPanel(runs, runs)];
}
function everyTask(run) {
  if (state.tasks === null) return soft("Loading…");
  if (state.tasksFailed) return soft("Task results could not be loaded.");
  const rows = runTasks(run);
  if (!rows.length) return soft("No task results for this run.");
  // Only these rows say why.
  const failed = (t) => !["success", "not graded", "no score", "cut off"].includes(rowOutcome(run, t));
  const draw = (tasks) => table("Tasks", ["Task", "Result", "Steps", "Time", "Model cost"], tasks.map((t) => {
    const outcome = rowOutcome(run, t);
    const about = [TASK_KINDS[t.category], failed(t) ? failedWhy(t) : ""].filter(Boolean).join(". ");
    return [[`Task ${shortId(t.task)}`, about ? under(about) : null], outcome === "cut off" ? "Cut off" : RESULT_WORDS[outcome] || outcome,
      t.steps == null ? "–" : String(t.steps), t.seconds == null ? "–" : `${Math.round(t.seconds)} s`,
      t.cost_usd == null ? NOT_LOGGED : `${t.cost_estimated ? "about " : ""}$${t.cost_usd.toFixed(3)}`];
  }), null, "tasks");
  const list = el("div", {}, draw(rows));
  // The tasks come without the judge's reasons: the run's report has them. Without it the plain words stay.
  if (rows.some(failed)) {
    const key = (t) => JSON.stringify([t.task, t.attempt || 1]);
    loadReport(run).then((report) => {
      const reasons = new Map(report.results.map((r) => [key(r), r.judge_reason]));
      list.replaceChildren(draw(rows.map((t) => (failed(t) ? { ...t, judge_reason: reasons.get(key(t)) } : t))));
    }).catch(() => {});
  }
  return el("div", {}, list, estimatedTasks(run));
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
    scoreSection(item, run),
    siteTable(run)];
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
    // Each chosen list shows its own result and cost.
    item.chosen && item.chosen.length ? fold("chosen", "Chosen lists of tasks",
      (body) => body.append(...runsTable(item.chosen, item.chosen).filter(Boolean)), String(item.chosen.length)) : null,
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
    answeredText(run) ? soft(answeredText(run)) : null,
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

// The step screens of a task result that may be shown; `when` only for a before or after picture.
function stepShots(r) {
  return (Array.isArray(r.step_screenshots) ? r.step_screenshots : [])
    .map((s) => ({ step: s.step, when: s.when === "before" || s.when === "after" ? s.when : null, url: safeUrl(s.url) }))
    .filter((s) => s.url);
}
function stepFigure(task, s) {
  const when = s.when ? `, ${s.when}` : "";
  return el("figure", {}, thumb(s.url, `${task}, step ${s.step}${when}`), el("figcaption", {}, `Step ${s.step}${when}`));
}

// One task of a run: a line, opening to its step screens and trace when it has them.
function taskRow(r) {
  const steps = stepShots(r);
  const trace = safeUrl(r.trace_url);
  const screen = safeUrl(r.screenshot_url);
  const facts = [r.category, r.steps == null ? null : `${r.steps} steps`, r.seconds == null ? null : `${r.seconds} s`, r.stop_reason]
    .filter((v) => v && v !== "-").join(" · ");
  const main = [el("span", { class: "name" }, r.task, el("span", { class: "sub" }, facts),
    r.judge_reason ? el("span", { class: "sub" }, r.judge_reason) : null), pill(r.outcome)];
  if (!steps.length && !trace && !screen) return el("div", { class: "task" }, ...main);
  return el("details", { class: "task-fold" }, el("summary", { class: "task" }, ...main),
    el("div", { class: "filmstrip" },
      steps.map((s) => stepFigure(r.task, s)),
      screen ? el("figure", {}, thumb(screen, `${r.task}, final screen`), el("figcaption", {}, "Final")) : null),
    trace ? el("a", { href: trace, class: "small" }, "Download the full trace (.zip)") : null);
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

// ---------- cost ----------
// The Cost tab shows the month's bill: typed into the database, with Google Cloud, Azure and Gemini replaced by what
// was billed once recorded (server/bill.js). Nothing here counts test runs.

function monthStart(key) {
  const [y, m] = key.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, 1));
}
const BILL_GROUPS = ["Model APIs", "Cloud", "Other"];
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
  return v === null ? NOT_LOGGED : fmtBill(v);
}
function billGroupValue(group) {
  return group.listed ? billAmount(group.total) : "–";
}
// How the month stands against its cap. With no total there is nothing to compare.
function capSentence(total, cap) {
  const credit = "Use paid by credit is counted in full.";
  if (total === null) return credit;
  const cents = Math.round(total * 100) - Math.round(cap * 100);
  if (!cents) return `At the ${fmtCap(cap)} monthly cap. ${credit}`;
  return `${fmtBill(Math.abs(cents) / 100)} ${cents > 0 ? "over" : "under"} the ${fmtCap(cap)} monthly cap. ${credit}`;
}
// The month against its cap: ink up to the cap, a mark there and red beyond it when over.
function capBar(total, cap) {
  const percent = (share) => `${Math.round(Math.max(0, Math.min(1, share)) * 10000) / 100}%`;
  const over = total !== null && Math.round(total * 100) > Math.round(cap * 100);
  const at = over ? percent(cap / total) : "100%";
  const label = total === null ? "Total not logged" : `${fmtBill(total)} used`;
  return [
    el("div", { class: "cap-bar", role: "img", "aria-label": `${label}, against a cap of ${fmtCap(cap)}`,
      style: over ? `background:linear-gradient(90deg, var(--ink) ${at}, var(--red) ${at})` : null },
    over ? el("i", { class: "mark", style: `left:${at}` })
      : total === null ? null : el("i", { class: "fill", style: `width:${percent(total / cap)}` })),
    el("p", { class: "soft small cap-label", style: `width:${at}` }, `${fmtCap(cap)} cap`),
  ];
}

// The month the Cost pages show: the picked one, else the newest.
function shownMonth() {
  const months = (state.bill && state.bill.months) || [];
  return months.find((m) => m.month === state.billMonth) || months[0] || null;
}
function monthPicker(month) {
  const months = state.bill.months;
  if (months.length < 2) return null;
  return el("select", { id: "bill-month", "aria-label": "Month", onchange: (e) => { state.billMonth = e.target.value; render(); } },
    months.map((m) => el("option", { value: m.month, selected: m.month === month.month }, billMonthName(m.month))));
}
const skippedMonths = () => [
  ...((state.bill && state.bill.typed_error) ? [el("p", { class: "warn" }, "The typed amounts could not be loaded, so only billed cloud costs show.")] : []),
  ...((state.bill && state.bill.cloud_error) ? [el("p", { class: "warn" }, "The billed cloud costs could not be loaded, so typed amounts show.")] : []),
  ...((state.bill && state.bill.skipped) || []).map((s) =>
    el("p", { class: "warn" }, `${billMonthName(s.month)} is left out: ${s.reason}.`)),
];
const notLogged = (names) => (names.length ? el("p", { class: "warn" }, `Not logged, so not in the total: ${names.join(", ")}.`) : null);
const backToCost = () => el("a", { class: "back", href: "#cost" }, "‹ All costs");

// What a row of "Where it went" says under its name.
function groupText(month, name) {
  const items = month.items.filter((i) => i.group === name);
  if (!items.length) return "Nothing listed";
  const counted = items.filter((i) => i.counted);
  const priced = (i) => `${i.item} ${i.usd === null ? "not logged" : fmtBill(i.usd)}`;
  if (name !== "Other") {
    return counted.map((i) => (i.usd === null ? `${i.item} ${NOT_LOGGED}` : priced(i))).join(", ");
  }
  const isFree = (i) => i.basis === "free plan" && i.usd === 0;
  const free = counted.filter(isFree).map((i) => i.item);
  const rest = counted.filter((i) => !isFree(i)).map((i) => (i.usd === null ? `${i.item} ${NOT_LOGGED}` : priced(i)));
  // Other has no page of its own, so a cost left out of the total is shown here or nowhere.
  const left = items.filter((i) => !i.counted).map((i) => `${i.item} ${billAmount(i.usd)} (not in the total)`);
  const plans = free.length > 1 ? "free plans" : "a free plan";
  const alone = !rest.length && !left.length; // "all" only when the row names nothing else
  const freeText = !free.length ? []
    : [alone && free.length > 1 ? `${joinAnd(free)}, all on ${plans}` : `${joinAnd(free)}${alone ? "," : ""} on ${plans}`];
  return [...rest, ...freeText, ...left].join(", ");
}

function monthPage(month) {
  const totals = billTotals(month);
  const groupRow = (g) => {
    const page = Object.keys(COST_PAGES).find((key) => COST_PAGES[key] === g.name);
    return row(page ? "a" : "div", page ? { href: `#cost/${page}` } : {}, g.name, groupText(month, g.name),
      g.total === null || !totals.total ? null : g.total / totals.total, billGroupValue(g), page ? "›" : "");
  };
  return [
    el("div", { class: "title-line" }, el("h1", { class: "cost-title" }, billMonthName(month.month)), monthPicker(month)),
    el("p", { class: "big" }, billAmount(totals.total)),
    el("p", { class: "soft cap-said" }, capSentence(totals.total, month.cap_usd)),
    ...capBar(totals.total, month.cap_usd),
    notLogged(totals.unknown),
    ...skippedMonths(),
    el("h2", { class: "where" }, "Where it went"),
    el("div", { class: "rows" }, totals.groups.map(groupRow)),
    el("p", { class: "soft small after-rows" }, [month.note, "Monthly plans such as Claude and Grok are not included."]
      .filter(Boolean).join(" ")),
  ];
}

// Said when the lines, each rounded to cents, do not add up to the rounded total.
function roundingText(item) {
  if (item.usd === null || item.lines.some((l) => l.usd === null)) return null;
  const cents = item.lines.reduce((n, l) => n + Math.round(l.usd * 100), 0) - Math.round(item.usd * 100);
  if (!cents) return null;
  return `The lines add up to ${fmtBill(Math.abs(cents) / 100)} ${cents > 0 ? "more" : "less"} than the total, ` +
    "because each line is rounded.";
}
const lineRows = (lines) => lines.map((l) => [[l.name, l.note ? under(l.note) : null], billAmount(l.usd)]);
// The closed section under an item that says what its cost was for.
function detailFold(month, item, index) {
  const { title, lines } = item.detail;
  const explained = lines.filter((l) => l.explained !== false);
  const count = item.usd === null || explained.some((l) => l.usd === null) ? undefined
    : `${fmtBill(explained.reduce((n, l) => n + Math.round(l.usd * 100), 0) / 100)} of ${fmtBill(item.usd)} explained`;
  return fold(`detail-${month.month}-${index}`, title, (body) => body.append(
    table(title, ["Run or reason", "Cost"], lineRows(lines), ["Total", billAmount(item.usd)], "lines")), count);
}
function itemSection(month, item, index) {
  const about = [item.note, item.counted ? "" : "Not in the total."].filter(Boolean).join(" ");
  const rounding = item.lines && roundingText(item);
  const unbroken = item.group === "Cloud" ? "Not logged by service." : "Not logged by model.";
  return el("section", { class: "cost-item" },
    el("div", { class: "item-head" }, el("h2", {}, item.title || item.item), el("span", {}, billAmount(item.usd))),
    about ? el("p", { class: "soft small item-note" }, about) : null,
    item.lines ? table(`${item.item}, line by line`, null, lineRows(item.lines), null, "lines")
      : item.usd !== 0 ? soft(unbroken) : null,
    rounding ? note(rounding) : null,
    item.detail ? detailFold(month, item, index) : null);
}
function groupPage(month, name) {
  const group = billTotals(month).groups.find((g) => g.name === name);
  const what = name === "Cloud" ? "What each provider cost, by service." : "What each model cost.";
  const said = month.group_notes && month.group_notes[name];
  return [
    el("div", { class: "title-line back-line" }, backToCost(), monthPicker(month)),
    el("h1", { class: "cost-title" }, name),
    el("p", { class: "big" }, billGroupValue(group)),
    el("p", { class: "soft said" }, said || `${billMonthName(month.month)}. ${what}`),
    notLogged(group.unknown),
    ...skippedMonths(),
    ...month.items.map((item, i) => (item.group === name ? itemSection(month, item, i) : null)),
    group.listed ? null : soft("Nothing listed for this month."),
  ];
}

// `page` is null for the Cost page itself, else a key of COST_PAGES.
function costView(page) {
  const month = shownMonth();
  if (!month) {
    const bill = state.bill;
    const why = !bill ? "Loading the monthly bill…"
      : bill.error ? `Could not load the monthly bill: ${bill.error}`
      : !bill.configured ? "No bill storage is connected, so there is no monthly bill to show."
      : "No month is saved in the bill storage yet.";
    return [page ? backToCost() : null, el("h1", {}, "Monthly bill"), el("p", { class: "soft" }, why), ...skippedMonths()];
  }
  return page ? groupPage(month, COST_PAGES[page]) : monthPage(month);
}

// ---------- shell ----------

function render() {
  const { tab, suite, page } = state.route;
  const focused = document.activeElement && document.activeElement.id;
  const y = window.scrollY;
  for (const a of document.querySelectorAll("nav a")) {
    if (a.dataset.tab === tab) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  // Open sections queue their content while the view is built; it is drawn once the view is on the page.
  pending.length = 0;
  const view = tab === "cost" ? costView(page) : suite ? detailView(suite) : resultsView();
  document.getElementById("main").replaceChildren(...view.filter(Boolean));
  fillPending();
  if (focused) document.getElementById(focused)?.focus({ preventScroll: true });
  window.scrollTo(0, y);
  document.getElementById("updated").textContent = footerText(tab);
}
function footerText(tab) {
  if (tab === "cost") {
    const month = shownMonth();
    return month ? `Updated ${cityTime(new Date(month.updated_at))}.` : "";
  }
  const updated = state.runsError ? "Results could not be loaded."
    : state.generated ? `Results last updated ${cityTime(state.generated)}.` : "";
  return [updated, "Scores change after a paid test run."].filter(Boolean).join(" ");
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
      state.generated = index.generated_at ? new Date(index.generated_at) : null;
      loadRuns(index);
    }).catch((err) => { state.runsError = err.message; }).then(render),
    getJson("api/runcosts").then((d) => {
      state.lostCalls = d.lost || {};
      state.runCosts = new Map((d.runs || []).map((r) => [r.run_id, r]));
    })
      .catch((err) => { state.runCosts = new Map(); state.runCostsError = err.message; }).then(render),
    getJson("api/bill").catch((err) => ({ error: err.message })).then((d) => { state.bill = d; render(); }),
    getJson("data-files/osworld-list.json").then((d) => { state.osworldList = d; }).catch(() => {}).then(render),
    getJson("api/reviews").then((d) => { state.reviews = d.reviews || null; state.reviewsFailed = !state.reviews; })
      .catch(() => { state.reviewsFailed = true; }).then(render),
    getJson("api/tasks").then((d) => { state.tasks = d.tasks || []; }).catch(() => { state.tasks = []; state.tasksFailed = true; }).then(render),
  ]);
}

main();
