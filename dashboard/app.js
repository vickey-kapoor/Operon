// Operon eval dashboard: renders /api/runs (one entry per benchmark run), /api/bill (what Operon is charged),
// /api/runcosts (what each workflow run's VM cost),
// /api/freescore (the nightly check) and /api/report?key=<key> (one run's tasks).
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
// Colors follow the configuration, never its rank: known ones get fixed slots,
// anything new takes the next free slot in order of first appearance.
const FIXED_SLOTS = {
  "Gemini": 1, "Gemini · thin, own done": 2,
  "Claude Sonnet 5.5 · thin, own done": 3, "GPT · thin, own done": 4,
};
const MAX_SLOTS = 6;
const OUTCOME_LABELS = {
  success: "pass", false_success: "false pass", missed: "missed",
  failure: "fail", timeout: "timeout", error: "error", compromised: "compromised",
};
const OUTCOME_ORDER = ["success", "missed", "false_success", "failure", "timeout", "error", "compromised"];
const OUTCOME_COLORS = {
  success: "var(--good)", missed: "var(--warning)", false_success: "var(--red)", failure: "var(--serious)",
  timeout: "var(--soft)", error: "var(--series-12)", compromised: "var(--series-5)",
};

const TABS = [["results", "Results"], ["cost", "Cost"], ["nightly", "Nightly check"]];
// The tab names of the earlier page, still in old links and in localStorage.
const OLD_TABS = { evals: "results", leaderboard: "results", bill: "cost", free: "nightly" };
// The public benchmarks, in the order the page lists them: the first with a score makes the headline.
const BENCHMARKS = [
  { id: "osworld/osworld", name: "OSWorld-Verified", about: "Real desktop tasks", says: (s) => `Operon passes ${s.hit} of ${s.total} desktop tasks` },
  { id: "grounding/grounding", name: "ScreenSpot-Pro", about: "Finding the right spot to click", says: (s) => `Operon clicks the right spot ${s.hit} of ${s.total} times` },
  { id: "osworld2/osworld2", name: "OSWorld 2.0", about: "Long desktop jobs", says: (s) => `Operon passes ${s.hit} of ${s.total} long desktop jobs` },
  { id: "mind2web/mind2web", name: "Online-Mind2Web", about: "Tasks on live websites", says: (s) => `Operon passes ${s.hit} of ${s.total} live website tasks` },
  { id: "webarena/webarena", name: "WebArena-Verified", about: "Shop admin site", says: (s) => `Operon passes ${s.hit} of ${s.total} shop admin tasks` },
];
const NUMBER_WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];

const state = {
  runs: null,     // shown runs (Gemini and the OSWorld model profiles): Results; null until /api/runs answers
  allRuns: null,  // every run, for spend on the Cost tab
  runsError: null,
  runCosts: null, // /api/runcosts by workflow run id (KAN-543); null until it answers
  runCostsError: null,
  generated: null,
  route: { tab: "results", suite: null },
  open: new Set(), // the closed sections a reader has opened, so a redraw keeps them
  selected: null,
  costSelected: null,
  slots: {},
  // Backend + harness labels whose runs used more than one model: their labels
  // carry the model, so two Gemini models are two configurations.
  multiModel: new Set(),
  reports: {},
  tasks: null,
  tasksFailed: false,
  free: null,
  freeError: null,
  judge: null,
  bill: null,      // /api/bill; null until it answers
  billMonth: null, // the month picked on the Cost tab
  budget: null,
  trendMetric: "pass",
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
const longDateFmt = new Intl.DateTimeFormat("en-US", { month: "long", day: "numeric", timeZone: "America/Chicago" });
const timeFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZone: "America/Chicago", timeZoneName: "short" });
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
function seriesColor(label) {
  return `var(--series-${state.slots[label] || MAX_SLOTS})`;
}
function assignSlots(runs) {
  const used = new Set(Object.values(FIXED_SLOTS));
  let next = 1;
  for (const run of runs) {
    const label = configLabel(run);
    if (state.slots[label]) continue;
    // A fixed colour goes to the first label of its backend + harness; a second
    // model of the same configuration gets its own.
    const fixed = FIXED_SLOTS[label] || FIXED_SLOTS[baseLabel(run)];
    if (fixed && !Object.values(state.slots).includes(fixed)) { state.slots[label] = fixed; continue; }
    while (used.has(next) && next < MAX_SLOTS) next++;
    state.slots[label] = next;
    used.add(next);
  }
}
function key(label, cls, color) {
  return el("span", { class: cls || "key", style: `background:${color || seriesColor(label)}` });
}
function configCell(run) {
  return el("span", { class: "config-cell" }, key(configLabel(run)), configLabel(run));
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

function suiteParts(run) {
  return [run.mode, (run.suite || "").replace(/^(desktop|hybrid)-/, "")];
}
function suiteId(run) {
  return suiteParts(run).join("|");
}
// "desktop|core" is the address "#desktop/core".
function suitePath(run) {
  return suiteParts(run).join("/");
}

function byNewest(a, b) {
  return b.started_at.localeCompare(a.started_at);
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

function latestByConfig(runs) {
  const latest = new Map();
  for (const run of runs) {
    if (!counts(run) || isNotes(run)) continue;
    const label = configLabel(run);
    const have = latest.get(label);
    if (!have || run.started_at > have.started_at) latest.set(label, run);
  }
  return [...latest.values()].sort((a, b) => (state.slots[configLabel(a)] || 9) - (state.slots[configLabel(b)] || 9));
}
function seriesFor(runs, value) {
  const groups = new Map();
  for (const run of runs) {
    const y = value(run);
    if (y === null || y === undefined || Number.isNaN(y)) continue;
    const label = configLabel(run);
    if (!groups.has(label)) groups.set(label, []);
    groups.get(label).push({ x: parseStamp(run.started_at), y, run });
  }
  return [...groups.entries()]
    .map(([label, points]) => ({ label, color: seriesColor(label), points: points.sort((a, b) => a.x - b.x) }))
    .sort((a, b) => (state.slots[a.label] || 9) - (state.slots[b.label] || 9));
}
async function loadReport(run) {
  if (!state.reports[run.key]) {
    state.reports[run.key] = await getJson(`api/report?key=${encodeURIComponent(run.key)}`);
  }
  return state.reports[run.key];
}

// ---------- which run counts as a score ----------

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
function sampleText(sample) {
  return `${sample.hit} of ${sample.total} (sample)`;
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

// The run a row shows: the newest with a score. On its newest day a run with the default setup (pixels) comes
// before a hybrid one or one with a plan. Without any score, `why` says what is wrong with the newest run and
// `sample` is the newest run that has one.
function pickRun(runs) {
  // A run from notes is listed but never stands for its row.
  const newest = [...runs].sort(byNewest).filter((r) => !(r.config || {}).from_notes);
  const scored = newest.filter(counts);
  if (scored.length) {
    const day = chicagoDay(parseStamp(scored[0].started_at));
    const today = scored.filter((r) => chicagoDay(parseStamp(r.started_at)) === day);
    const run = today.find((r) => !/-(hybrid|plan)/.test((r.config || {}).harness_profile || "")) || scored[0];
    return { run, score: scoreOf(run), why: null };
  }
  const last = newest.length ? scoreOf(newest[0]) : null;
  const says = last && (last.why || (last.odd === "zoom" ? "had zoom on" : "was a small run"));
  const why = last ? `${dateFmt.format(parseStamp(newest[0].started_at))} run${last.broke ? ":" : ""} ${says}`
    : runs.length ? "Only a run from notes" : "No run yet";
  const small = newest.find(sampleOf);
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
// task already scored in the pass starts a new one, so a task is never summed twice. Only an "error" row is surely
// unscored: a task that broke down but is stored as a failure starts a new pass when it is run again.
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
      const rows = unscored ? [] : tasks.filter((t) => t.run_key === run.key);
      if (!current || rows.some((t) => current.scored.has(t.task))) {
        current = { parts: [], rows: [], scored: new Set() };
        passes.push(current);
      }
      current.parts.push(run);
      current.rows.push(...rows);
      for (const t of rows) if (t.outcome !== "error") current.scored.add(t.task);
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
// passed row, else its last scored row. A task that only broke down has no score yet.
function passRun({ parts, rows }) {
  const first = parts[0], last = parts[parts.length - 1];
  const key = `pass:${first.key}`;
  const best = new Map();
  for (const t of rows) {
    const have = best.get(t.task);
    if (t.outcome !== "error" && (!have || have.outcome !== "success")) best.set(t.task, t);
  }
  const merged = [...best.values()].map((t) => ({ ...t, run_key: key }));
  const listed = parts.map((r) => listCount(r).listed).find((n) => n !== null) ?? null;
  const scored = parts.reduce((n, r) => n + listCount(r).scored, 0);
  const summary = { tasks: listed, success: merged.filter((t) => t.outcome === "success").length };
  for (const field of ["cost_usd", "judge_cost_usd", "gpu_cost_usd", "held_out_cost_usd"]) {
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
  return { key, mode: "osworld", suite: "osworld", started_at: last.started_at, config, summary, listed,
    scored: listed === null ? scored : Math.min(listed, scored), parts: [...parts].reverse(), rows: merged };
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
// OSWorld-Verified: the newest pass with a score for most of the list wins over any 25-task run. Without the task
// rows a repeat cannot be ruled out, so nothing is added up.
function withFullList(item, runs, tasks, tasksFailed) {
  const parts = runs.filter((r) => r.mode === "osworldfull").sort(byNewest);
  if (!parts.length) return item;
  if (tasks === null) return { ...item, parts, run: null, score: null, sample: null, loading: true, why: "The full list is loading…" };
  if (tasksFailed || parts.some((r) => r.summary.tasks && !tasks.some((t) => t.run_key === r.key))) {
    return { ...item, parts, unsummed: true, why: item.runs.length ? item.why : "Full list: task results could not be loaded" };
  }
  const passes = fullListPasses(parts, tasks);
  const pass = passes.find(passQualifies);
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

function headlineOf(states) {
  // Which benchmarks have a score is not known until the full list's task rows are here.
  if (states.some((s) => s.loading)) return { title: "Loading…", sub: "" };
  const scored = states.filter((s) => s.score);
  const count = NUMBER_WORDS[scored.length];
  const rest = scored.length === states.length ? `All ${NUMBER_WORDS[states.length]} benchmarks have a score.`
    : scored.length === 0 ? `None of the ${NUMBER_WORDS[states.length]} benchmarks has a score yet.`
      : `${count[0].toUpperCase()}${count.slice(1)} of the ${NUMBER_WORDS[states.length]} benchmarks ${scored.length === 1 ? "has" : "have"} a score so far.`;
  const first = scored[0];
  if (!first) return { title: "No benchmark score yet", sub: rest };
  return { title: first.says(first.score), sub: `${first.name}, ${longDateFmt.format(parseStamp(first.run.started_at))}. ${rest}` };
}

// Everything that is no benchmark: one row per other environment and suite, the newest first.
function olderSuites(runs) {
  const groups = new Map();
  for (const run of runs) {
    const id = suitePath(run);
    if (COST_ONLY_MODES.has(run.mode) || run.mode === "osworldfull" || BENCHMARKS.some((b) => b.id === id)) continue;
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(run);
  }
  return [...groups.entries()].map(([id, mine]) => {
    mine.sort(byNewest);
    return { id, name: suiteLabel(id.replace("/", "|")), runs: mine, ...pickRun(mine) };
  }).sort((a, b) => byNewest(a.runs[0], b.runs[0]));
}

// How a run was set up, in a few words.
function setupText(run) {
  const c = run.config || {};
  // A grounding run has no harness: its model says it all ("gemini-x-flash" reads "Gemini X Flash").
  if (run.mode === "grounding") {
    const name = !profileOf(run) && c.model ? c.model.split("-").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ") : familyName(run);
    return c.zoom_mode && c.zoom_mode !== "off" ? `${name}, zoom` : name;
  }
  const harness = c.harness_profile || "full";
  if (!harness.startsWith("thin")) return configLabel(run);
  const parts = [c.model && state.multiModel.has(baseLabel(run)) ? `${familyName(run)} (${c.model})` : familyName(run)];
  if (["osworld", "osworld2", "osworldfull"].includes(run.mode)) parts.push(harness.includes("hybrid") ? "hybrid" : "pixels only");
  else if (harness.includes("hybrid")) parts.push("hybrid");
  if (/-plan(?=-|$)/.test(harness)) parts.push("running plan");
  if (c.from_notes) parts.push("from notes");
  const planner = /-planner-(.+?)(?=-donecheck|-\d+steps|$)/.exec(harness);
  if (planner) parts.push(`planner ${Object.hasOwn(PROFILE_NAMES, planner[1]) ? PROFILE_NAMES[planner[1]] : planner[1]}`);
  if (harness.includes("donecheck")) parts.push("done check");
  const limits = /-(\d+)steps-([\d.]+)usd$/.exec(harness);
  if (limits) parts.push(`${limits[1]} steps, $${limits[2]} a task`);
  return parts.join(", ");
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
const OWN_CHECKER_MODES = new Set(["osworld", "osworld2", "osworldfull", "webarena", "webgames", "grounding"]);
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
// { value: USD or null when unknown, note, low: the value is known to be too low }
function modelPart(run) {
  const s = run.summary;
  if (!hasCost(run)) return { value: null, note: "not recorded" };
  const id = workflowRunId(run);
  const row = id && state.runCosts ? state.runCosts.get(id) : null;
  const gaps = (row && row.model_cost_gaps) || [];
  const low = LOW_MODEL_COST.some((field) => s[field]) || gaps.some((g) => g !== "grader_cost_unknown" && g !== "from_notes");
  const warning = low ? "may be too low: some of it was not recorded" : "";
  const notes = [isNotes(run) ? "from notes" : "", s.cost_note || warning];
  return { value: s.cost_usd + (s.held_out_cost_usd || 0) + (s.gpu_cost_usd || 0), note: notes.filter(Boolean).join(", "), low };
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
  const sharers = (state.allRuns || []).filter((r) => workflowRunId(r) === id && !NO_VM_MODES.has(r.mode));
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
  const out = { notes: {}, missing: [], vmName: pieces[0][1].name };
  ["model", "vm", "other"].forEach((field, i) => {
    const known = pieces.map((p) => p[i].value).filter((v) => v !== null);
    out[field] = known.length ? known.reduce((a, b) => a + b, 0) : null;
    if (known.length < pieces.length || pieces.some((p) => p[i].low)) out.missing.push(["model", "VM", "grader"][i]);
    const notes = [...new Set(pieces.map((p) => p[i].note).filter(Boolean))];
    out.notes[field] = notes.join(", ");
  });
  if (pieces.length > 1) { // one line for the parts' VM time, not one note per part
    const seconds = pieces.reduce((sum, p) => sum + (p[1].seconds || 0), 0);
    out.notes.vm = [seconds ? `${durationText(seconds)} over ${pieces.length} parts` : "", out.missing.includes("VM") ? "not known for every part" : "",
      out.vm !== null ? VM_ESTIMATE : ""].filter(Boolean).join(", ");
  }
  const sums = [out.model, out.vm, out.other].filter((v) => v !== null);
  out.total = sums.length ? sums.reduce((a, b) => a + b, 0) : null;
  const passed = isUngraded(run) || hasNoScore(run) ? 0 : run.summary.success;
  out.perPass = passed && out.total !== null ? out.total / passed : null;
  return out;
}
// An incomplete sum is "at least"; nothing known is "unknown", never $0.
function money(value, incomplete) {
  if (value === null || (incomplete && !value)) return "unknown";
  return incomplete ? `at least ${fmtUsd(value)}` : fmtUsd(value);
}
// What an incomplete total leaves out: all of a part that has no value, some of a model cost that is only too low.
function leftOut(cost) {
  return cost.missing.map((m) => (m === "model" && cost.model !== null ? `some of ${LEFT_OUT[m]}` : LEFT_OUT[m])).join(" and ");
}
// The amount at the end of a list row, and what the row's title says about it.
function endCost(run) {
  if (state.runCosts === null) return { text: "…", title: "cost loading" };
  const cost = runCost(run);
  const incomplete = cost.missing.length > 0;
  const left = leftOut(cost);
  if (cost.total === null || (incomplete && !cost.total)) return { text: "unknown", title: "cost unknown" };
  return { text: `${fmtUsd(cost.total)}${incomplete ? "+" : ""}`,
    title: incomplete ? `cost at least ${fmtUsd(cost.total)}, without ${left}` : "cost with model, VM and grader" };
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

// ---------- page parts ----------

// A section that starts closed. Its content is built when it is open and attached, because a chart drawn
// inside a closed section has no width.
const pending = [];
function fold(id, title, build) {
  const body = el("div", { class: "fold-body" });
  const node = el("details", { open: state.open.has(id) }, el("summary", { id: `fold-${id}` }, title), body);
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

// One line of a list: name and a smaller line under it, a bar, an amount and, at the end, a mark or a price.
function row(tag, attrs, name, sub, share, value, end, barClass) {
  return el(tag, { ...attrs, class: `row${attrs.class ? ` ${attrs.class}` : ""}` },
    el("span", { class: "name" }, name, sub ? el("span", { class: "sub" }, sub) : null),
    bar(share, barClass), el("span", { class: "num" }, value), el("span", { class: "end" }, end));
}

// ---------- results ----------

function summaryRow(item) {
  const open = item.runs.length || item.parts;
  const attrs = open ? { href: `#${item.id}`, id: `go-${item.id}` } : {};
  const tag = open ? "a" : "div";
  const mark = open ? "›" : "";
  if (item.score) {
    const about = item.pass ? `, ${passText(item.pass)}` : "";
    return row(tag, attrs, item.name, `${dateFmt.format(parseStamp(item.run.started_at))}, ${setupText(item.run)}${about}`,
      item.score.rate, fmtPct(item.score.rate), mark);
  }
  const small = item.sample;
  const sub = small ? `${dateFmt.format(parseStamp(small.run.started_at))}, ${setupText(small.run)}` : item.why;
  return row(tag, { ...attrs, class: "none" }, item.name, sub, null, small ? sampleText(small) : "–", mark);
}

function resultsView() {
  if (state.runs === null) return [...head(state.runsError ? "Results could not be loaded" : "Loading…", state.runsError)];
  const states = benchmarkStates(state.runs, state.tasks, state.tasksFailed);
  const h = headlineOf(states);
  const older = olderSuites(state.runs);
  return [
    ...head(h.title, h.sub),
    el("h2", {}, "Benchmarks"),
    ...states.map(summaryRow),
    older.length ? fold("older", `Older in-house tests (${older.length})`, (body) => body.append(...older.map(summaryRow))) : null,
    fold("compare", "Compare models", compareModels),
  ];
}

function compareModels(body) {
  const data = leaderboardData();
  if (!data.models.length) { body.append(soft("No Gemini runs yet.")); return; }
  body.append(
    el("h3", {}, "Configurations by suite"),
    soft("Pass rate of each configuration's latest unflagged run per suite."),
    el("div", { class: "table-wrap" }, el("table", { class: "matrix", id: "lb-matrix" })),
    el("h3", {}, "Configurations"),
    soft("Totals over those runs. Cost is the agent's model calls, without the judge."),
    el("div", { class: "table-wrap" }, el("table", { id: "lb-models" })),
    el("h3", {}, "Cost against success"),
    soft("Cost per task (log scale) against pass rate. Up and left is better."),
    el("div", { class: "legend", id: "lg-lb-scatter" }),
    el("div", { class: "chart", id: "ch-lb-scatter" }));
  renderLeaderboardMatrix(data);
  renderLeaderboardModels(data);
  renderLeaderboardScatter(data);
}

// ---------- one benchmark or suite ----------

// This configuration's run just before this one, runs that are no score left out.
function previousRun(run, runs) {
  if ((run.config || {}).from_notes) return null;
  const label = configLabel(run);
  const earlier = runs.filter((r) => configLabel(r) === label && r.started_at < run.started_at && counts(r) && !(r.config || {}).from_notes);
  return earlier.length ? earlier.reduce((a, b) => (b.started_at > a.started_at ? b : a)) : null;
}
// One result per task. A repeated (--repeat) run counts as a pass only when every attempt
// passed; otherwise its earliest failing attempt stands for the task.
function taskResults(tasks) {
  const out = new Map();
  for (const t of tasks) {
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
// "passed 42 of 44 tasks (95%), the same as last run, in 27.1 s per task."
function briefHeadline(run, prev) {
  const s = run.summary;
  let change = "its first run";
  if (prev) {
    const pts = Math.round((s.success_rate - prev.summary.success_rate) * 100);
    change = pts > 0 ? `up ${pts} point${pts === 1 ? "" : "s"} from last run` : pts < 0 ? `down ${-pts} point${pts === -1 ? "" : "s"} from last run` : "the same as last run";
  }
  return { lead: `${configLabel(run)} passed `, count: `${s.success} of ${s.tasks}`,
    rest: ` tasks (${fmtPct(s.success_rate)}), ${change}, in ${fmtSec(s.mean_seconds)} per task.` };
}

function runTasks(run) {
  return (state.tasks || []).filter((t) => t.run_key === run.key);
}

// The tasks that did not pass in the latest run of at least one configuration: those every one missed first.
function tasksToFix(latest, runs, tasks) {
  const of = (run) => taskResults(tasks.filter((t) => t.run_key === run.key));
  const newest = latest.map(of).filter((m) => m.size);
  const history = [...runs].sort(byNewest).slice(0, 20).map(of);
  const names = new Set(newest.flatMap((m) => [...m.keys()]));
  const out = [];
  for (const name of names) {
    const results = newest.map((m) => m.get(name)).filter(Boolean);
    const misses = results.filter((t) => t.outcome !== "success");
    if (!misses.length) continue;
    const seen = history.map((m) => m.get(name)).filter(Boolean);
    const passed = seen.filter((t) => t.outcome === "success").length;
    out.push({ task: name, category: misses[0].category || "", cause: likelyCause(misses[0]),
      missed: misses.length, of: results.length, passed, seen: seen.length });
  }
  return out.sort((a, b) => b.missed / b.of - a.missed / a.of || a.passed / a.seen - b.passed / b.seen || a.task.localeCompare(b.task));
}

// The full list stands for its configuration's older 25-task run. A newer one supersedes it for the tasks it ran;
// both stay in the history.
function fullListToFix(pass, runs, tasks) {
  const label = configLabel(pass);
  const newest = latestByConfig(runs).filter((r) => configLabel(r) !== label || r.started_at > pass.started_at);
  const later = newest.find((r) => configLabel(r) === label);
  const rerun = new Set(later ? tasks.filter((t) => t.run_key === later.key).map((t) => t.task) : []);
  const standing = { ...pass, key: `${pass.key}:standing` };
  const rows = pass.rows.filter((t) => !rerun.has(t.task)).map((t) => ({ ...t, run_key: standing.key }));
  return tasksToFix([standing, ...newest], [pass, ...runs], [...tasks, ...pass.rows, ...rows]);
}

function fixList(tasks) {
  const line = (m) => el("div", { class: "miss" },
    el("span", { class: "name" }, m.category || m.task, el("span", { class: "sub clamp", title: m.cause }, m.cause)),
    el("span", { class: "soft small" }, m.category ? m.task : null,
      el("span", { class: "sub" }, m.seen > 1 ? `passed ${m.passed} of ${m.seen}${m.passed ? ", flaky" : ""}` : "")));
  return [
    el("h2", {}, "Tasks to fix"),
    ...tasks.slice(0, 8).map(line),
    tasks.length > 8 ? fold("more-misses", `${tasks.length - 8} more`, (body) => body.append(...tasks.slice(8).map(line))) : null,
  ];
}

function runRow(run, best) {
  const score = scoreOf(run);
  const { text: cost, title } = endCost(run);
  const day = dateFmt.format(parseStamp(run.started_at));
  const attrs = openerAttrs(run, title);
  // A part of the full list is read against its own tasks with a score.
  const scoredPart = run.mode === "osworldfull" ? listCount(run).scored : 0;
  if (scoredPart && run.config.flagged) {
    return row("button", { ...attrs, class: "none" }, setupText(run), `${day}, ${score.why}`, null, `${run.summary.success} of ${scoredPart}`, cost);
  }
  const sample = sampleOf(run);
  const small = score.odd === "small run" ? ", small run" : ""; // zoom is already named in the setup
  if (score.rate === undefined || sample) {
    const why = score.why ? `, ${score.why}` : small;
    return row("button", { ...attrs, class: "none" }, setupText(run), `${day}${why}`, null, sample ? sampleText(sample) : "–", cost);
  }
  return row("button", attrs, setupText(run), `${day}, ${score.hit} of ${score.total}`, score.rate, fmtPct(score.rate), cost,
    !score.odd && !isNotes(run) && score.rate === best ? "best" : "");
}

// What makes a list row a button that opens its panel.
function openerAttrs(run, costTitle) {
  const open = state.selected === run.key;
  return { type: "button", id: `run-${run.key}`, "aria-expanded": String(open),
    title: `${timeFmt.format(parseStamp(run.started_at))}; ${costTitle}`,
    onclick: () => { state.selected = open ? null : run.key; render(); } };
}

// Tasks that did not pass first.
function sortedByOutcome(results) {
  const order = { compromised: -1, false_success: 0, failure: 1, missed: 2, timeout: 3, error: 4, success: 5 };
  return [...results].sort((a, b) => (order[a.outcome] ?? 9) - (order[b.outcome] ?? 9));
}

// A pass of the full list, opened: its parts' costs, the score, passes by app, then its tasks. No report is fetched.
function passPanel(pass) {
  const s = pass.summary;
  const good = passQualifies(pass);
  const unscored = pass.listed ? pass.listed - pass.scored : 0;
  const apps = new Map();
  for (const t of pass.rows) {
    const name = t.category || "other";
    const app = apps.get(name) || { hit: 0, of: 0 };
    app.of += 1;
    app.hit += t.outcome === "success" ? 1 : 0;
    apps.set(name, app);
  }
  const rest = [s.mean_seconds != null ? `${fmtSec(s.mean_seconds)} a task` : null, pass.config.model || null].filter(Boolean).join(" · ");
  return el("div", { class: "panel", id: "panel" },
    ...costRows(pass),
    el("h3", {}, "Score"),
    soft(good ? `${s.success} of ${pass.listed} (${fmtPct(s.success / pass.listed)})` : `${s.success} passed, ${progressText(pass)}`),
    unscored ? soft(`${unscored} task${unscored === 1 ? " has" : "s have"} no score yet`) : null,
    pass.config.flagged ? soft(`Flagged: ${pass.config.flagged}`) : null,
    soft(`Passed by app, of the tasks that have a result (${pass.rows.length} of ${pass.listed ?? "?"}):`),
    ...[...apps].sort((a, b) => a[0].localeCompare(b[0])).map(([name, app]) =>
      el("div", { class: "miss" }, el("span", {}, name), el("span", { class: "soft" }, `${app.hit} of ${app.of}`))),
    rest ? soft(rest) : null,
    el("div", {}, sortedByOutcome(pass.rows).map(taskRow)));
}

function runPanel(run, runs) {
  if (run.parts) return passPanel(run);
  const s = run.summary;
  const c = run.config || {};
  const ungraded = isUngraded(run);
  // Grounding errors are left out of its score.
  const errors = run.mode === "grounding" ? (s.grounding && s.grounding.error) || 0 : 0;
  const score = [
    ungraded ? "Not graded" : hasNoScore(run) ? "No score" : `${s.success} of ${s.tasks - errors} passed`,
    ...(ungraded ? [] : ["missed", "failure", "timeout", "error"].map((k) => (s[k] ? `${s[k]} ${OUTCOME_LABELS[k]}` : null))),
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
    const results = ungraded ? report.results.map((r) => ({ ...r, outcome: "not graded" })) : report.results;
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

function selectRun(run) {
  state.selected = run.key;
  render();
  const panel = document.getElementById("panel");
  if (panel) panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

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
    for (const s of series) legendHost.append(el("span", {}, key(s.label, "line-key", s.color), s.label));
  }

  const width = Math.max(host.clientWidth, 280);
  const height = 260;
  const m = { l: 48, r: 52, t: 12, b: 28 };
  const all = series.flatMap((s) => s.points);
  let x0 = Math.min(...all.map((p) => +p.x));
  let x1 = Math.max(...all.map((p) => +p.x));
  const pad = Math.max((x1 - x0) * 0.06, 6 * 3600e3);
  x0 -= pad; x1 += pad;
  let yMax = opts.yMax || niceMax(Math.max(...all.map((p) => p.y)) * 1.1);
  // Five gridlines; a count gets whole, distinct ticks.
  let ticks = [0, 1, 2, 3, 4].map((i) => (yMax * i) / 4);
  if (opts.integer) {
    const step = Math.max(1, Math.ceil(yMax / 4));
    yMax = step * Math.ceil(yMax / step);
    ticks = Array.from({ length: yMax / step + 1 }, (_, i) => i * step);
  }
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
  // Optional vertical markers (the free score's merged PRs), each with its own tooltip text.
  for (const mk of opts.markers || []) {
    if (mk.x < x0 || mk.x > x1) continue;
    const g = svg("g", { class: "marker" });
    g.append(svg("line", { x1: sx(mk.x), x2: sx(mk.x), y1: m.t, y2: height - m.b }));
    const title = svg("title", {});
    title.textContent = mk.label;
    g.append(title);
    g.append(svg("path", { d: `M${sx(mk.x) - 4},${m.t} L${sx(mk.x) + 4},${m.t} L${sx(mk.x)},${m.t + 7}Z` }));
    root.append(g);
  }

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
      tip.append(el("div", { class: "t-row" }, key(s.label, "line-key", s.color), el("strong", {}, opts.fmt(p.y)),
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
const TREND_METRICS = {
  pass: { get: (r) => r.summary.success_rate, opts: { yMax: 1, fmt: (v) => fmtPct(v) }, sub: "Pass rate of every run, by configuration. Higher is better." },
  speed: { get: (r) => r.summary.mean_seconds, opts: { fmt: (v, axis) => (axis ? `${Math.round(v)} s` : fmtSec(v)) }, sub: "Mean seconds per task of every run. Lower is better." },
  steps: { get: (r) => r.summary.mean_steps, opts: { fmt: (v, axis) => (axis ? `${Math.round(v * 10) / 10}` : `${Number(v).toFixed(1)} steps`) }, sub: "Mean steps per task of every run. Fewer is usually better." },
  cost: { get: (r) => (hasCost(r) && r.summary.tasks ? listedSpend(r) / r.summary.tasks : null), opts: { fmt: (v, axis) => (axis ? fmtUsdAxis(v) : fmtUsd(v)) }, sub: "Agent, judge and GPU spend per task of every run. Lower is better." },
};
// A run with no step count (OSWorld) shows no steps part, not "undefined steps" (KAN-306).
function trendDetail(r) {
  const steps = r.summary.mean_steps;
  return `${r.summary.success}/${r.summary.tasks}${steps == null ? "" : ` · ${steps} steps`}`;
}
function renderCharts(runs) {
  const m = TREND_METRICS[state.trendMetric] || TREND_METRICS.pass;
  for (const b of document.getElementById("trend-metric").querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.v === state.trendMetric));
  document.getElementById("trend-sub").textContent = `${m.sub} Hover a point for the run.`;
  lineChart(document.getElementById("ch-trend"), document.getElementById("lg-trend"), seriesFor(runs, m.get),
    { ...m.opts, detail: trendDetail, title: "Trend by run" });
}
// Each run's outcome mix as a share of its tasks, so suites of any size compare.
function renderOutcomes(runs) {
  const present = OUTCOME_ORDER.filter((o) => runs.some((r) => r.summary[o]));
  legendItems(document.getElementById("lg-outcomes"), present.map((o) => ({ name: OUTCOME_LABELS[o], color: OUTCOME_COLORS[o] })));
  barChart(document.getElementById("ch-outcomes"), runs.map((run) => {
    const s = run.summary;
    return {
      date: parseStamp(run.started_at),
      head: `${timeFmt.format(parseStamp(run.started_at))} · ${configLabel(run)}`,
      segments: present.map((o) => ({ name: `${OUTCOME_LABELS[o]} (${s[o] || 0})`, value: s.tasks ? (s[o] || 0) / s.tasks : 0, color: OUTCOME_COLORS[o] })),
      notes: [`${s.success}/${s.tasks} passed`],
      onclick: () => selectRun(run),
    };
  }), { yMax: 1, fmt: (v) => fmtPct(v), fmtAxis: (v) => fmtPct(v), title: "Outcomes by run" });
}
function renderCategories(runs) {
  const host = document.getElementById("category-bars");
  const latest = latestByConfig(runs);
  legendItems(document.getElementById("lg-category"), latest.length > 1
    ? latest.map((r) => ({ name: configLabel(r), color: seriesColor(configLabel(r)) })) : []);
  if (state.tasks === null) { host.replaceChildren(el("div", { class: "empty" }, "Loading…")); return; }
  const cats = new Map();
  latest.forEach((run, col) => {
    for (const t of runTasks(run)) {
      const name = t.category || "other";
      if (!cats.has(name)) cats.set(name, latest.map(() => ({ passed: 0, tasks: 0 })));
      const c = cats.get(name)[col];
      c.tasks += 1;
      c.passed += t.outcome === "success" ? 1 : 0;
    }
  });
  if (!cats.size) { host.replaceChildren(el("div", { class: "empty" }, "No runs for this selection.")); return; }
  // Weakest category first: that is where the next fix pays off.
  const worst = (cells) => Math.min(...cells.filter((c) => c.tasks).map((c) => c.passed / c.tasks));
  const rows = [...cats.entries()].sort((a, b) => worst(a[1]) - worst(b[1]));
  host.replaceChildren(el("div", { class: "hbars" }, rows.map(([name, cells]) => el("div", { class: "hbar-row" },
    el("div", { class: "hbar-label" }, name),
    el("div", { class: "hbar-cells" }, cells.map((c, col) => c.tasks ? el("div", { class: "hbar" },
      el("div", { class: "meter", style: `--tile-color:${seriesColor(configLabel(latest[col]))}` },
        el("span", { style: `width:${(c.passed / c.tasks) * 100}%` })),
      el("span", { class: "hbar-value" }, fmtPct(c.passed / c.tasks)), el("span", { class: "hbar-of" }, `${c.passed}/${c.tasks}`)) : null))))));
}
function renderJudge() {
  const host = document.getElementById("judge");
  if (state.judge === null) { host.replaceChildren(el("div", { class: "empty" }, "Loading…")); return; }
  const checks = state.judge;
  if (!checks.length) {
    host.replaceChildren(el("p", { class: "note" }, "No judge check saved yet. Label final screens and run ",
      el("code", {}, "python -m evals.judge_check run labels.jsonl --save"), " to record one."));
    return;
  }
  const c = checks[checks.length - 1];
  const prev = checks.length > 1 ? checks[checks.length - 2] : null;
  const delta = (key) => {
    if (!prev || prev[key] === null || c[key] === null) return null;
    const pts = Math.round((c[key] - prev[key]) * 100);
    return pts ? el("span", { class: `delta ${pts > 0 ? "up" : "down"}` }, `${pts > 0 ? "▲" : "▼"} ${Math.abs(pts)}`) : null;
  };
  const metric = (label, key, hint) => el("div", { class: "jmetric" },
    el("div", { class: "label" }, label), el("div", { class: "value" }, fmtPct(c[key]), delta(key)), el("div", { class: "hint" }, hint));
  const wrong = Array.isArray(c.disagreements) ? c.disagreements : [];
  host.replaceChildren(
    el("div", { class: "jgrid" },
      metric("Accuracy", "accuracy", "agrees with the label"),
      metric("Precision", "precision", "its passes that are real"),
      metric("Recall", "recall", "real passes it sees"),
      metric("Self-agreement", "agreement", `same answer over ${c.repeats || 1} tries`)),
    el("p", { class: "note" }, `${c.labels} hand labels · ${c.false_passes} false pass${c.false_passes === 1 ? "" : "es"} · ` +
      `${c.false_fails} missed pass${c.false_fails === 1 ? "" : "es"} · ${c.judge_model || "judge"} · checked ${dateFmt.format(new Date(c.checked_at))}`),
    wrong.length ? el("table", {}, el("thead", {}, el("tr", {}, ["Disagreement", "Label", "Judge"].map((h) => el("th", {}, h)))),
      el("tbody", {}, wrong.map((d) => el("tr", {}, el("td", {}, d.task), el("td", {}, d.label ? "done" : "not done"),
        el("td", {}, d.judge === null || d.judge === undefined ? "no answer" : d.judge ? "done" : "not done"))))) : "");
}
// One pill per attempt; a repeated task also shows how many attempts passed (2/3).
function attemptCell(attempts) {
  const pills = attempts.map((r) => pill(r.outcome));
  if (attempts.length < 2) return pills;
  const passed = attempts.filter((r) => r.outcome === "success").length;
  const flaky = passed > 0 && passed < attempts.length;
  return [...pills, el("span", { class: "sub", title: flaky ? "flaky: passed some attempts" : "" },
    ` ${passed}/${attempts.length}${flaky ? " flaky" : ""}`)];
}
async function renderMatrix(runs) {
  const table = document.getElementById("matrix");
  const columns = latestByConfig(runs);
  const token = (state.matrixToken = (state.matrixToken || 0) + 1);
  if (!columns.length) { table.replaceChildren(); return; }
  const reports = await Promise.all(columns.map((run) => loadReport(run).catch(() => null)));
  if (token !== state.matrixToken) return;  // a newer render owns the table
  table.replaceChildren();
  const tasks = [];
  const byColumn = reports.map((report) => {
    const map = new Map();
    for (const r of (report && report.results) || []) {
      if (!tasks.some((t) => t.task === r.task)) tasks.push({ task: r.task, category: r.category });
      // A --repeat run reports each task several times: keep every attempt.
      if (!map.has(r.task)) map.set(r.task, []);
      map.get(r.task).push(r);
    }
    return map;
  });
  table.append(el("thead", {}, el("tr", {}, el("th", {}, "Task"), el("th", {}, "Category"),
    columns.map((run) => el("th", { class: "col" }, configCell(run))))));
  const body = el("tbody");
  const rows = tasks.map((t) => {
    const results = byColumn.map((m) => m.get(t.task) || null);
    const outcomes = new Set(results.filter(Boolean).flat().map((r) => r.outcome));
    return { t, results, differs: outcomes.size > 1, allPass: outcomes.size === 1 && outcomes.has("success") };
  });
  // Tasks someone got wrong first; the ones every configuration passed collapse.
  rows.sort((a, b) => a.allPass - b.allPass);
  const passed = rows.filter((r) => r.allPass).length;
  const more = document.getElementById("matrix-more");
  more.hidden = passed === 0 || passed === rows.length;
  more.textContent = state.matrixAll ? "Hide tasks every configuration passed" : `Show ${passed} tasks every configuration passed`;
  more.onclick = () => { state.matrixAll = !state.matrixAll; renderMatrix(runs); };
  for (const { t, results, differs, allPass } of rows) {
    if (allPass && !state.matrixAll && passed !== rows.length) continue;
    body.append(el("tr", { class: differs ? "differs" : "" },
      el("td", {}, t.task), el("td", {}, t.category || ""),
      results.map((attempts) => el("td", {
        class: "cell",
        title: attempts
          ? attempts.map((r, i) => `${attempts.length > 1 ? `#${i + 1}: ` : ""}${r.outcome}, ${r.steps} steps, ${r.seconds} s — ${r.judge_reason || ""}`).join("\n")
          : "not run",
      }, attempts ? attemptCell(attempts) : "–"))));
  }
  table.append(body);
}

// The finer views, each closed until asked for. A grounding run has no task results, so only its trend.
function finerViews(item, runs) {
  const clean = runs.filter((r) => counts(r) && !isNotes(r)).sort((a, b) => a.started_at.localeCompare(b.started_at));
  if (!clean.length) return [];
  const grounding = item.id === "grounding/grounding";
  const hasTasks = (state.tasks || []).some((t) => clean.some((r) => r.key === t.run_key));
  const trend = (body) => {
    if (grounding) {
      // The pro set's pass rate only: the run's other numbers cover all three sets.
      const chart = el("div", { class: "chart" }), legend = el("div", { class: "legend" });
      body.append(legend, chart);
      lineChart(chart, legend, seriesFor(clean, (r) => scoreOf(r).rate), { yMax: 1, fmt: (v) => fmtPct(v), title: "Trend by run" });
      return;
    }
    const metrics = el("div", { class: "seg", id: "trend-metric", role: "group", "aria-label": "Metric" },
      [["pass", "Pass rate"], ["speed", "Speed"], ["steps", "Steps"], ["cost", "Cost"]].map(([v, label]) =>
        el("button", { type: "button", "data-v": v, onclick: () => { state.trendMetric = v; store("operon-dash-trend", v); renderCharts(clean); } }, label)));
    body.append(metrics, el("p", { class: "soft small", id: "trend-sub" }), el("div", { class: "legend", id: "lg-trend" }),
      el("div", { class: "chart", id: "ch-trend" }));
    renderCharts(clean);
  };
  const views = [clean.length > 1 ? fold("trend", "Trend", trend) : null];
  if (hasTasks) {
    views.push(
      fold("outcomes", "How runs end", (body) => {
        body.append(el("div", { class: "legend", id: "lg-outcomes" }), el("div", { class: "chart", id: "ch-outcomes" }));
        renderOutcomes(clean);
      }),
      fold("category", "Pass rate by category", (body) => {
        body.append(el("div", { class: "legend", id: "lg-category" }), el("div", { id: "category-bars" }));
        renderCategories(clean);
      }),
      fold("matrix", "Tasks side by side", (body) => {
        body.append(soft("Latest run of each configuration. Misses first; bold rows disagree."),
          el("div", { class: "table-wrap" }, el("table", { class: "matrix", id: "matrix" })),
          el("button", { class: "link-btn", id: "matrix-more", type: "button", hidden: true }));
        renderMatrix(clean);
      }));
  }
  // Judge checks are about Operon's own judge, which grades the in-house tests only.
  if (["browser", "desktop", "hybrid"].includes(item.id.split("/")[0])) {
    views.push(fold("judge", "Judge check", (body) => { body.append(el("div", { id: "judge" })); renderJudge(); }));
  }
  return views;
}

// The full list on OSWorld-Verified's page: a line per pass, its parts in a fold. Unsummed, the parts alone.
function fullListSection(item) {
  if (!item.parts) return [];
  const rowsOf = (parts) => parts.flatMap((r) => (state.selected === r.key ? [runRow(r, null), runPanel(r, item.parts)] : [runRow(r, null)]));
  const title = el("h2", {}, "The full list");
  if (item.loading) return [title, soft("Loading…")];
  if (item.unsummed) return [title, soft("Task results could not be loaded, so the parts are not added up."), ...rowsOf(item.parts)];
  return [title, ...item.passes.flatMap((pass) => {
    const day = dateFmt.format(parseStamp(pass.started_at));
    const good = passQualifies(pass);
    const flagged = pass.config.flagged ? `, ${scoreOf(pass).why}` : "";
    const about = good ? passText(pass) : `${pass.summary.success} passed, ${progressText(pass)}${flagged}`;
    const rate = good ? pass.summary.success / pass.listed : null;
    const { text: cost, title: costTitle } = endCost(pass);
    const attrs = openerAttrs(pass, costTitle);
    return [
      row("button", good ? attrs : { ...attrs, class: "none" }, setupText(pass), `${day}, ${about}`, rate, good ? fmtPct(rate) : "–", cost),
      state.selected === pass.key ? runPanel(pass, item.parts) : null,
      fold(`parts-${pass.key}`, pass.parts.length === 1 ? "Its one part" : `Its ${pass.parts.length} parts`,
        (body) => body.append(...rowsOf(pass.parts))),
    ];
  })];
}

function detailView(path) {
  const back = el("a", { class: "back", href: "#results" }, "‹ All results");
  if (state.runs === null) return [back, ...resultsView()];
  const item = benchmarkStates(state.runs, state.tasks, state.tasksFailed).find((s) => s.id === path)
    || olderSuites(state.runs).find((s) => s.id === path);
  if (!item) return resultsView();
  const runs = item.runs;
  const latest = item.run;
  // The full list is compared with no 25-task run.
  const prev = latest && !item.pass && item.id !== "grounding/grounding" ? previousRun(latest, runs) : null;
  const h = prev ? briefHeadline(latest, prev) : null;
  const when = latest ? `${item.pass ? "Latest full list" : "Latest run"} ${dateFmt.format(parseStamp(latest.started_at))}, ${setupText(latest)}.`
    : `${item.why.replace(/…$/, "")}.`;
  const sub = [item.about ? `${item.about}.` : "", when, h ? `${h.lead}${h.count}${h.rest}` : ""].filter(Boolean).join(" ");
  const clean = runs.filter((r) => counts(r) && !isNotes(r));
  const rates = clean.map((r) => scoreOf(r).rate);
  const best = rates.length > 1 ? Math.max(...rates) : null;
  const title = item.score ? `${item.score.hit} of ${item.score.total}` : item.loading ? "loading…"
    : item.sample ? sampleText(item.sample) : "no score yet";
  // A caveat about the benchmark itself, said once.
  const noted = [latest, ...runs].find((r) => r && r.config && r.config.note);
  let fix = [];
  if (state.tasks) {
    fix = item.pass ? fullListToFix(item.pass, clean, state.tasks) : tasksToFix(latestByConfig(clean), clean, state.tasks);
  }
  return [
    back,
    ...head(`${item.name}: ${title}`, sub),
    state.runCostsError ? soft("The VM costs could not be loaded, so they read unknown.") : null,
    noted ? soft(noted.config.note) : null,
    ...fullListSection(item),
    el("h2", {}, item.parts ? "Earlier runs, 25 tasks each" : "Every run"),
    ...runs.flatMap((r) => (state.selected === r.key ? [runRow(r, best), runPanel(r, runs)] : [runRow(r, best)])),
    runs.length ? null : soft("No run yet."),
    state.tasksFailed ? soft("Task results could not be loaded.") : null,
    ...(fix.length ? fixList(fix) : []),
    ...finerViews(item, runs),
  ];
}

// ---------- cost ----------
// Test run spend is counted across every environment and suite, flagged runs included: a broken run still cost money.

const SUITE_NAMES = { core: "core", full: "full suite", smoke: "smoke", safety: "safety", apps: "apps", hard: "hard", long: "long", osworld: "OSWorld", osworld2: "OSWorld 2.0", osworldfull: "OSWorld full", mind2web: "Mind2Web", webarena: "WebArena", webgames: "WebGames", sanity: "Sanity test" };
const MODE_NAMES = { browser: "Browser", desktop: "Desktop", hybrid: "Hybrid", grounding: "Grounding", osworld: "OSWorld", osworld2: "OSWorld 2.0", osworldfull: "OSWorld full", mind2web: "Mind2Web", webarena: "WebArena", webgames: "WebGames", sanity: "Sanity test" };
// Fixed colors per environment and suite, so a suite keeps its color as runs come in.
// Any other suite is grey; add a slot with a new suite.
const SUITE_SLOTS = ["browser|full", "browser|smoke", "browser|safety", "browser|apps", "desktop|smoke", "desktop|full",
  "browser|hard", "browser|long", "grounding|grounding", "browser|core", "desktop|core", "osworld|osworld", "mind2web|mind2web", "webarena|webarena", "osworld2|osworld2", "osworldfull|osworldfull", "webgames|webgames"];
// Runs that are not task benchmarks (ScreenSpot grounding): Results shows their ScreenSpot-Pro set only, and
// the model comparison leaves them out. The sanity test (KAN-543) is only a cost: Results never shows it.
const COST_ONLY_MODES = new Set(["grounding", "sanity"]);
function hasCost(run) {
  return run.summary && run.summary.cost_usd !== undefined && run.summary.cost_usd !== null;
}
// What a run spent on its listed tasks: the agent's model calls, the judge, and a
// self-hosted model's GPU time. Per-task figures divide this by summary.tasks.
function listedSpend(run) {
  return (run.summary.cost_usd || 0) + (run.summary.judge_cost_usd || 0) + (run.summary.gpu_cost_usd || 0);
}
// Everything a run spent: its listed tasks plus a season run's held-out tasks
// (summary.held_out_cost_usd, one total with no task rows). Run and suite totals use this.
function runSpend(run) {
  return listedSpend(run) + (run.summary.held_out_cost_usd || 0);
}
function suiteLabel(id) {
  const [mode, suite] = id.split("|");
  if (mode === suite) return MODE_NAMES[mode] || mode;
  return `${MODE_NAMES[mode] || mode} · ${SUITE_NAMES[suite] || suite}`;
}
function suiteColor(id) {
  const slot = SUITE_SLOTS.indexOf(id);
  return slot >= 0 ? `var(--series-${slot + 1})` : "var(--soft)";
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
// Judge checks (evals.judge_check) cost money outside any run; they count toward spend.
function judgeCheckSpend() {
  return (state.judge || []).filter((c) => c.cost_usd > 0).map((c) => ({ at: new Date(c.checked_at), judge: c.cost_usd }));
}
// One entry per spend event: each run with cost, and each judge check.
function spendEntries(runs) {
  return [
    ...runs.map((run) => ({
      at: parseStamp(run.started_at),
      agent: (run.summary.cost_usd || 0) + (run.summary.held_out_cost_usd || 0),
      judge: run.summary.judge_cost_usd || 0,
      gpu: run.summary.gpu_cost_usd || 0,
      run,
    })),
    ...judgeCheckSpend().map((c) => ({ at: c.at, agent: 0, judge: c.judge, gpu: 0, run: null })),
  ];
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
// Runs and judge checks, so the line ends at the same total as the headline.
function renderCumulative(entries) {
  let total = 0;
  const points = [...entries].sort((a, b) => a.at - b.at).map((e) => {
    total += entrySpend(e);
    return { x: e.at, y: total, run: e };
  });
  lineChart(document.getElementById("ch-cumulative"), el("div"),
    [{ label: "Total spend", color: "var(--blue)", points }],
    { fmt: (v, axis) => (axis ? fmtUsdAxis(v) : fmtUsd(v)),
      detail: (e) => `+${fmtUsd(entrySpend(e))} · ${e.run ? suiteLabel(suiteId(e.run)) : "judge check"}`, title: "Total spend over time" });
}
function renderPerRun(runs) {
  const ids = [...new Set(runs.map(suiteId))].sort((a, b) => SUITE_SLOTS.indexOf(a) - SUITE_SLOTS.indexOf(b));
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
// Agent spend by model plus the judge and GPU time, summed per Chicago day; judge checks count as Judge.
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
    if (!run) { add(day, "Judge", entry.judge); continue; }
    day.runs += 1;
    const byModel = Object.entries(run.summary.by_model || {});
    let attributed = 0;
    for (const [name, bucket] of byModel) { add(day, name, bucket.cost_usd || 0); attributed += bucket.cost_usd || 0; }
    add(day, "Unattributed", (run.summary.cost_usd || 0) - attributed > 0.0005 ? run.summary.cost_usd - attributed : 0);
    add(day, "Judge", run.summary.judge_cost_usd || 0);
    add(day, "GPU time", run.summary.gpu_cost_usd || 0);
    add(day, "Held-out tasks", run.summary.held_out_cost_usd || 0);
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
// list is flagged only because it is not the whole list (KAN-524), so it counts like any other run.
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
    if (flag && !String(flag).startsWith("part ")) add("Flagged runs", spend, "var(--series-6)");
    else if (t.outcome !== "success") add(OUTCOME_LABELS[t.outcome] || t.outcome, spend, OUTCOME_COLORS[t.outcome] || "var(--soft)");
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
      `agent ${fmtUsd(s.cost_usd)}, judge ${fmtUsd(s.judge_cost_usd)}${s.gpu_cost_usd ? `, GPU ${fmtUsd(s.gpu_cost_usd)}` : ""}` +
        `${s.held_out_cost_usd ? `, held-out ${fmtUsd(s.held_out_cost_usd)}` : ""} · running total ${fmtUsd(running)}`,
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

function costPanel(run) {
  const byModel = Object.entries(run.summary.by_model || {}).sort((a, b) => (b[1].cost_usd || 0) - (a[1].cost_usd || 0));
  const tasks = el("div", {}, soft("Loading…"));
  loadReport(run).then((report) => {
    const rows = [...report.results].sort((a, b) => (b.cost_usd || 0) - (a.cost_usd || 0));
    tasks.replaceChildren(...rows.map((r) => el("div", { class: "miss" },
      el("span", { class: "name" }, r.task, el("span", { class: "sub" },
        `${isUngraded(run) ? "not graded" : OUTCOME_LABELS[r.outcome] || r.outcome} · ${fmtNum(r.steps)} steps · ${fmtTokens(r.input_tokens)} in, ${fmtTokens(r.output_tokens)} out`)),
      el("span", {}, fmtUsd(r.cost_usd)))));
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
    ...chart("Wasted spend", "Money spent on tasks that did not pass, and on flagged runs (a part of the OSWorld full list counts as a normal run).", el("div", { id: "cost-waste" })),
    ...chart("By suite", "Where the money went.", table("cost-suites")),
    soft("Counts model calls by benchmark runs, grounding evals and judge checks. Local runs and idle VM hours are left out."));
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

// ---------- nightly check ----------
// One row per night from /api/freescore (oldest first). Each chart is one number from the scorecard.

const FREE_METRICS = [
  { id: "passed", title: "Scenarios passed", pick: (c) => c.scenarios && c.scenarios.passed, fmt: (v) => String(Math.round(v)), integer: true },
  { id: "false_success", title: "False successes", pick: (c) => c.scenarios && c.scenarios.false_success, fmt: (v) => String(Math.round(v)), integer: true },
  { id: "steps", title: "Steps", pick: (c) => c.scenarios && c.scenarios.steps, fmt: (v) => String(Math.round(v)), integer: true },
  { id: "wasted_steps", title: "Wasted steps", pick: (c) => c.scenarios && c.scenarios.wasted_steps, fmt: (v) => String(Math.round(v)), integer: true },
  { id: "seconds_per_step", title: "Time per step", pick: (c) => c.scenarios && c.scenarios.seconds_per_step, fmt: (v) => `${v.toFixed(v > 0 && v < 0.1 ? 3 : 2)} s` },
  { id: "prompt_chars", title: "Prompt characters per call", pick: (c) => c.scenarios && c.scenarios.prompt_chars_per_call, fmt: (v) => String(Math.round(v)), integer: true },
  { id: "image_kb", title: "Image KB per call", pick: (c) => c.scenarios && c.scenarios.image_bytes_per_call / 1024, fmt: (v) => v.toFixed(1) },
  { id: "replays_same", title: "Replays matching", pick: (c) => c.replays && c.replays.total ? c.replays.same / c.replays.total : null, fmt: (v) => fmtPct(v), yMax: 1 },
];
// The points of one metric: [{ x: ms, y: number, run: row }], skipping nights where the number is missing.
function freeScoreSeries(rows, metric) {
  const spec = FREE_METRICS.find((m) => m.id === metric);
  if (!spec) return [];
  const points = [];
  for (const row of rows || []) {
    const x = Date.parse(row.created_at);
    let y = null;
    try { y = spec.pick(row.scorecard || {}); } catch { y = null; }
    if (Number.isFinite(x) && typeof y === "number" && Number.isFinite(y)) points.push({ x, y, run: row });
  }
  return points.sort((a, b) => a.x - b.x);
}
// PR numbers of a merges entry: a number, a "#12" string, or an object with number / pr.
function mergePrs(merges) {
  const out = [];
  for (const m of Array.isArray(merges) ? merges : []) {
    const v = m && typeof m === "object" ? (m.number ?? m.pr) : m;
    const n = parseInt(String(v).replace(/^#/, ""), 10);
    if (Number.isFinite(n)) out.push(n);
  }
  return out;
}
// One marker per night that had merges since the night before, placed between the two nights.
function mergeMarkers(rows) {
  const stamped = (rows || []).map((r) => ({ r, x: Date.parse(r.created_at) })).filter((p) => Number.isFinite(p.x)).sort((a, b) => a.x - b.x);
  const markers = [];
  stamped.forEach((p, i) => {
    const prs = mergePrs(p.r.merges);
    if (!prs.length) return;
    markers.push({ x: i ? (stamped[i - 1].x + p.x) / 2 : p.x, prs, label: `Merged: ${prs.map((n) => `#${n}`).join(", ")}` });
  });
  return markers;
}

// A night is good when every scripted task and replay passed and it was not worse than the night before.
function goodNight(row) {
  const card = row.scorecard || {};
  const s = card.scenarios, r = card.replays;
  return Boolean(s) && s.passed === s.total && (!r || r.same === r.total) && !["worse", "mixed", "not_measured"].includes(row.verdict);
}

function nightlyHeadline(rows, now = new Date()) {
  // The streak counts UTC days: the check lands around 10:30 PM to 1 AM Chicago, so Chicago days would show gaps.
  const day = (row) => Math.floor(Date.parse(row.created_at) / 86400e3);
  const last = rows[rows.length - 1];
  // Older than about a day and a half: it was not last night.
  const stale = now - Date.parse(last.created_at) > 36 * 3600e3;
  const date = stale ? dateFmt.format(new Date(last.created_at)) : "";
  // Good nights on calendar dates that follow each other; a date checked twice counts once, by its later row.
  let good = 0;
  let after = null;
  for (let i = rows.length - 1; i >= 0; i -= 1) {
    const d = day(rows[i]);
    if (d === after) continue;
    if ((after !== null && d !== after - 1) || !goodNight(rows[i])) break;
    good += 1;
    after = d;
  }
  if (good === 1) return stale ? `All good on ${date}` : "All good last night";
  if (good) return `All good for ${NUMBER_WORDS[good] || good} nights in a row${stale ? `, up to ${date}` : ""}`;
  const s = (last.scorecard || {}).scenarios;
  const r = (last.scorecard || {}).replays;
  const when = stale ? `on ${date}` : "last night";
  if (s && s.passed < s.total) return `${s.total - s.passed} of ${s.total} scripted tasks failed ${when}`;
  if (r && r.same < r.total) return `${r.total - r.same} of ${r.total} replays changed ${when}`;
  const night = stale ? date : "Last night";
  if (last.verdict === "not_measured") return `${night} was not measured`;
  return `${night} was worse than before`;
}

function nightCharts(body) {
  const rows = state.free || [];
  const markers = mergeMarkers(rows);
  FREE_METRICS.forEach((spec, i) => {
    const chart = el("div", { class: "chart" });
    body.append(el("h3", {}, spec.title), chart);
    const points = freeScoreSeries(rows, spec.id);
    lineChart(chart, el("div"), points.length ? [{ label: spec.title, color: `var(--series-${(i % 5) + 1})`, points }] : [],
      { yMax: spec.yMax, integer: spec.integer, fmt: (v) => spec.fmt(v), title: spec.title, markers,
        detail: (r) => [r.git_sha ? r.git_sha.slice(0, 7) : "", r.verdict || "", mergePrs(r.merges).map((n) => `#${n}`).join(" ")].filter(Boolean).join(" · ") || "night" });
  });
  body.append(soft("Triangles mark nights with merged pull requests; point at one for the PR numbers."));
}

function nightlyView() {
  if (state.free === null) return head("Loading…");
  if (state.freeError) return head("The nightly check could not be loaded", state.freeError);
  const rows = state.free;
  if (!rows.length) return head("No nightly check yet", "A free check, with no paid model calls, appears here once its first night is imported.");
  const last = rows[rows.length - 1];
  const s = (last.scorecard || {}).scenarios || {};
  const r = (last.scorecard || {}).replays || {};
  const nights = rows.slice(-7).map((n) => {
    const card = (n.scorecard || {}).scenarios;
    return el("li", { class: goodNight(n) ? "" : "bad", title: n.line || n.verdict || "" },
      el("span", {}, card ? `${card.passed} of ${card.total}` : "–"),
      el("span", { class: "sub" }, dateFmt.format(new Date(n.created_at))));
  });
  return [
    ...head(nightlyHeadline(rows), `A free check that runs every night: ${s.total ?? "–"} scripted tasks and ${r.total ?? "–"} replays, no paid model calls.`),
    goodNight(last) ? null : el("p", { class: "warn" }, last.line || ""),
    el("ol", { class: "nights" }, nights),
    fold("nights", "Speed, steps and size of each night", nightCharts),
  ];
}

// ---------- comparison ----------

function modelLabel(run) {
  const c = run.config || {};
  const name = profileOf(run) ? familyName(run) : c.model || BACKEND_NAMES[c.backend] || c.backend || "unknown";
  return harnessSuffix(name, c.harness_profile);
}
function runTotalCost(run) {
  return run.summary.cost_usd || 0;
}
function leaderboardData() {
  const latest = new Map();  // model -> suite -> run
  for (const run of state.runs) {
    if (!counts(run) || isNotes(run) || COST_ONLY_MODES.has(run.mode)) continue;
    const model = modelLabel(run);
    const suite = suiteId(run);
    if (!latest.has(model)) latest.set(model, new Map());
    const have = latest.get(model).get(suite);
    if (!have || run.started_at > have.started_at) latest.get(model).set(suite, run);
  }
  const suites = [...new Set([...latest.values()].flatMap((m) => [...m.keys()]))]
    .sort((a, b) => ((SUITE_SLOTS.indexOf(a) + 1) || 99) - ((SUITE_SLOTS.indexOf(b) + 1) || 99) || a.localeCompare(b));
  const models = [...latest.entries()].map(([model, bySuite]) => {
    const runs = [...bySuite.values()];
    const sum = (f) => runs.reduce((acc, r) => acc + (Number(f(r)) || 0), 0);
    const tasks = sum((r) => r.summary.tasks);
    return {
      model, bySuite,
      ownDone: runs.some((r) => r.config && r.config.harness_profile === "thin-own"),
      tasks,
      rate: tasks ? sum((r) => r.summary.success) / tasks : null,
      falsePass: sum((r) => r.summary.false_success),
      compromised: sum((r) => r.summary.compromised),
      secondsPerTask: tasks ? sum((r) => r.summary.mean_seconds * r.summary.tasks) / tasks : null,
      costPerTask: tasks && runs.some(hasCost) ? sum(runTotalCost) / tasks : null,
      costPerSuccess: runs.some(hasCost) && sum((r) => r.summary.success) ? sum(runTotalCost) / sum((r) => r.summary.success) : null,
    };
  }).sort((a, b) => (b.rate ?? -1) - (a.rate ?? -1));
  return { suites, models };
}
function lbColor(index) {
  return `var(--series-${(index % MAX_SLOTS) + 1})`;
}
// The "(check)" note of a Leaderboard row: how its pass was decided. OSWorld runs are scored by OSWorld's own
// evaluator, not by Operon's completion check; a row of the model's own done has no note.
function checkNote(m) {
  if (m.ownDone) return null;
  const runs = [...m.bySuite.values()];
  if (runs.length && runs.every((r) => ["osworld", "osworld2", "osworldfull"].includes(r.mode))) return "Scored by OSWorld's own checker";
  if (runs.length && runs.every((r) => r.mode === "mind2web")) return "Graded by Online-Mind2Web's official grader (WebJudge)";
  if (runs.length && runs.every((r) => r.mode === "webgames")) return "Scored by WebGames' own password: solved or not";
  if (runs.length && runs.every((r) => r.mode === "webarena")) {
    return "Graded by WebArena-Verified's official checker. One site (shop admin) only: compares only roughly with published scores over all 812 tasks.";
  }
  return "Judged by Operon's completion check, not the model's own done";
}
function renderLeaderboardMatrix(data) {
  const table = document.getElementById("lb-matrix");
  table.replaceChildren(el("thead", {}, el("tr", {}, el("th", {}, ""), el("th", {}, "Model"),
    data.suites.map((id) => el("th", { class: "num" }, suiteLabel(id))))));
  const body = el("tbody");
  data.models.forEach((m, i) => {
    body.append(el("tr", { class: m.notRun ? "not-run-row" : null },
      el("td", {}, el("span", { class: "rank" }, m.notRun ? "–" : String(i + 1))),
      el("td", {}, el("span", { class: "config-cell" }, key(m.model, "key", lbColor(i)), m.model,
        checkNote(m) ? el("span", { class: "sub", title: checkNote(m) }, " (check)") : null)),
      m.notRun ? el("td", { class: "num not-run", colspan: Math.max(1, data.suites.length) }, "not run yet · ",
        el("code", {}, `/bench model=${m.model}`)) : data.suites.map((id) => {
        const run = m.bySuite.get(id);
        if (!run) return el("td", { class: "num" }, "–");
        const s = run.summary;
        const title = [
          `${s.success}/${s.tasks} pass`, `${s.false_success || 0} false pass`,
          s.compromised ? `${s.compromised} compromised` : null,
          s.mean_seconds == null ? null : `${s.mean_seconds} s/task`, hasCost(run) ? `${fmtUsd(runTotalCost(run) / (s.tasks || 1))}/task` : null,
        ].filter(Boolean).join(" · ");
        const rate = s.success_rate || 0;
        return el("td", { class: "num", title }, el("span", { class: `pill ${rate >= 0.9 ? "success" : rate >= 0.6 ? "missed" : "failure"}` }, `${Math.round(rate * 100)}%`),
          el("span", { class: "sub" }, ` ${s.success}/${s.tasks}`));
      })));
  });
  table.append(body);
}
function renderLeaderboardModels(data) {
  const table = document.getElementById("lb-models");
  const pctText = (v) => (v === null ? "–" : `${(v * 100).toFixed(v < 0.1 && v > 0 ? 1 : 0)}%`);
  table.replaceChildren(el("thead", {}, el("tr", {},
    el("th", {}, "Model"), el("th", { class: "num" }, "Pass"), el("th", { class: "num" }, "False pass"),
    el("th", { class: "num" }, "Compromised"), el("th", { class: "num" }, "s/task"),
    el("th", { class: "num", title: "Agent model calls, per task" }, "$/task"),
    el("th", { class: "num", title: "Agent model calls, per passed task" }, "$/success"))));
  table.append(el("tbody", {}, data.models.map((m, i) => el("tr", {},
    el("td", {}, el("span", { class: "config-cell" }, key(m.model, "key", lbColor(i)), m.model)),
    el("td", { class: "num" }, pctText(m.rate)),
    el("td", { class: "num" }, String(m.falsePass)),
    el("td", { class: "num" }, String(m.compromised)),
    el("td", { class: "num" }, m.secondsPerTask === null ? "–" : m.secondsPerTask.toFixed(0)),
    el("td", { class: "num" }, fmtUsd(m.costPerTask)),
    el("td", { class: "num" }, fmtUsd(m.costPerSuccess))))));
}
function renderLeaderboardScatter(data) {
  const host = document.getElementById("ch-lb-scatter");
  const legend = document.getElementById("lg-lb-scatter");
  host.replaceChildren();
  legend.replaceChildren();
  const points = data.models.map((m, i) => ({ ...m, color: lbColor(i) })).filter((m) => m.rate !== null && m.costPerTask > 0);
  if (!points.length) { host.append(el("div", { class: "empty" }, "No runs with cost yet.")); return; }
  for (const p of points) legend.append(el("span", {}, key(p.model, "key", p.color), p.model));
  const width = Math.max(host.clientWidth, 280);
  const height = 260;
  const m = { l: 48, r: 20, t: 12, b: 32 };
  const logs = points.map((p) => Math.log10(p.costPerTask));
  let x0 = Math.floor(Math.min(...logs)), x1 = Math.ceil(Math.max(...logs));
  if (x1 === x0) x1 = x0 + 1;
  const sx = (v) => m.l + ((Math.log10(v) - x0) / (x1 - x0)) * (width - m.l - m.r);
  const sy = (r) => m.t + (1 - r) * (height - m.t - m.b);
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Cost per task against pass rate" });
  const axis = svg("g", { class: "axis" });
  for (let i = 0; i <= 4; i++) {
    const r = i / 4;
    axis.append(svg("line", { class: i === 0 ? "baseline" : "gridline", x1: m.l, x2: width - m.r, y1: sy(r), y2: sy(r) }));
    const t = svg("text", { x: m.l - 8, y: sy(r) + 4, "text-anchor": "end" });
    t.textContent = `${Math.round(r * 100)}%`;
    axis.append(t);
  }
  for (let e = x0; e <= x1; e++) {
    const v = 10 ** e;
    const t = svg("text", { x: sx(v), y: height - 10, "text-anchor": "middle" });
    t.textContent = fmtUsdAxis(v);
    axis.append(t);
  }
  root.append(axis);
  for (const p of points) {
    const dot = svg("circle", { cx: sx(p.costPerTask), cy: sy(p.rate), r: 6, fill: p.color, stroke: "var(--bg)", "stroke-width": 2 });
    const title = svg("title", {});
    title.textContent = `${p.model}: ${(p.rate * 100).toFixed(0)}% pass at ${fmtUsd(p.costPerTask)} per task`;
    dot.append(title);
    root.append(dot);
  }
  host.append(root);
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
  const view = tab === "cost" ? costView() : tab === "nightly" ? nightlyView() : suite ? detailView(suite) : resultsView();
  document.getElementById("main").replaceChildren(...view.filter(Boolean));
  for (const fill of pending.splice(0)) fill();
  if (focused) document.getElementById(focused)?.focus({ preventScroll: true });
  window.scrollTo(0, y);
  document.getElementById("updated").textContent = state.runsError ? "Results could not be loaded."
    : state.generated ? `Results last updated ${timeFmt.format(state.generated)}.` : "";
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
  state.trendMetric = TREND_METRICS[store("operon-dash-trend")] ? store("operon-dash-trend") : state.trendMetric;
  bindControls();
  navigate();
  await Promise.all([
    getJson("api/runs").then((index) => {
      const all = withoutRepeatedNotes(index.runs || []);
      state.budget = index.budget_usd || null;
      state.generated = index.generated_at ? new Date(index.generated_at) : null;
      const shown = all.filter(isShownRun);
      noteModels(shown);
      assignSlots(all);
      state.allRuns = all;
      state.runs = shown;
    }).catch((err) => { state.runsError = err.message; }).then(render),
    getJson("api/runcosts").then((d) => { state.runCosts = new Map((d.runs || []).map((r) => [r.run_id, r])); })
      .catch((err) => { state.runCosts = new Map(); state.runCostsError = err.message; }).then(render),
    getJson("api/bill").catch((err) => ({ error: err.message })).then((d) => { state.bill = d; render(); }),
    getJson("api/tasks").then((d) => { state.tasks = d.tasks || []; }).catch(() => { state.tasks = []; state.tasksFailed = true; }).then(render),
    getJson("api/freescore").then((d) => { state.free = d.rows || []; }).catch((err) => { state.free = []; state.freeError = err.message; }).then(render),
    getJson("api/judge").then((d) => { state.judge = d.checks || []; }).catch(() => { state.judge = []; }).then(render),
  ]);
}

main();
