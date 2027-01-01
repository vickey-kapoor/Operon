"use strict";

// The device key is sent in a header only, never in the address or a cookie.
const KEY = "operon-device";
const $ = (id) => document.getElementById(id);
let runId = null;
let question = null;
let timer = null;
let shownShot = "";

// KAN-697: the note is made of parts, so that no press's words hide another's. The next press clears them all.
let press = 0; // the number of the newest press
let text = ""; // ordinary words: a refusal of the newest press, a failed look
let own = null; // the newest press's lost-reply words: they cover only `text`
let late = []; // what older presses have to say, shown after the newest press's words
// `own` and `late` hold { words, start }; start marks a "may have started" warning. The words are made at each draw, to name their task once it is not open.

function draw() {
  const parts = [own ? own.words() : text, ...late.map((entry) => entry.words())];
  $("note").textContent = [...new Set(parts.filter(Boolean))].join(" ");
}

function say(words) {
  text = words;
  draw();
}

function lost(mine, entry) {
  if (mine === press && localStorage.getItem(KEY)) own = entry;
  else late.push(entry);
  draw();
}

function show(id) {
  for (const section of ["pair", "home", "run"]) $(section).hidden = section !== id;
}

async function call(path, body) {
  const headers = {};
  const key = localStorage.getItem(KEY);
  if (key) headers.Authorization = "Bearer " + key;
  const options = { headers, credentials: "omit" };
  if (body !== undefined) {
    options.method = "POST";
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  if (response.ok) return response;
  if (response.status === 401 && path !== "/api/pair") {
    localStorage.removeItem(KEY);
    stopPolling();
    show("pair");
  }
  let detail = "";
  let said = false; // the detail is the server's own words, not a stand-in
  try {
    detail = (await response.json()).detail;
    said = typeof detail === "string" && detail !== "";
  } catch (error) { detail = response.statusText; }
  const refusal = new Error(detail || "Request refused");
  refusal.status = response.status;
  refusal.said = said;
  // KAN-697: the pairing screen shows the server's words first, also when the caller drops the error. Only a
  // "may have started" warning stays after them.
  if (response.status === 401 && path !== "/api/pair") {
    late = [own, ...late].filter((entry) => entry && entry.start);
    own = null;
    say(refusal.message);
  }
  throw refusal;
}

async function json(path, body) { return (await call(path, body)).json(); }

// KAN-678, as in runroom.js: no answer, an unreadable success, or a 5xx without Operon's own words: what was
// sent may have gone through. The page says so and never sends it again by itself.
function noGoodAnswer(error) {
  return !error.status || (error.status >= 500 && !error.said);
}

async function attempt(action) {
  const mine = ++press;
  own = null;
  late = [];
  say("");
  try {
    await action();
  } catch (error) {
    if (mine === press) say(error.message);
    else if (!localStorage.getItem(KEY)) return; // the pairing words stay
    else if (error.late) {
      late.push(error.late); // a refused older button or Start
      draw();
    } else if (!text && !own) say(error.message); // an older read: nothing was sent
  }
}

// KAN-697: a poll is not a press, so it leaves the lost-reply words up.
async function poll() {
  say("");
  await refresh();
}

function stopPolling() {
  clearTimeout(timer);
  timer = null;
}

async function home() {
  stopPolling();
  runId = null;
  show("home");
  await listRuns();
}

// The list only: it changes no section and leaves the open run alone.
async function listRuns() {
  const { runs } = await json("/api/runs");
  $("runs").replaceChildren(...runs.map((run) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = run.intent + " (" + run.state_label + ")";
    button.addEventListener("click", () => attempt(() => open(run.run_id)));
    const item = document.createElement("li");
    item.append(button);
    return item;
  }));
}

async function open(id) {
  stopPolling();
  runId = id;
  question = null;
  shownShot = "";
  $("shot").hidden = true;
  $("steps").replaceChildren();
  $("report").textContent = "";
  $("run-intent").textContent = ""; // KAN-697: the last task's name is not this one's
  show("run");
  draw(); // a slow good Start opens its task without a press
  await refresh();
}

function base() { return "/api/runs/" + encodeURIComponent(runId); }

async function refresh() {
  stopPolling();
  const id = runId;
  if (!id) return;
  try {
    const run = await json(base());
    if (id !== runId) return;
    render(run);
    await picture(run);
    if (id === runId && !run.done && localStorage.getItem(KEY)) timer = setTimeout(poll, 3000);
  } catch (error) {
    // KAN-697: never over a refusal. Older presses' words do not hide that the open task cannot be read.
    if (!text) say(error.message);
    if (id === runId && localStorage.getItem(KEY)) timer = setTimeout(poll, 10000);
  }
}

function render(run) {
  $("run-intent").textContent = run.intent;
  $("run-state").textContent = run.state_label + " (step " + run.step_count + " of " + run.max_steps + ")";
  const note = run.state_note;
  $("state-note").hidden = !note;
  $("state-note-title").textContent = note ? note.title : "";
  $("state-note-text").textContent = note ? note.text : "";
  const waiting = run.waiting;
  $("waiting").hidden = !waiting;
  if (waiting) {
    question = waiting.question || null;
    const gaveUp = waiting.kind === "gave_up";
    $("waiting-reason").textContent = gaveUp ? ["I can't go on.", waiting.reason].filter(Boolean).join("\n")
      : waiting.reason;
    const choices = waiting.choices || [];
    $("waiting-choices").hidden = !choices.length;
    $("waiting-choices").textContent = choices.length ? "Possible answers: " + choices.join(" / ") : "";
    const asked = waiting.kind === "question" || gaveUp;
    $("answer-form").hidden = !asked;
    $("answer").placeholder = gaveUp ? "Or tell Operon what to try" : "Your answer";
    $("end-task").hidden = !gaveUp;
    $("ends-at").hidden = !waiting.until;
    $("ends-at").textContent = waiting.until ? "If nobody helps, this task ends at "
      + new Date(waiting.until).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) + "." : "";
    $("yes-no").hidden = asked || !question;
    $("pc-only").hidden = !waiting.pc_only;
    $("approve").hidden = waiting.pc_only;
  }
  $("controls").hidden = run.done;
  // A note does not answer a give-up: only the box above does, so the second one is not shown.
  $("message-form").hidden = !!waiting && waiting.kind === "gave_up";
  $("pause").hidden = $("message-form").hidden;
  $("steps").replaceChildren(...run.steps.map((step) => {
    const item = document.createElement("li");
    item.value = step.step;
    item.textContent = [step.label, step.ok ? "" : "(failed)", step.answer || step.thought].filter(Boolean).join(" ");
    return item;
  }));
}

// The picture needs the header, so it is fetched and shown from memory.
async function picture(run) {
  const last = [...run.steps].reverse().find((step) => step.screenshot);
  if (!last) return;
  const path = base() + "/steps/" + last.step + "/screenshot";
  if (path === shownShot) return;
  let blob;
  try { blob = await (await call(path)).blob(); } catch (error) { return; }
  if ($("shot").src) URL.revokeObjectURL($("shot").src);
  $("shot").src = URL.createObjectURL(blob);
  $("shot").hidden = false;
  shownShot = path;
}

function on(id, event, action) {
  $(id).addEventListener(event, (happened) => {
    happened.preventDefault();
    attempt(action);
  });
}

// KAN-697: with no good answer the press may have gone through. Say so, look again and never send it again.
// True only after a good answer. The words name their task when it is no longer the open one.
async function act(path, body, maybe) {
  const mine = press;
  const id = runId;
  const intent = $("run-intent").textContent; // empty when pressed before the task loaded
  const name = intent.length > 60 ? intent.slice(0, 60) + "..." : intent;
  try {
    await call(base() + path, body);
  } catch (error) {
    if (!localStorage.getItem(KEY)) {
      if (error.status === 401) throw error;
      return false; // unpaired meanwhile: the pairing words stay
    }
    if (!noGoodAnswer(error)) {
      const about = name ? 'About "' + name + '": ' : "About another task: ";
      error.late = { words: () => (id === runId ? "" : about) + error.message };
      throw error;
    }
    lost(mine, { words: () => {
      const here = id === runId;
      const about = here ? "" : name ? ' about "' + name + '"' : " about another task";
      return "Operon gave no good answer" + about + "; " + maybe
        + ". Check " + (here ? "the" : "that") + " task before you try again.";
    } });
    if (id === runId) await refresh();
    return false;
  }
  await refresh();
  return true;
}

on("pair-form", "submit", async () => {
  const device = await json("/api/pair", { code: $("code").value });
  localStorage.setItem(KEY, device.token);
  $("code").value = "";
  await home();
});
on("start-form", "submit", async () => {
  const task = { intent: $("intent").value, permission_mode: $("ask").checked ? "ask" : "risky" };
  if ($("start-url").value) task.start_url = $("start-url").value;
  const mine = press;
  let run;
  try {
    run = await json("/api/runs", task);
  } catch (error) {
    if (!noGoodAnswer(error)) {
      error.late = { words: () => error.message };
      throw error;
    }
    lost(mine, { start: true, words: () =>
      "Operon didn't answer, and the task may have started. Look for it in the list before you press Start again." });
    await listRuns().catch(() => {}); // a list that cannot be read keeps the message above
    return;
  }
  $("intent").value = "";
  await open(run.run_id);
});
on("back", "click", home);
on("pause", "click", () => act("/pause", {}, "the task may have been paused"));
on("stop", "click", () => act("/stop", {}, "the task may have been stopped"));
on("approve", "click", () => act("/approve", { question }, "your yes may have arrived"));
on("decline", "click", () => act("/decline", { question }, "your no may have arrived"));
on("end-task", "click", () => act("/end", { question }, "the task may have ended"));
on("answer-form", "submit", async () => {
  if (await act("/answer", { question, text: $("answer").value }, "your answer may have arrived")) $("answer").value = "";
});
on("message-form", "submit", async () => {
  if (await act("/message", { note: $("message").value }, "your note may have arrived")) $("message").value = "";
});
on("report-button", "click", async () => {
  const report = await json(base() + "/report");
  $("report").textContent = [report.summary, report.final_message,
    report.cost_usd === null ? "" : "Cost about $" + report.cost_usd].filter(Boolean).join("\n\n");
});

attempt(async () => {
  if (localStorage.getItem(KEY)) await home();
  else show("pair");
});
