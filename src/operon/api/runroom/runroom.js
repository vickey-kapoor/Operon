/* Operon Run room (KAN-389): start a run and watch it from a local page.
 * Plain JavaScript, no build step, no network but this server. Run intents and model text are
 * untrusted: every piece of text goes in with textContent, never as HTML. */
(function () {
  "use strict";

  var KEY_NAME = "operon.apiKey";
  var SETTINGS_NAME = "operon.settings";
  var SAMPLES = [
    "Search Wikipedia for the Eiffel Tower and tell me its height",
    "Find the latest Python release on python.org",
    "Open example.com and read me the page title"
  ];
  var WIDE = "(min-width: 761px)";

  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // For a line a screen reader announces and a timer redraws: writing the same words again would say them again.
  function setText(node, text) {
    if (node.textContent !== text) node.textContent = text;
  }

  // KAN-609: an answer as plain text, without the model's markdown marks. Only for showing it: what is
  // compared, counted or checked for being cut stays raw. It works line by line, in one pass each, and
  // leaves a mark alone whenever it may be part of the words (a pattern, a name, a URL, a sum).
  // answer_text.py is the same in Python, for the phone and the terminal; shared examples test both.
  function shownAnswer(text) {
    var fence = 0;
    return String(text || "").split("\n").map(function (line) {
      var ticks = /^ {0,3}(`{3,})/.exec(line);
      if (fence) {
        if (ticks && ticks[1].length >= fence) fence = 0;
        return line;
      }
      if (ticks) { fence = ticks[1].length; return line; }
      // "# of items" counts something: not a heading.
      return unmarked(line.replace(/^ {0,3}#{1,6}[ \t]+(?=\S)(?![Oo]f\b)/, ""));
    }).join("\n");
  }

  // A step's answer line. A give-up's reason already opens with "Model gave up: ", so it gets no other name.
  function answerLine(s) {
    return (s.gave_up ? "" : "Final answer: ") + shownAnswer(s.answer);
  }

  // One line without its paired *, _ and ` marks.
  function unmarked(line) {
    if (!/[*_`]/.test(line)) return line;
    var n = line.length, i, j, c;
    function mark(ch) { return ch === "*" || ch === "_" || ch === "`"; }
    // Spaces, dashes, and CJK, kana, hangul and fullwidth characters: a mark may start or end beside them.
    function edge(ch) { return /[\s\u2013\u2014\u1100-\u11ff\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]/.test(ch); }
    // opens[i]: a mark at i has nothing before it that makes it part of a word. closes[i]: the same after.
    var opens = [true], closes = [];
    for (i = 1; i <= n; i++) {
      c = line.charAt(i - 1);
      opens[i] = edge(c) || ((mark(c) || "([{\"'\u201c\u2018".indexOf(c) >= 0) && opens[i - 1]);
    }
    closes[n] = true;
    for (i = n - 1; i >= 0; i--) {
      c = line.charAt(i);
      closes[i] = edge(c) || ((mark(c) || ".,;:!?)]}\"'\u201d\u2019\u2026%".indexOf(c) >= 0) && closes[i + 1]);
    }
    // How many letters or digits, and how many spaces, come before each place.
    var words = [0], spaces = [0];
    for (i = 0; i < n; i++) {
      words[i + 1] = words[i] + (/^[\p{L}\p{N}]/u.test(line.substr(i, 2)) ? 1 : 0);
      spaces[i + 1] = spaces[i] + (/\s/.test(line.charAt(i)) ? 1 : 0);
    }
    var runs = [];
    for (i = 0; i < n; i = j) {
      c = line.charAt(i);
      for (j = i + 1; mark(c) && line.charAt(j) === c; j++) { /* to the end of the run */ }
      if (mark(c)) runs.push({ ch: c, at: i, end: j, size: j - i });
    }
    var later = {}; // the next run of backticks of each length
    for (i = runs.length - 1; i >= 0; i--) {
      if (runs[i].ch !== "`") continue;
      runs[i].pair = later[runs[i].size];
      later[runs[i].size] = i;
    }
    var drop = [], open = [], byKind = {};
    function remove(run) { for (var at = run.at; at < run.end; at++) drop[at] = true; }
    for (i = 0; i < runs.length; i++) {
      var run = runs[i];
      if (run.ch === "`") {
        if (run.size > 2 || !opens[run.at] || run.pair === undefined) continue;
        var last = runs[run.pair];
        if (closes[last.end] && words[last.at] > words[run.end]) { remove(run); remove(last); }
        i = run.pair; // what stands between code marks is shown as it is
        continue;
      }
      if (run.size > 3) continue; // "****1234" is not bold
      var before = line.charAt(run.at - 1), after = line.charAt(run.end);
      var quoted = (before === "\"" || before === "'") && before === after;
      var same = byKind[run.ch + run.size] || (byKind[run.ch + run.size] = []);
      if (same.length && closes[run.end] && !/[\s([{\u201c\u2018]/.test(before) && !quoted) {
        var depth = same[same.length - 1], first = open[depth];
        while (open.length > depth) byKind[open.pop().kind].pop(); // marks opened inside stay as they are
        if (words[run.at] > words[first.run.end] && (run.ch !== "_" || spaces[run.at] > spaces[first.run.end])) {
          remove(first.run);
          remove(run);
        }
      } else if (opens[run.at] && after && !/[\s.,;:!?\/)\]}\u201d\u2019]/.test(after) && !quoted) {
        same.push(open.length);
        open.push({ kind: run.ch + run.size, run: run });
      }
    }
    var out = "";
    for (i = 0; i < n; i++) if (!drop[i]) out += line.charAt(i);
    return out;
  }

  // ---- the API key: arrives once in the URL fragment, lives in localStorage, never in a query ----
  function readFragmentKey() {
    var hash = window.location.hash.replace(/^#/, "");
    if (!hash) return;
    var key = new URLSearchParams(hash).get("key");
    if (key) {
      try { localStorage.setItem(KEY_NAME, key); } catch (e) { /* storage blocked: connect panel asks */ }
    }
    history.replaceState(null, "", window.location.pathname + window.location.search);
  }
  function getKey() {
    try { return localStorage.getItem(KEY_NAME) || ""; } catch (e) { return ""; }
  }

  function showConnect(message) {
    closePicker(); // a modal dialog would leave the panel behind it, out of reach
    closeReplay();
    closeLightbox(); // it lies over the panel
    // Already asking: a refused background poll must not take the focus or wipe what is being typed.
    if (!$("connect").hidden) return;
    $("connect").hidden = false;
    $("sidebar").inert = $("work").inert = true;
    document.querySelector(".bar").inert = true;
    connectError(message);
    $("connect-key").focus();
  }

  function connectError(message) {
    var err = $("connect-error");
    err.hidden = !message;
    err.textContent = message || "";
    var field = $("connect-key");
    if (message) {
      field.setAttribute("aria-invalid", "true");
      field.setAttribute("aria-describedby", "connect-error");
    } else {
      field.removeAttribute("aria-invalid");
      field.removeAttribute("aria-describedby");
    }
  }

  function hideConnect() {
    $("connect").hidden = true;
    $("sidebar").inert = $("work").inert = false;
    document.querySelector(".bar").inert = false;
  }

  function ApiError(status, detail, said) {
    this.status = status;
    this.detail = detail;
    this.said = !!said; // the detail is the server's own words, not a stand-in
  }

  // KAN-439: no answer, an unreadable success, or a 5xx without Operon's own words: what was sent may
  // have gone through. The page says so and never sends it again by itself.
  function noGoodAnswer(e) {
    return !(e && e.status) || (e.status >= 500 && !e.said);
  }

  function detailText(body) {
    if (!body) return "";
    var d = body.detail;
    if (typeof d === "string") return d;
    if (Array.isArray(d)) {
      return d.map(function (item) { return item && item.msg ? String(item.msg) : String(item); }).join("; ");
    }
    return "";
  }

  function api(path, opts) {
    opts = opts || {};
    var headers = { "X-API-Key": getKey() };
    var init = { method: opts.method || "GET", headers: headers, cache: "no-store" };
    if (opts.body !== undefined) {
      headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(opts.body);
    }
    return fetch(path, init).then(function (res) {
      if (res.status === 401) {
        showConnect(getKey() ? "That access key is not right. Check it and try again." : "");
        throw new ApiError(401, "Invalid or missing API key");
      }
      var unread = {};
      return res.json().catch(function () { return unread; }).then(function (body) {
        if (!res.ok) {
          var said = detailText(body);
          throw new ApiError(res.status, said || ("Request failed (" + res.status + ")"), said);
        }
        if (body !== unread) return body;
        if (init.method !== "GET") throw new ApiError(0, "");
        return null;
      });
    });
  }

  // ---- settings kept on this computer ----
  function loadSettings() {
    var s = { mode: "", maxSteps: 25, model: "" };
    try {
      var saved = JSON.parse(localStorage.getItem(SETTINGS_NAME) || "{}");
      if (typeof saved.mode === "string" && ["", "ask", "risky", "auto"].indexOf(saved.mode) >= 0) s.mode = saved.mode;
      var n = parseInt(saved.maxSteps, 10);
      if (n >= 1 && n <= 200) s.maxSteps = n;
      if (typeof saved.model === "string") s.model = saved.model;
    } catch (e) { /* defaults */ }
    return s;
  }
  function saveSettings(s) {
    try { localStorage.setItem(SETTINGS_NAME, JSON.stringify(s)); } catch (e) { /* ignore */ }
  }
  var settings = loadSettings();

  // ---- routing ----
  var currentRunId = null;
  var pollTimer = null;
  var runPoll = null;

  function runIdFromPath() {
    var m = /^\/app\/runs\/([^/]+)\/?$/.exec(window.location.pathname);
    return m ? decodeURIComponent(m[1]) : null;
  }

  function navigate(path, replace) {
    if (replace) history.replaceState(null, "", path); else history.pushState(null, "", path);
    route();
  }

  function route() {
    var id = runIdFromPath();
    toggleSettings(false);
    stopRunWork();
    closePicker();
    if (id) showRun(id); else showHome();
    renderSidebarCurrent();
    setSidebar(false); // closes the list where it lies over the page; on a wide screen it stays
  }

  // ---- header ----
  function setPill(text, kind) {
    var pill = $("status-pill");
    pill.hidden = !text;
    setText(pill, text || "");
    pill.className = "pill" + (kind ? " " + kind : "");
  }

  function setHeaderForHome() {
    $("app").classList.add("on-home");
    $("run-title").hidden = true;
    $("step-counter").hidden = true;
    $("run-model").hidden = true;
    $("stop-run").hidden = true;
    setPill("");
  }

  // ---- task list ----
  var recentRuns = [];
  var listRead = false; // only a list that was read can be said to be empty
  var listShown = "";

  // A real cost under half a cent must not read "$0.00" (a paid run would look free).
  function costText(cost) {
    if (typeof cost !== "number") return "cost not recorded";
    if (cost > 0 && cost < 0.005) return "<$0.01";
    return "$" + cost.toFixed(2);
  }

  // KAN-580: the server decides a run's state (run_state.py); the page only words it.
  function stepsText(n) { return n + (n === 1 ? " step" : " steps"); }

  function stateText(run) {
    var n = run.step_count || 0;
    if (run.state === "working") return "Working" + (n > 0 ? " \u00b7 step " + n : "");
    if (run.state === "needs_you") return "Needs you";
    if (run.state === "never_started" && run.over === false) return run.state_label + " \u00b7 you can resume it";
    var parts = [run.state_label, stepsText(n)];
    if ("cost_usd" in run) parts.push(costText(run.cost_usd));
    return parts.join(" \u00b7 ");
  }

  function statusLine(run) {
    var classes = { working: "work-now", finished: "ok", couldnt_finish: "bad", needs_you: "wait" };
    return { text: stateText(run), cls: classes[run.state] || "" };
  }

  // The open run's row follows its own poll, so the list and the page never disagree.
  function syncRow(run) {
    var changed = false;
    recentRuns.forEach(function (row) {
      if (row.run_id !== run.run_id) return;
      ["state", "state_label", "over", "step_count"].forEach(function (key) {
        if (row[key] !== run[key]) { row[key] = run[key]; changed = true; }
      });
    });
    return changed;
  }

  function waitingRuns() {
    return recentRuns.filter(function (r) { return r.state === "needs_you"; });
  }

  // Said on Home, and on the "Tasks" button that stands for the list on a narrow screen.
  function renderWaiting() {
    var waiting = waitingRuns();
    var n = waiting.length;
    $("waiting").hidden = !n;
    $("home").classList.toggle("has-waiting", !!n);
    setText($("waiting-text"), !n ? "" : n === 1 ? "1 task needs you: " + waiting[0].intent : n + " tasks need you");
    $("waiting-count").hidden = !n;
    setText($("waiting-count"), !n ? "" : n + (n === 1 ? " needs you" : " need you"));
  }

  // Redrawn only when something changed; keyboard focus stays on the same task.
  function renderSidebar() {
    renderWaiting();
    var rows = recentRuns.slice(0, 20).map(function (run) {
      var line = statusLine(run);
      return { id: run.run_id, intent: run.intent, text: line.text, cls: line.cls };
    });
    var sig = JSON.stringify([listRead, rows]);
    if (sig !== listShown) {
      listShown = sig;
      drawRows(rows);
    }
    renderSidebarCurrent();
  }

  function drawRows(rows) {
    var box = $("recent");
    var top = box.scrollTop;
    redrawList(box, function (control) {
      if (!rows.length && listRead) box.appendChild(el("p", "empty", "Your tasks will show up here."));
      rows.forEach(function (row) {
        var a = el("a");
        a.href = "/app/runs/" + encodeURIComponent(row.id);
        a.dataset.runId = row.id;
        a.appendChild(el("span", "r-intent", row.intent));
        a.appendChild(el("span", "r-status " + row.cls, row.text));
        a.addEventListener("click", function (ev) {
          if (ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.button !== 0) return;
          ev.preventDefault();
          // Back from Settings to the open task: it is still there, typed words and all.
          if (row.id === currentRunId && $("app").classList.contains("in-settings")) {
            toggleSettings(false);
            setSidebar(false);
            return;
          }
          navigate(a.getAttribute("href"));
        });
        box.appendChild(a);
        control(a, row.id + "|row");
      });
      box.scrollTop = top;
    });
  }

  function renderSidebarCurrent() {
    var links = document.querySelectorAll("#recent a");
    var elsewhere = $("app").classList.contains("in-settings"); // Settings is the page, not a task
    for (var i = 0; i < links.length; i++) {
      if (!elsewhere && links[i].dataset.runId === currentRunId) links[i].setAttribute("aria-current", "page");
      else links[i].removeAttribute("aria-current");
    }
  }

  function refreshRuns() {
    if (!getKey()) return Promise.resolve();
    return api("/app/api/runs?limit=20").then(function (body) {
      recentRuns = (body && body.runs) || [];
      if (body && body.runs) listRead = true;
      if (lastRun && lastRun.run_id === currentRunId) syncRow(lastRun);
      renderSidebar();
    }).catch(function () { /* the next refresh tries again */ });
  }

  // The list is always there on a wide screen. On a narrow one it takes the place of the page.
  function isWide() { return window.matchMedia(WIDE).matches; }

  function setSidebar(open) {
    var wide = isWide();
    var side = $("sidebar");
    var hide = !wide && !open;
    if (hide && !side.hidden && side.contains(document.activeElement)) $("sidebar-toggle").focus();
    side.hidden = hide;
    $("sidebar-toggle").setAttribute("aria-expanded", !wide && open ? "true" : "false");
    setText($("toggle-text"), !wide && open ? "Close" : "Your tasks");
    if (!open) showUnseenCard();
  }

  // Settings is a page in the work area. Home or the run stay as they are underneath, hidden by CSS only.
  var settingsScroll = 0;

  function toggleSettings(open, back) {
    var panel = $("settings-panel");
    var was = !panel.hidden;
    if (!open && !was) return;
    if (open && !isWide()) setSidebar(false); // first: a work area that is not shown cannot be scrolled
    if (open && !was) settingsScroll = $("main").scrollTop;
    panel.hidden = !open;
    $("app").classList.toggle("in-settings", open);
    $("settings-btn").setAttribute("aria-expanded", open ? "true" : "false");
    $("main").scrollTop = open ? 0 : settingsScroll;
    renderSidebarCurrent();
    if (open) {
      loadDefaults();
      $("set-mode").focus();
      return;
    }
    if (back) $(isWide() ? "settings-btn" : "sidebar-toggle").focus(); // on a phone the button went with the list
    showUnseenCard(); // after the old scroll position is back
  }

  // ---- runs a restart interrupted (KAN-558): listed on the home page; one resumes only on a click ----
  var cutOff = { runs: [], resuming: {}, error: "", shown: "", token: 0 };

  // A list rebuilt from scratch keeps the keyboard where it was. `draw` names each control "<item>|<kind>".
  // A control that is gone or turned off hands over to its item's other one, then the next, then the task box.
  function redrawList(box, draw) {
    var focused = document.activeElement;
    var held = null;
    if (focused && box.contains(focused)) held = focused.dataset.focusKey;
    else if (!focused || focused === document.body) held = box.pressedKey; // a button turned off drops the focus
    var at = Math.max((box.focusKeys || []).indexOf(held), 0);
    var made = [];
    box.textContent = "";
    draw(function (node, key) { node.dataset.focusKey = key; made.push(node); });
    box.focusKeys = made.map(function (node) { return node.dataset.focusKey; });
    box.pressedKey = null;
    if (!held) return;
    var item = held.split("|")[0] + "|";
    var next = made.filter(function (node) { return node.dataset.focusKey === held; })
      .concat(made.filter(function (node) { return node.dataset.focusKey.indexOf(item) === 0; }),
        made.slice(at), made.slice(0, at).reverse())
      .filter(function (node) { return !node.disabled; })[0];
    (next || $("task-input")).focus({ preventScroll: true });
  }

  // Called before a pressed button is turned off, so the redraw that follows still knows where the person was.
  function rememberPress(box, button) {
    if (document.activeElement === button) box.pressedKey = button.dataset.focusKey;
  }

  // One POST per click, never repeated here: a lost answer may still have resumed the run.
  function postResume(runId) {
    return api("/app/api/runs/" + encodeURIComponent(runId) + "/resume-interrupted", { method: "POST" });
  }

  function resumeProblem(e) {
    return noGoodAnswer(e)
      ? "Operon gave no good answer; the run may have resumed. Check the run before you try again."
      : e.detail || "Could not resume the run.";
  }

  function refreshInterrupted() {
    if (!getKey()) return Promise.resolve();
    var token = ++cutOff.token;
    return api("/app/api/interrupted").then(function (body) {
      if (token !== cutOff.token) return;
      cutOff.runs = ((body && body.runs) || []).slice(0, 20);
      renderInterrupted();
    }).catch(function () { /* the next refresh tries again */ });
  }

  // Redrawn only when something changed, so a refresh never moves focus or re-enables a button in flight.
  function renderInterrupted() {
    var sig = JSON.stringify([cutOff.runs, Object.keys(cutOff.resuming), cutOff.error]);
    if (sig === cutOff.shown) return;
    cutOff.shown = sig;
    $("interrupted").hidden = !cutOff.runs.length && !cutOff.error;
    $("interrupted-error").textContent = cutOff.error;
    $("interrupted-error").hidden = !cutOff.error;
    var list = $("interrupted-list");
    redrawList(list, function (control) { cutOff.runs.forEach(function (run) {
      var li = el("li", "cut-off-item");
      var a = el("a", "cut-off-intent", run.intent);
      a.href = "/app/runs/" + encodeURIComponent(run.run_id);
      a.addEventListener("click", function (ev) {
        if (ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.button !== 0) return;
        ev.preventDefault();
        navigate(a.getAttribute("href"));
      });
      var n = run.step_count;
      var button = el("button", "btn-approve", "Resume");
      button.type = "button";
      button.disabled = !!cutOff.resuming[run.run_id];
      button.addEventListener("click", function () { resumeFromList(run.run_id, button); });
      li.appendChild(a);
      li.appendChild(el("span", "cut-off-meta", n + (n === 1 ? " step" : " steps") + " done \u00b7 " + run.environment));
      li.appendChild(button);
      list.appendChild(li);
      control(a, run.run_id + "|open");
      control(button, run.run_id + "|resume");
    }); });
  }

  function resumeFromList(runId, button) {
    if (cutOff.resuming[runId]) return;
    cutOff.resuming[runId] = true;
    rememberPress($("interrupted-list"), button);
    button.disabled = true;
    cutOff.error = "";
    renderInterrupted();
    postResume(runId).then(function () {
      delete cutOff.resuming[runId];
      cutOff.token += 1; // a list read before the resume would bring the run back
      cutOff.runs = cutOff.runs.filter(function (r) { return r.run_id !== runId; });
      renderInterrupted();
      refreshRuns();
      if (currentRunId === null) navigate("/app/runs/" + encodeURIComponent(runId));
    }).catch(function (e) {
      delete cutOff.resuming[runId];
      if (!(e && e.status === 401)) cutOff.error = resumeProblem(e);
      renderInterrupted();
      refreshInterrupted();
    });
  }

  // ---- scheduled tasks (KAN-556): listed on the home page ----
  var planned = { list: [], error: "", shown: "", token: 0 };

  function refreshSchedules() {
    if (!getKey()) return Promise.resolve();
    var token = ++planned.token;
    return api("/app/api/schedules").then(function (body) {
      if (token !== planned.token) return;
      planned.list = (body && body.schedules) || [];
      renderSchedules();
    }).catch(function () { /* the next refresh tries again */ });
  }

  function whenText(value) { return String(value).replace("T", " "); }

  function scheduleText(item) {
    var parts = [item.next_at ? "Next: " + whenText(item.next_at) : "Done"];
    if (item.repeat === "weekly") parts.push("every week");
    if (item.model) parts.push("Model: " + modelName(item.model));
    if (item.last_status === "missed") parts.push("Missed " + whenText(item.last_at) + (item.last_error ? " (" + item.last_error + ")" : ""));
    if (item.last_status === "failed") parts.push("Failed: " + (item.last_error || "did not start"));
    return parts.join(" \u00b7 ");
  }

  // Redrawn only when something changed, so a refresh never moves focus.
  function renderSchedules() {
    // The lines too: a model's name can be learned after the list was drawn.
    var sig = JSON.stringify([planned.list, planned.list.map(scheduleText), planned.error]);
    if (sig === planned.shown) return;
    planned.shown = sig;
    $("scheduled").hidden = !planned.list.length && !planned.error;
    $("scheduled-error").textContent = planned.error;
    $("scheduled-error").hidden = !planned.error;
    var list = $("scheduled-list");
    redrawList(list, function (control) { planned.list.forEach(function (item) {
      var li = el("li", "cut-off-item");
      li.appendChild(el("span", "cut-off-intent", item.intent));
      li.appendChild(el("span", "cut-off-meta", scheduleText(item)));
      if (item.last_status === "started" && item.last_run_id) {
        var a = el("a", "cut-off-meta", "Last run");
        a.href = "/app/runs/" + encodeURIComponent(item.last_run_id);
        a.addEventListener("click", function (ev) {
          if (ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.button !== 0) return;
          ev.preventDefault();
          navigate(a.getAttribute("href"));
        });
        li.appendChild(a);
        control(a, item.id + "|last");
      }
      var button = el("button", "btn-text", "Remove");
      button.type = "button";
      button.setAttribute("aria-label", "Remove scheduled task: " + item.intent);
      button.addEventListener("click", function () { removeSchedule(item.id, button); });
      li.appendChild(button);
      list.appendChild(li);
      control(button, item.id + "|remove");
    }); });
  }

  function removeSchedule(id, button) {
    rememberPress($("scheduled-list"), button);
    button.disabled = true;
    planned.error = "";
    api("/app/api/schedules/" + encodeURIComponent(id), { method: "DELETE" }).then(function () {
      refreshSchedules();
    }).catch(function (e) {
      button.disabled = false;
      planned.error = noGoodAnswer(e)
        ? "Operon gave no good answer; the task may have been removed."
        : e.detail || "Could not remove the task.";
      renderSchedules();
      refreshSchedules();
    });
  }

  function sendLabel() { return $("schedule-on").checked ? "Schedule" : "Start"; }

  function initSchedule() {
    $("schedule-on").addEventListener("change", function () {
      $("schedule-note").hidden = true;
      renderOptions();
    });
    $("schedule-at").addEventListener("input", renderOptions);
    $("schedule-weekly").addEventListener("change", renderOptions);
  }

  // With "Schedule" ticked the form saves the task for later and starts nothing now.
  function submitTask(ev) {
    if (!$("schedule-on").checked) { sendTask(ev); return; }
    ev.preventDefault();
    if ($("send").disabled) return;
    scheduleTask($("task-input").value.trim());
  }

  function scheduleTask(intent) {
    var err = $("home-error");
    var problem = "";
    err.hidden = true;
    $("schedule-note").hidden = true;
    if (folderStillComing(err)) return;
    if (!intent) problem = "Type a task first.";
    else if (!$("schedule-at").value) problem = "Pick a date and time.";
    else if (given.files.length || given.folder) problem = "Files and folders cannot be scheduled. Remove them, or untick Run it later.";
    else if ($("review-plan").checked) problem = "A scheduled task cannot show its plan first. Untick one of the two.";
    if (problem) {
      if (intent) setOptions(true); // what is wrong is put right in there
      err.textContent = problem;
      err.hidden = false;
      return;
    }
    var send = $("send");
    send.disabled = true;
    send.textContent = "Scheduling";
    var body = {
      intent: intent, environment: document.querySelector('input[name="env"]:checked').value,
      max_steps: settings.maxSteps, at: $("schedule-at").value,
      repeat: $("schedule-weekly").checked ? "weekly" : "once"
    };
    if (settings.mode) body.permission_mode = settings.mode;
    var model = sentModel(body.environment, true);
    if (model) body.model = model;
    var picked = pickedModel;
    api("/app/api/schedules", { method: "POST", body: body }).then(function (item) {
      send.disabled = false;
      if (pickedModel === picked) pickedModel = "";
      renderOptions();
      if ($("task-input").value.trim() === intent) $("task-input").value = "";
      clearAgain();
      $("schedule-note").textContent = "Scheduled for " + whenText(item.next_at) + ".";
      $("schedule-note").hidden = false;
      refreshSchedules();
    }).catch(function (e) {
      send.disabled = false;
      renderOptions();
      err.textContent = noGoodAnswer(e)
        ? "Operon didn't answer, and the task may be scheduled. Look under Scheduled before you press Schedule again."
        : e.detail || "Could not schedule the task.";
      err.hidden = false;
      refreshSchedules();
    });
  }

  // ---- files or a folder for a task (KAN-397, shown only when the server has the setting on) ----
  var given = { on: false, maxFiles: 10, maxBytes: 0, files: [], folder: null };
  var picker = { listing: null, token: 0 };

  function loadTaskFiles() {
    if (!getKey()) return;
    api("/app/api/task-files").then(function (body) {
      given.on = !!(body && body.on);
      if (body) { given.maxFiles = body.max_files; given.maxBytes = body.max_bytes; }
      if (!given.on) { given.files = []; given.folder = null; }
      renderGiven();
      fillAgainFolder(true);
    }).catch(function () { fillAgainFolder(false); /* the next visit to the home page tries again */ });
  }

  function fileChip(text, remove) {
    var li = el("li", "file-chip");
    li.appendChild(el("span", "file-chip-name", text));
    if (remove) {
      var b = el("button", "chip-remove", "\u00d7");
      b.type = "button";
      b.setAttribute("aria-label", "Remove " + text);
      b.addEventListener("click", remove);
      li.appendChild(b);
    }
    return li;
  }

  function renderGiven() {
    $("task-files").hidden = !given.on;
    var list = $("file-chips");
    list.textContent = "";
    given.files.forEach(function (item) {
      list.appendChild(fileChip(item.file.name, function () {
        given.files = given.files.filter(function (other) { return other !== item; });
        renderGiven();
        $("upload-btn").focus();
      }));
    });
    if (given.folder) {
      list.appendChild(fileChip(given.folder.path, function () {
        given.folder = null;
        renderGiven();
        $("folder-btn").focus();
      }));
    }
    list.hidden = !list.firstChild;
    $("upload-btn").disabled = !!given.folder;
    $("folder-btn").disabled = given.files.length > 0;
    renderOptions();
  }

  function addFiles() {
    var picked = Array.prototype.slice.call($("file-input").files);
    $("file-input").value = "";
    if (!picked.length) return;
    if (given.folder) {
      $("home-error").textContent = "A folder is picked. Remove it to add files.";
      $("home-error").hidden = false;
      return;
    }
    var all = given.files.concat(picked.map(function (file) { return { file: file }; }));
    var bytes = all.reduce(function (sum, item) { return sum + item.file.size; }, 0);
    var problem = "";
    if (all.length > given.maxFiles) problem = "A task takes at most " + given.maxFiles + " files.";
    else if (bytes > given.maxBytes) problem = "The files are over " + Math.floor(given.maxBytes / 1048576) + " MB in total.";
    $("home-error").textContent = problem;
    $("home-error").hidden = !problem;
    if (problem) return;
    given.files = all;
    renderGiven();
  }

  function readFile(item) {
    return new Promise(function (resolve, reject) {
      var reader = new FileReader();
      reader.onerror = function () { reject(reader.error); };
      reader.onload = function () {
        var url = String(reader.result);
        var at = url.indexOf("base64,");
        resolve({ name: item.file.name, data: at < 0 ? "" : url.slice(at + 7) });
      };
      reader.readAsDataURL(item.file);
    });
  }

  // The server says its separator: a backslash can be part of a folder's name.
  function childPath(listing, name) {
    var parent = listing.path, sep = listing.sep;
    return parent.charAt(parent.length - 1) === sep ? parent + name : parent + sep + name;
  }

  function showListing(listing) {
    picker.listing = listing;
    $("folder-path").value = listing.path;
    $("folder-open").hidden = true;
    $("folder-up").disabled = !listing.parent;
    $("folder-use").disabled = !listing.usable;
    var list = $("folder-list");
    list.textContent = "";
    var icon = $("folder-icon").content;
    listing.folders.forEach(function (name) {
      var li = el("li");
      var b = el("button", "folder-item");
      b.type = "button";
      if (icon) b.appendChild(icon.cloneNode(true));
      b.appendChild(el("span", "folder-name", name));
      b.addEventListener("click", function () { openFolder(childPath(listing, name)); });
      li.appendChild(b);
      list.appendChild(li);
    });
    if (!listing.folders.length) list.appendChild(el("li", "folder-empty", "No folders inside this one."));
  }

  function openFolder(path) {
    var token = ++picker.token;
    $("folder-use").disabled = true;
    $("folder-error").hidden = true;
    api("/app/api/folders" + (path ? "?path=" + encodeURIComponent(path) : "")).then(function (listing) {
      if (token !== picker.token) return;
      showListing(listing);
      $("folder-path").focus();
    }).catch(function (e) {
      if (token !== picker.token) return;
      $("folder-error").textContent = (e && e.detail) || "Could not open that folder.";
      $("folder-error").hidden = false;
    });
  }

  function openPicker() {
    picker.listing = null;
    $("folder-list").textContent = "";
    $("folder-path").value = "";
    $("folder-open").hidden = true;
    $("folder-up").disabled = true;
    $("folder-panel").showModal();
    $("folder-path").focus();
    openFolder(given.folder ? given.folder.path : "");
  }

  function closePicker() {
    if (!$("folder-panel").open) return;
    picker.token += 1;
    $("folder-panel").close();
    $("folder-btn").focus();
  }

  // A modal dialog still lets Tab step out to the browser itself: wrap it at both ends.
  function wrapTab(ev) {
    if (ev.key !== "Tab") return;
    var stops = Array.prototype.slice.call(ev.currentTarget.querySelectorAll("input, button:not(:disabled)"))
      .filter(function (node) { return node.getClientRects().length > 0; }); // not a hidden one
    var edge = ev.shiftKey ? stops[0] : stops[stops.length - 1];
    if (document.activeElement !== edge) return;
    ev.preventDefault();
    stops[ev.shiftKey ? stops.length - 1 : 0].focus();
  }

  function initTaskFiles() {
    $("upload-btn").addEventListener("click", function () { $("file-input").click(); });
    $("file-input").addEventListener("change", addFiles);
    $("folder-btn").addEventListener("click", openPicker);
    $("folder-cancel").addEventListener("click", closePicker);
    $("folder-panel").addEventListener("cancel", function (ev) { ev.preventDefault(); closePicker(); }); // Escape
    $("folder-panel").addEventListener("keydown", wrapTab);
    $("folder-form").addEventListener("submit", function (ev) {
      ev.preventDefault();
      openFolder($("folder-path").value.trim());
    });
    // "Use this folder" means the listed one, never a path typed and not yet opened.
    $("folder-path").addEventListener("input", function () {
      var listing = picker.listing;
      $("folder-open").hidden = listing ? $("folder-path").value === listing.path : !$("folder-path").value;
      $("folder-use").disabled = !listing || !listing.usable || $("folder-path").value !== listing.path;
    });
    $("folder-up").addEventListener("click", function () {
      if (picker.listing && picker.listing.parent) openFolder(picker.listing.parent);
    });
    $("folder-use").addEventListener("click", function () {
      if (!picker.listing || !picker.listing.usable) return;
      if (given.files.length) { // they arrived while the picker was open
        $("folder-error").textContent = "Files are attached. Remove them to work in a folder.";
        $("folder-error").hidden = false;
        return;
      }
      given.folder = { path: picker.listing.path };
      renderGiven();
      closePicker();
    });
  }

  var shownRunFiles = "";

  // Rebuilt only when what it names changes: a poll must not reset its scroll or be read out again.
  function renderRunFiles(run) {
    var sig = JSON.stringify([run.files || [], run.work_folder || null]);
    if (sig === shownRunFiles) return;
    shownRunFiles = sig;
    var list = $("run-files");
    list.textContent = "";
    (run.files || []).forEach(function (name) { list.appendChild(fileChip(String(name))); });
    if (run.work_folder) list.appendChild(fileChip("Folder: " + run.work_folder));
    list.hidden = !list.firstChild;
  }

  // ---- what the server does when a task says nothing (KAN-581) ----
  var server = { mode: "", environment: null, models: null, modelChoice: null, token: 0 }; // "" and null: not known, never guessed

  function loadDefaults() {
    if (!getKey()) return;
    var token = ++server.token;
    function known(body) {
      if (token !== server.token) return;
      server.mode = (body && body.permission_mode) || "";
      server.environment = (body && body.desktop) || null;
      server.models = (body && body.models) || null;
      server.modelChoice = (body && body.model_choice) || null;
      renderMode();
    }
    api("/app/api/defaults").then(known).catch(function () { known(null); });
  }

  // What the "Ask me" boxes show. Only a choice the person made is ever sent.
  function renderMode() {
    var shown = settings.mode || server.mode;
    $("mode-select").value = shown;
    $("set-mode").value = shown;
    $("mode-hint").hidden = shown !== "auto";
    $("set-mode-hint").hidden = shown !== "auto";
    setText($("model-line"), modelWords());
    renderModelSettings();
    renderOptions();
    renderAgain();
    renderFollowHint(!!(lastRun && lastRun.done));
  }

  function modelWords() {
    var m = server.models || {};
    var browser = typeof m.browser === "string" ? m.browser : "";
    var desktop = typeof m.desktop === "string" ? m.desktop : "";
    // Where the model can be picked, the "Usual model" box says it: only the other one is said here.
    var picksBrowser = !!choiceFor("browser"), picksDesktop = !!choiceFor("desktop");
    if (picksBrowser && !picksDesktop) return "On a desktop: " + (desktop || "not known");
    if (picksDesktop && !picksBrowser) return "In a browser: " + (browser || "not known");
    if (!browser && !desktop) return "Not known yet";
    if (browser === desktop) return browser;
    return "In a browser: " + (browser || "not known") + "\nOn a desktop: " + (desktop || "not known");
  }

  // ---- which model a task uses (KAN-625) ----
  // "" is nothing picked: the usual model. A pick is for one task, and a follow-up's only for that one.
  var pickedModel = "";
  var followModel = "";

  // The models a task there can be given, or null: not known, or set where Operon is installed.
  function choiceFor(env) {
    var choice = server.modelChoice && server.modelChoice[env];
    return choice && choice.options && choice.options.length ? choice : null;
  }

  function offers(choice, id) { return choice.options.some(function (o) { return o.id === id; }); }

  // A saved model that is not offered there is left out, never sent.
  function usualModel(choice) {
    return settings.model && offers(choice, settings.model) ? settings.model : choice.default;
  }

  function taskModel(env) {
    var choice = choiceFor(env);
    if (!choice) return "";
    return pickedModel && offers(choice, pickedModel) ? pickedModel : usualModel(choice);
  }

  // What a task sends; nothing where no choice is shown. One that starts now names the model shown, the default
  // too, so a server restarted with another default cannot run it on one the person was not shown. One for
  // ``later`` leaves the default out: it follows the default of its day, and never fails because that changed.
  function sentModel(env, later) {
    // Not loaded, or the read failed: what was picked or saved is sent, so the server checks it, never another model.
    if (!server.modelChoice) return pickedModel || settings.model || "";
    var id = taskModel(env);
    return later && id && id === choiceFor(env).default ? "" : id;
  }

  // Every model offered in either environment, once each.
  function allModels() {
    var seen = [], found = [];
    ["browser", "desktop"].forEach(function (env) {
      ((choiceFor(env) || {}).options || []).forEach(function (o) {
        if (seen.indexOf(o.id) < 0) { seen.push(o.id); found.push(o); }
      });
    });
    return found;
  }

  function modelName(id) {
    var found = allModels().filter(function (o) { return o.id === id; })[0];
    return found ? String(found.name) : String(id);
  }

  function priceText(usd) { return "$" + (Math.abs(usd * 100 - Math.round(usd * 100)) < 1e-9 ? usd.toFixed(2) : String(usd)); }

  function modelText(o) {
    var known = typeof o.input_usd === "number" && typeof o.output_usd === "number";
    return o.name + ", " + (known
      ? priceText(o.input_usd) + " in and " + priceText(o.output_usd) + " out per million tokens" : "price not known");
  }

  // Rebuilt only when the choices change: a refresh must not close an open list or move the keyboard.
  function fillSelect(select, items, value) {
    var sig = JSON.stringify(items);
    if (select.itemsShown !== sig) {
      select.itemsShown = sig;
      select.textContent = "";
      items.forEach(function (item) {
        var option = el("option", "", item.text);
        option.value = item.value;
        select.appendChild(option);
      });
      select.value = value;
    } else if (select.value !== value) {
      select.value = value;
    }
  }

  function modelItem(o) { return { value: o.id, text: modelText(o) }; }

  function renderModelOption(env) {
    var choice = choiceFor(env);
    $("model-opt").hidden = !choice;
    if (!choice) return;
    fillSelect($("model-select"), choice.options.map(function (o) {
      var item = modelItem(o);
      if (o.id === choice.default) item.text += ", default";
      return item;
    }), taskModel(env));
  }

  function renderModelSettings() {
    var browser = choiceFor("browser"), desktop = choiceFor("desktop");
    $("set-model-group").hidden = !browser && !desktop;
    $("model-group").hidden = !!(browser && desktop);
    if (!browser && !desktop) return;
    setText($("set-model-hint"), "Used for every new " + (!desktop ? "browser " : !browser ? "desktop " : "")
      + "task on this device.");
    var models = allModels();
    var one = (browser || desktop).default;
    var usual = browser && desktop && browser.default !== desktop.default
      ? "Default (" + modelName(browser.default) + " in a browser, " + modelName(desktop.default) + " on a desktop)"
      : modelText(Object.assign({}, models.filter(function (o) { return o.id === one; })[0],
        { name: "Default (" + modelName(one) + ")" }));
    var gone = !!settings.model && !models.some(function (o) { return o.id === settings.model; });
    fillSelect($("set-model"), [{ value: "", text: usual }].concat(models.map(modelItem)),
      gone ? "" : settings.model);
    $("set-model-gone").hidden = !gone;
    setText($("set-model-gone"), gone ? settings.model + " is no longer offered, so the default is used." : "");
  }

  // Only for an ended task whose own model can no longer be used: else a follow-up keeps that model.
  function followChoice() {
    var run = lastRun;
    return run && run.model && run.model.offered === false ? choiceFor(run.environment) : null;
  }

  function followModelId(choice) {
    return followModel && offers(choice, followModel) ? followModel : usualModel(choice);
  }

  function renderFollowModel(shown) {
    var choice = shown ? followChoice() : null;
    $("follow-model-row").hidden = !choice;
    if (!choice) return;
    setText($("follow-model-note"), lastRun.model.name + " is no longer offered. Pick a model for this follow-up.");
    fillSelect($("follow-model"), choice.options.map(modelItem), followModelId(choice));
  }

  // ---- options of a new task ----
  var optionsShown = ""; // what the Options button says now
  var MODE_WORDS = { risky: "before risky steps", ask: "before every step", auto: "never" };

  function desktopLabel() {
    if (server.environment === null) return "A desktop";
    return server.environment === "live" ? "This PC's desktop" : "A separate desktop, not this PC";
  }

  // What is not on its usual setting, so a closed Options button hides nothing. "Never" is always said.
  function changedOptions() {
    var parts = [];
    function add(text, cls) { parts.push({ text: text, cls: cls || "" }); }
    if (document.querySelector('input[name="env"]:checked').value === "desktop") add("Works in: " + desktopLabel());
    var shown = settings.mode || server.mode;
    if (!shown) add("Ask me: not known yet");
    else if (shown === "auto") add("Ask me: never", "warn");
    else if (shown !== server.mode) add("Ask me: " + MODE_WORDS[shown]);
    var env = document.querySelector('input[name="env"]:checked').value;
    var model = taskModel(env);
    if (model && model !== usualModel(choiceFor(env))) add("Model: " + modelName(model));
    if ($("review-plan").checked) add("Plan first");
    if (given.folder) add("Folder: " + given.folder.path);
    else if (given.files.length) add(given.files.length === 1 ? "1 file" : given.files.length + " files");
    if ($("schedule-on").checked) {
      var at = $("schedule-at").value;
      add(at ? "Runs " + whenText(at) + ($("schedule-weekly").checked ? ", every week" : "") : "Runs later, no time picked");
    }
    return parts;
  }

  function renderOptions() {
    var later = $("schedule-on").checked;
    var at = $("schedule-at").value;
    $("schedule-fields").hidden = !later;
    if (!$("send").disabled) $("send").textContent = sendLabel();
    $("schedule-line").hidden = !later;
    setText($("schedule-line"), !later ? "" : !at ? "Pick a date and time in Options."
      : "This task will run on " + whenText(at) + ($("schedule-weekly").checked ? " and every week after that" : "")
        + ". Operon must be running then.");
    $("desktop-label").textContent = desktopLabel();
    renderModelOption(document.querySelector('input[name="env"]:checked').value);
    // Rebuilt only when the words change: this runs with every refresh, and a press in progress must not be lost.
    var parts = $("options").hidden ? changedOptions() : null;
    var sig = JSON.stringify(parts);
    if (sig === optionsShown) return;
    optionsShown = sig;
    var button = $("options-btn");
    if (!parts) { button.textContent = "Hide options"; return; }
    button.textContent = "";
    button.appendChild(el("span", "", "Options"));
    parts.forEach(function (part) {
      button.appendChild(el("span", "", " \u00b7 "));
      button.appendChild(el("span", part.cls, part.text));
    });
  }

  function setOptions(open) {
    $("options").hidden = !open;
    $("options-btn").setAttribute("aria-expanded", open ? "true" : "false");
    $("home").classList.toggle("options-open", open);
    renderOptions();
  }

  // ---- home ----
  function dropPendingPointer() {
    if (control.clickTimer) { clearTimeout(control.clickTimer); control.clickTimer = null; }
    control.clickAt = null;
    control.clickRunId = null;
    if (control.wheelTimer) { clearTimeout(control.wheelTimer); control.wheelTimer = null; }
    control.wheelDy = 0;
    control.wheelAt = null;
    control.wheelRunId = null;
  }

  function showHome() {
    dropPendingPointer();
    currentRunId = null;
    setHeaderForHome();
    document.title = "Operon Run room";
    $("home").hidden = false;
    $("run").hidden = true;
    pickedModel = "";
    renderOptions();
    $("task-input").focus();
    loadDefaults();
    loadTaskFiles();
    cutOff.error = "";
    renderInterrupted();
    refreshInterrupted();
    planned.error = "";
    $("schedule-note").hidden = true;
    refreshSchedules();
  }

  function sendTask(ev) {
    ev.preventDefault();
    // A start already in flight: a second Ctrl+Enter must not start the same task twice.
    if ($("send").disabled) return;
    var intent = $("task-input").value.trim();
    var err = $("home-error");
    err.hidden = true;
    if (folderStillComing(err)) return;
    if (!intent) {
      err.textContent = "Type a task first.";
      err.hidden = false;
      return;
    }
    var send = $("send");
    send.disabled = true;
    send.textContent = "Starting";
    var env = document.querySelector('input[name="env"]:checked').value;
    var body = { intent: intent, environment: env, max_steps: settings.maxSteps };
    if (settings.mode) body.permission_mode = settings.mode;
    if ($("review-plan").checked) body.review_plan = true;
    var model = sentModel(env);
    if (model) body.model = model;
    var picked = pickedModel;
    var sent = given.files.slice();
    var folder = given.folder;
    function done() {
      send.disabled = false;
      renderOptions(); // the button's words, and what the closed Options button says
    }
    function post(files) {
      if (files.length) body.files = files;
      if (folder) body.work_folder = folder.path;
      api("/app/api/runs", { method: "POST", body: body }).then(function (run) {
        $("review-plan").checked = false;
        if (pickedModel === picked) pickedModel = ""; // one task only; a newer pick stays
        // Keep a draft typed while this request was in flight (KAN-391), and files added meanwhile (KAN-397).
        if ($("task-input").value.trim() === intent) $("task-input").value = "";
        clearAgain();
        given.files = given.files.filter(function (item) { return sent.indexOf(item) < 0; });
        if (given.folder === folder) given.folder = null;
        renderGiven();
        done();
        refreshRuns();
        navigate("/app/runs/" + encodeURIComponent(run.run_id));
      }).catch(function (e) {
        done();
        if (e && e.status === 401) return;
        if (noGoodAnswer(e)) {
          err.textContent = "Operon didn't answer, and the task may have started. Look for it in the list before you press Start again.";
          refreshRuns();
        } else {
          err.textContent = e.detail || "Could not start the task.";
        }
        err.hidden = false;
      });
    }
    // With no files the request goes at once, as before.
    if (!sent.length) { post([]); return; }
    Promise.all(sent.map(readFile)).then(post, function () {
      done();
      err.textContent = "Could not read a file. Remove it and add it again.";
      err.hidden = false;
    });
  }

  var again = null; // what "Run again" filled Home from (KAN-583)

  // A task must not start without the folder "Run again" has not been able to fill in yet.
  function folderStillComing(err) {
    if (!again || again.folder !== "waiting") return false;
    err.textContent = "The folder is still being filled in. Try again in a moment.";
    err.hidden = false;
    return true;
  }

  // ---- run page ----
  var live = { on: true, ws: null, retry: null, objectUrl: null, shotPath: null, shotToken: 0, taken: null,
    frame: null, frameAt: 0, shownFrame: false, stepNo: 0, stepAt: 0 };
  // KAN-582: the step the person picked (its key), and where they last clicked while in control.
  var view = { picked: null, you: null };
  var lastRun = null;

  function stopRunWork() {
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    runPoll = null;
    closeLive();
    // The next run must never show this run's screen as its own.
    clearImage();
    showLiveNote("");
    live.stepNo = 0;
    live.stepAt = 0;
    freeStepLog();
  }

  function showRun(id) {
    if (currentRunId !== id) dropPendingPointer();
    currentRunId = id;
    lastRun = null;
    $("app").classList.remove("on-home");
    $("control-btn").hidden = true;
    $("control-banner").hidden = true;
    control.was = false;
    $("home").hidden = true;
    $("run").hidden = false;
    $("run").classList.remove("expanded");
    $("expand").setAttribute("aria-pressed", "false");
    freeStepLog();
    answered = null;
    composerRunning = false;
    draftHeld = false;
    followModel = "";
    $("message-note").hidden = true;
    $("message-input").value = "";
    $("steps").textContent = "";
    clearFinish();
    renderRunFiles({});
    $("run-title").hidden = true;
    $("step-counter").hidden = true;
    $("run-model").hidden = true;
    $("stop-run").hidden = true;
    $("spinner").hidden = true;
    $("working-row").hidden = true;
    $("composer").hidden = false;
    setText($("headline-text"), "Loading the task");
    $("headline-text").title = "";
    setPill(""); // no state is known before the first answer
    setLiveButton();
    showLiveNote("Loading...");
    loadDefaults(); // the follow-up hint says it
    var token = {};
    runPoll = token;
    poll(id, token);
  }

  function poll(id, token) {
    api("/app/api/runs/" + encodeURIComponent(id)).then(function (run) {
      if (runPoll !== token) return;
      renderRun(run);
      if (!run.done) scheduleNextPoll(id, token, 1500);
    }).catch(function (e) {
      if (runPoll !== token) return;
      if (e && e.status === 404) {
        setPill("Run not found", "bad");
        setText($("headline-text"), "This task is not here");
        showLiveNote("This run is not on this computer.");
        return;
      }
      scheduleNextPoll(id, token, 3000);
    });
  }

  // One polling chain only: a new timer always replaces the pending one (KAN-391).
  function scheduleNextPoll(id, token, delay) {
    if (pollTimer) clearTimeout(pollTimer);
    pollTimer = setTimeout(function () { poll(id, token); }, delay);
  }

  function pillFor(run) {
    var kinds = { working: "progress", needs_you: "waiting", finished: "ok", couldnt_finish: "bad" };
    return { text: run.state_label || "", kind: kinds[run.state] || "" };
  }

  // KAN-582: a label without the screen positions, for everywhere outside a step's Details.
  function plainLabel(label) {
    return String(label || "").replace(/ to \(-?\d+, -?\d+\)/g, "").replace(/ \(-?\d+, -?\d+\)/g, "");
  }

  var DOING = {
    "Search": "Searching", "Open": "Opening", "Go": "Going", "Find": "Finding", "Click": "Clicking",
    "Type": "Typing", "Read": "Reading", "Check": "Checking", "Enter": "Entering", "Select": "Selecting",
    "Choose": "Choosing", "Scroll": "Scrolling", "Look": "Looking", "Visit": "Visiting", "Fill": "Filling",
    "Write": "Writing", "Save": "Saving", "Close": "Closing", "Press": "Pressing", "Compare": "Comparing",
    "Get": "Getting", "Navigate": "Navigating", "Download": "Downloading", "Upload": "Uploading",
    "Submit": "Submitting", "Wait": "Waiting", "Copy": "Copying", "Create": "Creating", "Add": "Adding",
    "Set": "Setting", "Review": "Reviewing", "Confirm": "Confirming", "Use": "Using", "Extract": "Extracting",
    "Collect": "Collecting", "Note": "Noting", "Report": "Reporting",
    "Clicked": "Clicking", "Double-clicked": "Double-clicking", "Triple-clicked": "Triple-clicking",
    "Right-clicked": "Right-clicking", "Hovered": "Hovering", "Typed": "Typing", "Visited": "Opening",
    "Pressed": "Pressing", "Dragged": "Dragging", "Scrolled": "Scrolling", "Waited": "Waiting",
    "Chose": "Choosing", "Opened": "Opening", "Copied": "Copying", "Looked": "Looking",
    "Uploaded": "Uploading", "Listed": "Listing", "Wrote": "Writing", "Ran": "Running",
    "Fetched": "Fetching", "Used": "Using"
  };
  var NEXT_STEP = "Working on the next step";

  // These say nothing about where, so the headline says "on the page".
  var ALONE = {
    "Clicked": "Clicking on the page", "Double-clicked": "Double-clicking on the page",
    "Triple-clicked": "Triple-clicking on the page", "Right-clicked": "Right-clicking on the page",
    "Hovered over": "Hovering over the page", "Dragged": "Dragging on the page"
  };

  function doingLabel(label) {
    // A control's own name is in quotes and may hold "and", commas or semicolons: look past it.
    var bare = label.replace(/'.*?' ([a-z_]+)(?=$|, | and |; | \(\+)/g, "'' $1");
    if (/, then |;|\(\+\d+ more\)|(?: and |, )(?=Clicked |Typed |Chose )|^(Tried to|Done not accepted|Waiting for you)/.test(bare)) {
      return NEXT_STEP;
    }
    var plain = plainLabel(label);
    if (Object.prototype.hasOwnProperty.call(ALONE, plain)) return ALONE[plain];
    if (plain === "Typed text and pressed Enter") return "Typing text and pressing Enter";
    return Object.prototype.hasOwnProperty.call(DOING, plain.split(" ")[0]) ? doingWords(plain) : NEXT_STEP;
  }

  // Only the first word changes; a line that starts with a word not in the table is shown as it is.
  function doingWords(line) {
    var first = line.split(" ")[0];
    return Object.prototype.hasOwnProperty.call(DOING, first) ? DOING[first] + line.slice(first.length) : line;
  }

  // The big line of the task page. ``rows`` are the steps' own masked fields, oldest first.
  function headlineFor(run, rows) {
    if (run.done || run.over) return endedHeadline(run, rows);
    if (run.in_takeover) return "You have control";
    if (run.state === "needs_you") return answeredPause(run) ? NEXT_STEP : askWords(run);
    if (run.state === "never_started") return (run.state_note && run.state_note.title) || run.state_label || "";
    var now = ((run.plan && run.plan.steps) || []).filter(function (item) { return item.status === "now" && item.text; })[0];
    if (now) return doingWords(String(now.text));
    var done = rows.filter(function (row) { return row.checked_by !== "retried"; });
    var label = done.length ? String(done[done.length - 1].label || "") : "";
    return label ? doingLabel(label) : "Getting started";
  }

  function stepData(run) {
    if (stepLog && stepLog.order && stepLog.order.length) {
      return stepLog.order.map(function (key) { return stepLog.rows[key].data; });
    }
    return run.recent_steps || [];
  }

  function renderHeader(run) {
    var ended = !!(run.done || run.over);
    var title = $("run-title");
    title.hidden = false;
    title.textContent = run.intent;
    title.title = run.intent;
    var headline = headlineFor(run, stepData(run));
    setText($("headline-text"), headline);
    $("headline-text").title = headline;
    var busy = run.state === "working" && !ended && !run.in_takeover;
    $("spinner").hidden = !busy;
    $("working-row").hidden = !busy;
    var p = pillFor(run);
    setPill(p.text, p.kind);
    var counter = $("step-counter");
    var words = run.over || run.state === "never_started" || run.done ? stepsText(run.step_count)
      : run.step_count > 0 ? "step " + run.step_count : "";
    counter.hidden = !words;
    counter.textContent = words ? " \u00b7 " + words + endedCost(run) : "";
    var name = (run.model && run.model.name) || "";
    $("run-model").hidden = !name;
    $("run-model").textContent = name ? " \u00b7 " + name : "";
  }

  function renderRun(run) {
    var held = document.activeElement; // before anything is drawn
    var endsNow = !!(lastRun && !lastRun.done && !lastRun.over && (run.done || run.over))
      && !!($("run").contains && $("run").contains(held));
    lastRun = run;
    document.title = run.intent + " - Operon";
    $("stop-run").hidden = !!(run.done || run.over);
    if (syncRow(run)) renderSidebar();
    setComposer(run);
    renderRunFiles(run);
    renderSteps(run);
    renderHeader(run);
    renderEnded(run);
    updateLiveView(run);
    // Taking control always shows the live picture again: input must never land on an old one.
    if (run.in_takeover && !run.done && !run.over && !control.was) view.picked = null;
    showPicture(); // before updateControl: the live box has to be on screen to take the keyboard
    updateControl(run);
    if (endsNow) keepFocus(held);
  }

  // ---- step log (KAN-390) ----
  // Only the server's masked fields are read here: label, channel, thought, answer, tools, screenshot_url,
  // screen_before, ok, step, checked_by and environment_block. The raw action, detail, why and text keys of a step are never shown.
  var CHANNEL_NAMES = { pixels: "Pixels", structure: "Screen structure", code: "Code" };
  var RESULT_SHORT = 160;
  var stepLog = null;

  function newStepLog() {
    var box = $("steps");
    box.textContent = "";
    var plan = el("section", "plan-card");
    plan.hidden = true;
    var list = el("div", "step-list");
    var tail = $("run-ask"); // what waits for the person sits under the header, not among the steps
    tail.textContent = "";
    box.appendChild(plan);
    box.appendChild(list);
    stepLog = { plan: plan, planSig: "", list: list, tail: tail, rows: {}, order: [], asked: {} };
  }

  function freeStepLog() {
    closeReplay();
    $("replay-btn").hidden = true;
    $("run-ask").textContent = "";
    view.picked = null;
    view.you = null;
    if (stepLog) {
      Object.keys(stepLog.rows).forEach(function (k) {
        var row = stepLog.rows[k];
        if (row.blobUrl) URL.revokeObjectURL(row.blobUrl);
        row.blobUrl = null;
      });
      closeLightbox();
      stepLog = null;
    }
    showPicture();
  }

  function stepKey(s, seenRetries) {
    if (s.checked_by === "retried") {
      var n = (seenRetries[s.step] = (seenRetries[s.step] || 0) + 1);
      return s.step + "r" + n;
    }
    return String(s.step);
  }

  function sortKey(key) {
    var m = /^(\d+)(?:r(\d+))?$/.exec(key);
    return [parseInt(m[1], 10), m[2] ? parseInt(m[2], 10) : 1000];
  }

  function renderPlan(plan, over) {
    var card = stepLog.plan;
    var sig = JSON.stringify([plan || null, !!over]);
    if (sig === stepLog.planSig) return;
    stepLog.planSig = sig;
    card.textContent = "";
    if (!plan || !plan.steps || !plan.steps.length) { card.hidden = true; return; }
    card.hidden = false;
    card.appendChild(el("h3", "section-label", "PLAN"));
    var ul = el("ul", "plan-list");
    plan.steps.forEach(function (item) {
      // Nothing works on a step of a run that is over, so none is the current one.
      var status = item.status === "done" || (item.status === "now" && !over) ? item.status : "todo";
      var mark = status === "done" ? "\u2713" : status === "now" ? "\u2192" : "\u00b7";
      var li = el("li", "plan-item " + status);
      li.appendChild(el("span", "plan-mark", mark));
      li.appendChild(el("span", "plan-text", String(item.text)));
      ul.appendChild(li);
    });
    card.appendChild(ul);
    if (plan.answer) card.appendChild(el("p", "plan-answer", "Answer: " + shownAnswer(plan.answer)));
  }

  function toolCard(t) {
    var card = el("div", "tool-card");
    card.appendChild(el("div", "tool-ran", t.name + (t.ok === false ? " tried: " : " ran: ") + (t.ran || "")));
    var result = String(t.result || "");
    if (result) {
      var res = el("div", "tool-result", result.length > RESULT_SHORT ? result.slice(0, RESULT_SHORT) + "..." : result);
      card.appendChild(res);
      if (result.length > RESULT_SHORT) {
        var more = el("button", "show-more", "Show more");
        more.type = "button";
        more.addEventListener("click", function () {
          var open = more.textContent === "Show more";
          res.textContent = open ? result : result.slice(0, RESULT_SHORT) + "...";
          more.textContent = open ? "Show less" : "Show more";
        });
        card.appendChild(more);
      }
    }
    var needed = t.approval === "needed";
    var badge = el("span", "approval-badge " + (needed ? "needed" : "safe"), needed ? "Needed your approval" : "Safe, no approval needed");
    badge.title = "Approval is recorded per step, not per tool";
    badge.setAttribute("aria-label", badge.textContent + ". Approval is recorded per step.");
    card.appendChild(badge);
    return card;
  }

  function buildRow(key, s) {
    var node = el("div", "step-row");
    var button = el("button", "step-button");
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    var mark = el("span", "step-mark");
    mark.setAttribute("aria-hidden", "true");
    var said = el("span", "sr-only");
    var label = el("span", "step-label");
    button.appendChild(mark);
    button.appendChild(said);
    button.appendChild(label);
    var answer = el("p", "step-answer");
    var more = el("details", "step-more");
    more.appendChild(el("summary", "", "Details"));
    var body = el("div", "step-body");
    more.appendChild(body);
    more.hidden = true;
    node.appendChild(button);
    node.appendChild(answer);
    node.appendChild(more);
    button.addEventListener("click", function () { pickStep(key); });
    var row = { key: key, node: node, button: button, mark: mark, said: said, label: label, answer: answer, more: more,
      body: body, shot: null, sig: "", shotUrl: null, blobUrl: null, size: null, inflight: false, tries: 0 };
    fillRow(row, s);
    return row;
  }

  // Updates a row in place, so the keyboard stays on its button.
  function fillRow(row, s) {
    var failed = s.ok === false;
    row.node.className = "step-row" + (failed ? " bad" : "");
    row.mark.textContent = failed ? "\u2717" : "\u2713";
    row.said.textContent = failed ? "Failed" : "Done";
    row.label.textContent = plainLabel(s.label);
    row.answer.className = s.answer ? "step-answer" : "no-answer"; // only an answer is a .step-answer
    row.answer.textContent = s.answer ? answerLine(s) : "";
    row.answer.hidden = !s.answer;
    var body = row.body;
    body.textContent = "";
    if (CHANNEL_NAMES[s.channel]) body.appendChild(el("p", "detail-line", "How it acted: " + CHANNEL_NAMES[s.channel]));
    if (s.environment_block) body.appendChild(el("p", "detail-line", s.environment_block));
    body.appendChild(el("p", "detail-line", s.label || ""));
    if (s.thought) {
      var d = el("details", "thought");
      d.appendChild(el("summary", "", "Thought"));
      d.appendChild(el("p", "thought-text", s.thought));
      body.appendChild(d);
    }
    if (s.answer) body.appendChild(el("p", "detail-answer", answerLine(s)));
    (s.tools || []).forEach(function (t) { body.appendChild(toolCard(t)); });
    row.shot = el("div", "step-shot");
    body.appendChild(row.shot);
  }

  function rowSig(s) {
    return JSON.stringify([s.label, s.channel, s.thought, s.answer, s.tools, s.environment_block, s.ok]);
  }

  // The server withholds a picture it served before: the thumbnail, the larger view of it and any
  // answer still on its way all go.
  function dropThumb(row) {
    row.token = (row.token || 0) + 1;
    row.inflight = false;
    row.shotUrl = null;
    row.tries = 0;
    row.size = null;
    row.shot.textContent = "";
    if (row.blobUrl) {
      if (lightboxSrc === row.blobUrl) closeLightbox();
      URL.revokeObjectURL(row.blobUrl);
      row.blobUrl = null;
    }
    showPicture(); // a picked step's picture goes with it
  }

  function loadThumb(row, url) {
    if (!url) { dropThumb(row); return; }
    if (row.inflight || row.shotUrl === url || row.tries >= 3) return;
    var log = stepLog;
    var token = row.token;
    row.inflight = true;
    row.tries += 1;
    fetch(url, { headers: { "X-API-Key": getKey() }, cache: "no-store" })
      .then(function (res) { if (!res.ok) throw new Error("no image"); return res.blob(); })
      .then(function (blob) {
        if (row.token !== token) return;
        row.inflight = false;
        if (stepLog !== log) return;
        var old = row.blobUrl;
        row.blobUrl = URL.createObjectURL(blob);
        row.shotUrl = url;
        row.shot.textContent = "";
        var img = el("img", "thumb");
        img.alt = "Screenshot of this step";
        img.addEventListener("load", function () {
          if (row.blobUrl !== img.src) return;
          row.size = { w: img.naturalWidth, h: img.naturalHeight };
          showPicture();
        });
        img.src = row.blobUrl;
        img.tabIndex = 0;
        img.addEventListener("click", function () { openLightbox(row.blobUrl); });
        img.addEventListener("keydown", function (ev) { if (ev.key === "Enter") openLightbox(row.blobUrl); });
        row.shot.appendChild(img);
        if (old) URL.revokeObjectURL(old);
        showPicture();
      })
      .catch(function () { if (row.token === token) { row.inflight = false; showPicture(); } });
  }

  var lightbox = null;
  var lightboxSrc = null;
  function openLightbox(src) {
    closeLightbox();
    lightboxSrc = src;
    var overlay = el("div", "overlay lightbox");
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-label", "Screenshot");
    var img = el("img", "lightbox-img");
    img.alt = "Screenshot of this step, larger";
    img.src = src;
    overlay.appendChild(img);
    overlay.addEventListener("click", closeLightbox);
    document.body.appendChild(overlay);
    lightbox = overlay;
  }
  function closeLightbox() {
    if (lightbox) { lightbox.remove(); lightbox = null; lightboxSrc = null; }
  }

  function mergeSteps(steps) {
    var log = stepLog;
    var seen = {};
    var added = false;
    steps.forEach(function (s) {
      var key = stepKey(s, seen);
      var row = log.rows[key];
      if (!row) {
        row = buildRow(key, s);
        log.rows[key] = row;
        log.order.push(key);
        added = true;
      }
      row.data = s; // the newest the server said: the replay reads this, never the thumbnail
      var sig = rowSig(s);
      if (row.sig !== sig) {
        if (row.sig) {
          fillRow(row, s);
          row.shotUrl = null;
          row.tries = 0;
        }
        row.sig = sig;
      }
      loadThumb(row, s.screenshot_url);
    });
    if (added) layoutSteps();
    syncReplay();
    showPicture();
  }

  function layoutSteps() {
    var log = stepLog;
    log.order.sort(function (a, b) {
      var x = sortKey(a), y = sortKey(b);
      return x[0] - y[0] || x[1] - y[1];
    });
    log.order.forEach(function (key, i) {
      var node = log.rows[key].node;
      if (log.list.children[i] !== node) log.list.insertBefore(node, log.list.children[i] || null);
    });
  }

  // ---- the shown picture: a picked step, the address and the pointer (KAN-582) ----
  var NO_STEP_PICTURE = "There is no picture for this step. It may be private, or it was not kept.";

  // A control's name is the page's own text: it must not pass for a visit or a click of Operon's.
  function labelParts(label) {
    return String(label || "").replace(/the '.*' [a-z_]+/g, "a control").split(/, then |; /);
  }

  // The site a part of a label says was visited, or "".
  function visitedHost(part) {
    var m = /^Visited ([^\s\u2026]+)(?: \(\+\d+ more\))?$/.exec(part);
    return m ? m[1] : "";
  }

  // The last site a step says it visited, up to step ``upto``. A click may have led elsewhere since,
  // so the words say when it was opened, never that it is the page on screen.
  function siteAddress(rows, upto) {
    var found = "";
    rows.forEach(function (row) {
      if (row.checked_by === "retried" || (upto !== null && row.step > upto)) return;
      labelParts(row.label).forEach(function (part) {
        var host = visitedHost(part);
        if (host) found = host + " \u00b7 opened in step " + row.step;
      });
    });
    return found;
  }

  // Where a step's label says it clicked, in pixels of that step's screenshot. undefined: no click.
  // null: a click, or actions the label leaves out, whose place is not known.
  function clickSpot(label) {
    var spot;
    var text = String(label || "");
    labelParts(text).forEach(function (part) {
      if (!/^(Clicked|Double-clicked|Triple-clicked|Right-clicked)\b/.test(part)) return;
      var m = /^[A-Za-z-]+ \((\d+), (\d+)\)(?: \(\+\d+ more\))?$/.exec(part);
      spot = m ? { x: Number(m[1]), y: Number(m[2]) } : null;
    });
    if (/\(\+\d+ more\)|\u2026$/.test(text)) return null;
    return spot;
  }

  // Operon's pointer as fractions of the screenshot, or null when its place is not known.
  function pointerSpot(run, rows, picked) {
    if (!run || (run.environment !== "browser" && !run.live_view)) return null; // a second monitor shifts a desktop
    var list = rows.filter(function (row) { return picked ? row.key === picked : row.data.checked_by !== "retried"; });
    for (var i = list.length - 1; i >= 0; i--) {
      var spot = clickSpot(list[i].data.label);
      if (spot === undefined) continue;
      var size = list[i].data.screenshot_url && list[i].size;
      if (!spot || !size || !size.w || !size.h || spot.x >= size.w || spot.y >= size.h) return null;
      return { x_ratio: spot.x / size.w, y_ratio: spot.y / size.h };
    }
    return null;
  }

  // The inverse of imageRatio: where a fraction of the picture lies in an image element of this size.
  function spotOnBox(ratio, natural, boxWidth, boxHeight) {
    var scale = Math.min(boxWidth / natural.w, boxHeight / natural.h);
    var w = natural.w * scale, h = natural.h * scale;
    return { x: (boxWidth - w) / 2 + ratio.x_ratio * w, y: (boxHeight - h) / 2 + ratio.y_ratio * h };
  }

  function stepRows() {
    if (!stepLog || !stepLog.order) return [];
    return stepLog.order.map(function (key) { return stepLog.rows[key]; });
  }

  function placePointer(jump) {
    var node = $("pointer");
    var mine = inControl();
    if (!mine) view.you = null;
    var at = mine ? (view.picked ? null : view.you) : pointerSpot(lastRun, stepRows(), view.picked);
    // No pointer on the last picture of a task that is over; a picked step keeps its own.
    if (!view.picked && lastRun && (lastRun.done || lastRun.over)) at = null;
    var box = $(view.picked ? "step-box" : "live-box");
    var img = $(view.picked ? "step-img" : "live-img");
    var natural = img.naturalWidth && img.naturalHeight ? { w: img.naturalWidth, h: img.naturalHeight }
      : view.picked ? null : control.picture; // a live frame still loading reports size 0
    if (!at || img.hidden || !natural || !img.clientWidth || !img.clientHeight) { node.hidden = true; return; }
    var spot = spotOnBox(at, natural, img.clientWidth, img.clientHeight);
    var first = node.hidden || jump;
    if (first) node.classList.add("placing"); // never slides in from the corner
    setText($("pointer-label"), mine ? "You" : "Operon");
    node.style.transform = "translate(" + (box.offsetLeft + img.offsetLeft + spot.x) + "px, " +
      (box.offsetTop + img.offsetTop + spot.y) + "px)";
    node.hidden = false;
    if (first) {
      void node.offsetWidth;
      node.classList.remove("placing");
    }
  }

  // Shows the picked step in its own box, so input on the live picture can never land on an old one.
  function showPicture() {
    var row = view.picked && stepLog ? stepLog.rows[view.picked] : null;
    if (!row) view.picked = null;
    $("live-box").hidden = !!row;
    $("live-caption").hidden = !!row;
    $("step-box").hidden = !row;
    $("step-caption").hidden = !row;
    var back = $("live-back");
    back.hidden = !row;
    setText(back, lastRun && (lastRun.done || lastRun.over) ? "Show the last picture" : "Back to live picture");
    var keys = $("live-keys");
    if (row) keys.blur();
    keys.tabIndex = !row && drivesLive() ? 0 : -1;
    var url = row && row.data.screenshot_url;
    var src = live.on && url && row.blobUrl;
    var img = $("step-img");
    if (src) {
      if (img.getAttribute("src") !== src) img.src = src;
    } else {
      img.removeAttribute("src");
    }
    img.hidden = !src;
    var note = !row || src ? "" : !live.on ? "The picture is hidden." : !url ? NO_STEP_PICTURE
      : row.tries >= 3 && !row.inflight ? "The picture could not be loaded." : "Loading the picture...";
    setText($("step-note"), note);
    $("step-note").hidden = !note;
    setText($("step-caption"), row && url && live.on
      ? "The screen " + (row.data.screen_before ? "before" : "after") + " step " + row.data.step : "");
    stepRows().forEach(function (other) {
      var on = other === row;
      other.button.setAttribute("aria-pressed", on ? "true" : "false");
      other.more.hidden = !on;
    });
    var address = lastRun && lastRun.environment === "browser"
      ? siteAddress(stepRows().map(function (other) { return other.data; }), row ? row.data.step : null) : "";
    setText($("site-address"), address);
    $("site-address").title = address;
    $("site-address").hidden = !address;
    placePointer();
  }

  function pickStep(key) {
    view.picked = view.picked === key ? null : key;
    var row = view.picked && stepLog.rows[key];
    if (row) {
      if (!row.blobUrl) row.tries = 0; // a picture that failed to load is asked for again
      loadThumb(row, row.data.screenshot_url);
    }
    showPicture();
  }

  // ---- replay (KAN-567) ----
  var REPLAY_MS = 1500;
  var NO_PICTURE = "No picture for this step. Private screens are never shown.";
  var replay = { key: null, url: null, blobUrl: null, token: 0, timer: null, playing: false, settled: false };

  // The steps the list shows, in its order; an action retried within a step is not replayed.
  function replayKeys() {
    if (!stepLog) return [];
    return stepLog.order.filter(function (key) { return stepLog.rows[key].data.checked_by !== "retried"; });
  }

  // Also drops the answer of a fetch still in flight.
  function forgetPicture() {
    replay.token += 1;
    replay.url = null;
    $("replay-picture").textContent = "";
    if (replay.blobUrl) URL.revokeObjectURL(replay.blobUrl);
    replay.blobUrl = null;
  }

  function stopPlaying() {
    if (replay.timer) clearTimeout(replay.timer);
    replay.timer = null;
    replay.playing = false;
    $("replay-play").textContent = "Play";
  }

  function freeReplay() {
    stopPlaying();
    forgetPicture();
    replay.key = null;
  }

  function closeReplay() {
    freeReplay();
    if ($("replay-panel").open) $("replay-panel").close();
  }

  function describeReplayStep(keys) {
    var at = keys.indexOf(replay.key);
    var s = stepLog.rows[replay.key].data;
    $("replay-count").textContent = "Step " + (at + 1) + " of " + keys.length;
    $("replay-label").textContent = plainLabel(s.label);
    $("replay-answer").textContent = s.answer ? answerLine(s) : "";
    $("replay-answer").hidden = !s.answer;
    $("replay-before").hidden = !(s.screenshot_url && s.screen_before);
    var focused = document.activeElement;
    $("replay-back").disabled = at <= 0;
    $("replay-next").disabled = at >= keys.length - 1;
    if (focused && focused.disabled) $("replay-play").focus();
  }

  function armReplay() {
    if (replay.timer) clearTimeout(replay.timer);
    replay.timer = null;
    var keys = replayKeys();
    if (keys.indexOf(replay.key) >= keys.length - 1) { stopPlaying(); return; }
    replay.timer = setTimeout(function () {
      var now = replayKeys();
      showReplayStep(now[now.indexOf(replay.key) + 1]);
    }, REPLAY_MS);
  }

  // Play waits for the picture (or its note) before it counts down to the next step.
  function replayPictureDone(node) {
    $("replay-picture").textContent = "";
    $("replay-picture").appendChild(node);
    replay.settled = true;
    if (replay.playing) armReplay();
  }

  function replayNoPicture() {
    $("replay-before").hidden = true;
    replayPictureDone(el("p", "replay-note", NO_PICTURE));
  }

  function showReplayStep(key) {
    forgetPicture(); // the previous step's picture never stays up
    replay.key = key;
    replay.settled = false;
    describeReplayStep(replayKeys());
    var url = stepLog.rows[key].data.screenshot_url || null;
    replay.url = url;
    if (!url) { replayNoPicture(); return; }
    var token = replay.token;
    fetch(url, { headers: { "X-API-Key": getKey() }, cache: "no-store" })
      .then(function (res) {
        if (res.status === 401) { showConnect("That key was not accepted."); throw new ApiError(401, ""); }
        if (!res.ok) throw new Error("no image");
        return res.blob();
      })
      .then(function (blob) {
        if (replay.token !== token) return;
        replay.blobUrl = URL.createObjectURL(blob);
        var img = el("img", "replay-img");
        img.alt = "Screenshot of this step";
        img.src = replay.blobUrl;
        replayPictureDone(img);
      })
      .catch(function () { if (replay.token === token) replayNoPicture(); });
  }

  // After every merge of steps: the button, and a player left open follows the newest data.
  function syncReplay() {
    var keys = replayKeys();
    $("replay-btn").hidden = !keys.length;
    if (!$("replay-panel").open || !replay.key) return;
    if ((stepLog.rows[replay.key].data.screenshot_url || null) !== replay.url) showReplayStep(replay.key);
    else describeReplayStep(keys);
  }

  function openReplay() {
    var keys = replayKeys();
    if (!keys.length) return;
    closeLightbox();
    $("replay-panel").showModal();
    showReplayStep(keys[0]);
    $("replay-play").focus();
  }

  function moveReplay(by) {
    stopPlaying();
    var keys = replayKeys();
    var key = keys[keys.indexOf(replay.key) + by];
    if (key) showReplayStep(key);
  }

  function togglePlay() {
    if (replay.playing) { stopPlaying(); return; }
    var keys = replayKeys();
    replay.playing = true;
    $("replay-play").textContent = "Pause";
    if (keys.indexOf(replay.key) >= keys.length - 1 && keys.length > 1) showReplayStep(keys[0]);
    else if (replay.settled) armReplay();
  }

  function initReplay() {
    $("replay-btn").addEventListener("click", openReplay);
    $("replay-back").addEventListener("click", function () { moveReplay(-1); });
    $("replay-next").addEventListener("click", function () { moveReplay(1); });
    $("replay-play").addEventListener("click", togglePlay);
    $("replay-close").addEventListener("click", closeReplay);
    $("replay-panel").addEventListener("keydown", wrapTab);
    // Escape closes a dialog by itself. The event comes late, so a player opened again is left alone.
    $("replay-panel").addEventListener("close", function () { if (!$("replay-panel").open) freeReplay(); });
  }

  // ---- approve, steer and stop (KAN-391) ----
  // Every word from the server (reason, category, gate) is set with textContent only.
  var CATEGORY_WORDS = {
    payment: "make a payment", send: "send or post something", delete: "delete something",
    account: "change your account", install: "install or allow something", login: "sign in",
    irreversible_submit: "submit something that can't be undone",
    intent: "take a step that may not match what you asked for"
  };
  var answered = null; // { runId, text } shown in place of the card once the person answered

  // The server's own instruction sentences, written for the command line: cut only from the very end.
  var APPROVE_ENDINGS = ["Resume to approve, or correct/stop.", "Approve to run it, or correct/stop.",
    "Approve to open it, or correct/stop.", "Click Proceed to approve or enter a correction hint."];
  var DENY_ENDINGS = ["It will not run autonomously \u2014 review and resume to override, or stop the run."];

  function reasonText(reason, endings) {
    var text = String(reason || "");
    var ending = endings.filter(function (end) { return text.slice(-end.length) === end; })[0];
    var rest = ending ? text.slice(0, -ending.length).replace(/\s+$/, "") : text;
    return rest || text || "Paused.";
  }

  function categoryWords(w) {
    return w.category && Object.prototype.hasOwnProperty.call(CATEGORY_WORDS, w.category) ? CATEGORY_WORDS[w.category] : "";
  }

  // What the paused step does, for "Can I ...?" and "Operon can't ...". ``action`` is untrusted text.
  function stepAsked(w) {
    var action = w.action || {};
    var own = { words: action.do, yes: action.yes || "" };
    if (w.gate === "dialog") return { words: "accept what the page is asking", yes: "accept it" };
    if (w.gate === "coordinate_thrash") return { words: "try the same spot again", yes: "try again" };
    if (action.do && action.named) return own;
    if (w.category !== "intent" && categoryWords(w)) return { words: categoryWords(w), yes: "", category: true };
    return action.do ? own : { words: "", yes: "" };
  }

  // The page headline while the run waits for the person; the card below holds the rest.
  function askWords(run) {
    var w = run.waiting || {};
    if (w.verdict === "deny") {
      var no = stepAsked(w);
      if (!no.words) return "Operon can't do this step here";
      return "Operon can't " + no.words + (no.category ? " here" : "");
    }
    if (w.kind === "approval") return "Can I " + (stepAsked(w).words || "take this step") + "?";
    if (w.kind === "plan") {
      return "Check the plan before Operon " + (/before Operon goes on/.test(w.reason || "") ? "goes on" : "starts");
    }
    if (w.kind === "question") {
      var asked = String(w.reason || "");
      return asked.trim() && asked.length <= 140 && !/[\r\n\u2028\u2029]/.test(asked) ? asked : "Operon has a question";
    }
    if (w.kind === "interrupted") return "This run was cut off by a restart";
    return "Operon needs you";
  }

  // A poll that was already in flight when the person answered still reports the old pause. Until the run
  // moves past that step, that is the card they just answered, not a new one.
  function answeredPause(run) {
    var w = run.waiting;
    return !!(w && w.kind !== "interrupted" && answered && answered.runId === run.run_id && run.step_count <= answered.step
      && (!answered.question || w.question === answered.question));
  }

  // A card is a group named by the headline; its own lines describe it, and nothing here is announced by itself.
  function askCard(cls, lines) {
    var card = el("section", "approve-card" + (cls ? " " + cls : ""));
    card.setAttribute("role", "group");
    card.setAttribute("aria-labelledby", "headline-text");
    var ids = lines.map(function (line, i) {
      line.id = "ask-line-" + i;
      card.appendChild(line);
      return line.id;
    });
    if (ids.length) card.setAttribute("aria-describedby", ids.join(" "));
    return card;
  }

  function askButton(cls, text) {
    var button = el("button", cls, text);
    button.type = "button";
    return button;
  }

  // A labelled box with its own send button.
  function askForm(id, words, button) {
    var form = el("form", "decline-form");
    var label = el("label", "ask-label", words);
    label.htmlFor = id;
    var box = el("input", "text-input");
    box.id = id;
    box.type = "text";
    var send = el("button", button.cls, button.text);
    send.type = "submit";
    var row = el("div", "ask-row");
    row.appendChild(box);
    row.appendChild(send);
    form.appendChild(label);
    form.appendChild(row);
    return { form: form, box: box, send: send };
  }

  function answer(run, path, body, text, btns) {
    btns.forEach(function (b) { b.disabled = true; });
    api("/app/api/runs/" + encodeURIComponent(run.run_id) + "/" + path, { method: "POST", body: body }).then(function () {
      answered = { runId: run.run_id, text: text, step: run.step_count, question: run.waiting && run.waiting.question };
      if (stepLog) {
        stepLog.approvalSig = "";
        stepLog.tail.textContent = "";
        stepLog.tail.appendChild(el("p", "answered-line", text));
      }
      refreshNow();
    }).catch(function (e) {
      btns.forEach(function (b) { b.disabled = false; });
      if (e && e.status === 401) return;
      if (noGoodAnswer(e)) {
        refreshNow();
        window.alert("Operon gave no good answer; your answer may have arrived. Check the run before you answer again.");
        return;
      }
      if (e && e.status === 409) refreshNow(); // KAN-473: show what the run asks now
      window.alert(e.detail || "Could not send your answer.");
    });
  }

  function buildApproval(run) {
    var w = run.waiting;
    var blocked = w.verdict === "deny";
    var step = stepAsked(w);
    var lines = [];
    if (blocked) {
      lines.push(el("p", "ask-text", "Your rules don't allow this step, so it can't be approved here. " +
        "Operon can skip it and carry on, or you can take control and do it yourself."));
    } else if (w.kind === "approval" && categoryWords(w) && !step.category) {
      lines.push(el("p", "ask-text", w.category === "intent" ? "This step may not match what you asked for."
        : "This step would " + categoryWords(w) + "."));
    }
    lines.push(el("p", "approve-why", reasonText(w.reason, blocked ? DENY_ENDINGS : APPROVE_ENDINGS)));
    if (!blocked) lines.push(el("p", "ask-text", "Operon is waiting for you."));
    var card = askCard(blocked ? "blocked" : "", lines);
    var actions = el("div", "approve-actions");
    var approve = null;
    if (!blocked) {
      var yes = w.kind === "needs_you" ? "Continue" : step.yes ? "Yes, " + step.yes : "Yes";
      approve = askButton("btn-approve", yes);
      actions.appendChild(approve);
    }
    var decline = askButton(blocked ? "btn-approve" : "btn-decline", blocked ? "Skip this step" : "No");
    actions.appendChild(decline);
    card.appendChild(actions);
    var no = askForm("decline-note", "What should Operon do instead? (optional)", { cls: "btn-decline", text: "Say no" });
    no.form.hidden = true;
    no.box.maxLength = 900;
    if (!blocked) {
      decline.setAttribute("aria-expanded", "false");
      card.appendChild(no.form);
    }
    var all = [decline, no.send].concat(approve ? [approve] : []);
    if (approve) approve.addEventListener("click", function () {
      answer(run, "approve", { question: w.question }, "You approved. Continuing\u2026", all);
    });
    decline.addEventListener("click", function () {
      if (blocked) { answer(run, "decline", {}, "You skipped this step. Continuing\u2026", all); return; }
      no.form.hidden = false;
      decline.setAttribute("aria-expanded", "true");
      no.box.focus();
    });
    no.form.addEventListener("submit", function (ev) {
      ev.preventDefault();
      var text = no.box.value.trim();
      answer(run, "decline", text ? { note: text, question: w.question } : {}, "You said no. Continuing\u2026", all);
    });
    return card;
  }

  // KAN-393: the plan before the start. One step per line; only textContent and value are ever set.
  function buildPlanReview(run) {
    var steps = (run.plan && run.plan.steps) || [];
    var withheld = steps.length > 0 && steps.every(function (item) { return !item.text; });
    var reason = String(run.waiting.reason || "");
    var headline = askWords(run);
    // The headline already says the first sentence: the panel holds only what the server adds to it.
    if (reason.indexOf(headline + ".") === 0) reason = reason.slice(headline.length + 1).trim();
    var card = askCard("plan-review", reason ? [el("p", "approve-why", reason)] : []);
    var box = null;
    if (withheld) {
      card.appendChild(el("p", "approve-why", "The plan cannot be shown, so it cannot be edited."));
    } else {
      var label = el("label", "plan-edit-label", "The plan, one step per line");
      label.htmlFor = "plan-edit";
      box = el("textarea", "text-input plan-edit");
      box.id = "plan-edit";
      box.rows = Math.max(4, steps.length + 1);
      box.value = steps.map(function (item) { return String(item.text); }).join("\n");
      card.appendChild(label);
      card.appendChild(box);
    }
    var actions = el("div", "approve-actions");
    var start = askButton("btn-approve", "Start with this plan");
    var again = askButton("btn-decline", "Ask for a new plan");
    again.setAttribute("aria-expanded", "false");
    actions.appendChild(start);
    actions.appendChild(again);
    card.appendChild(actions);
    var change = askForm("plan-note", "What should change?", { cls: "btn-decline", text: "Ask" });
    var form = change.form, note = change.box, send = change.send;
    form.hidden = true;
    note.maxLength = 900;
    card.appendChild(form);
    var all = [start, again, send];
    start.addEventListener("click", function () {
      var lines = box ? box.value.split("\n").map(function (l) { return l.trim(); }).filter(Boolean) : [];
      // With no plan and nothing written (or nothing shown), this is a plain OK.
      var body = { question: run.waiting.question };
      if (box && (steps.length || lines.length)) body.plan = lines;
      answer(run, "approve", body, "You started with the plan. Continuing\u2026", all);
    });
    again.addEventListener("click", function () {
      form.hidden = false;
      again.setAttribute("aria-expanded", "true");
      note.focus();
    });
    form.addEventListener("submit", function (ev) {
      ev.preventDefault();
      var text = note.value.trim();
      var body = text ? { note: text, question: run.waiting.question } : {};
      answer(run, "decline", body, "You asked for a new plan.", all);
    });
    return card;
  }

  // KAN-575: the model's own question. Words answer it; continuing without one approves nothing.
  function buildQuestion(run) {
    var w = run.waiting;
    var lines = [];
    // A short question is the headline itself; a longer one is shown whole here.
    if (askWords(run) !== w.reason) lines.push(el("p", "approve-why", w.reason || "Paused."));
    lines.push(el("p", "ask-text", "Don't type a password or code here; press Take control and type it on screen."));
    var card = askCard("question-card", lines);
    var reply = askForm("question-answer", "Your answer", { cls: "btn-approve", text: "Send answer" });
    var form = reply.form, box = reply.box, send = reply.send;
    box.maxLength = 1000;
    card.appendChild(form);
    var actions = el("div", "approve-actions");
    var skip = askButton("btn-decline", "Continue without answering");
    actions.appendChild(skip);
    card.appendChild(actions);
    var all = [send, skip];
    form.addEventListener("submit", function (ev) {
      ev.preventDefault();
      var text = box.value.trim();
      if (!text) { box.focus(); return; }
      answer(run, "answer", { text: text, question: w.question }, "You answered. Continuing\u2026", all);
    });
    skip.addEventListener("click", function () {
      answer(run, "approve", { question: w.question }, "You continued without answering.", all);
    });
    return card;
  }

  // KAN-558: not answer(): after a resume a run that had been waiting asks again at the same step, and
  // that card must be drawn, not taken for one already answered.
  function buildInterrupted(run) {
    var card = askCard("", [el("p", "approve-why", run.waiting.reason || "Interrupted by a restart.")]);
    var actions = el("div", "approve-actions");
    var button = el("button", "btn-approve", "Resume");
    button.type = "button";
    button.addEventListener("click", function () {
      button.disabled = true;
      postResume(run.run_id).then(function () {
        if (stepLog) stepLog.approvalSig = "";
        refreshNow();
      }).catch(function (e) {
        button.disabled = false;
        if (e && e.status === 401) return;
        refreshNow();
        window.alert(resumeProblem(e));
      });
    });
    actions.appendChild(button);
    card.appendChild(actions);
    return card;
  }

  // A new card can be drawn above what the person has scrolled to. The headline holds its question, so the
  // headline is what comes into view. Only the page moves, never the keyboard.
  // A card drawn while the run is not shown (Settings, or the list on a phone) cannot scroll: it waits here.
  var unseenCard = null;

  function showUnseenCard() {
    var card = unseenCard;
    unseenCard = null;
    if (card && stepLog && stepLog.tail.firstChild === card) bringIntoView(card);
  }

  function bringIntoView(card) {
    if (!card.getBoundingClientRect) return;
    setTimeout(function () { // the header above it is drawn after the card in the same poll
      var headline = $("run-headline");
      if (headline.getClientRects && !headline.getClientRects().length) { unseenCard = card; return; }
      var main = $("main").getBoundingClientRect();
      if (headline.getBoundingClientRect().top >= main.top && card.getBoundingClientRect().bottom <= main.bottom) return;
      var still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      headline.scrollIntoView({ block: "start", behavior: still ? "auto" : "smooth" });
    }, 0);
  }

  function renderTail(run, steps) {
    var tail = stepLog.tail;
    if (run.over && !run.done) { // nothing runs it: nothing to answer and nothing to wait for
      stepLog.approvalSig = "";
      tail.textContent = "";
      return;
    }
    var w = run.waiting;
    var asks = !run.done && run.status === "waiting_for_user" && w && (w.kind === "approval" || w.kind === "needs_you" || w.kind === "plan" || w.kind === "question" || w.kind === "interrupted");
    // A plan or question card holds typed text, so only a new pause (a later step) may redraw it.
    // KAN-473: the question is part of it, so a card never keeps a button for a question no longer asked.
    var sig = !asks ? "" : w.kind === "plan" || w.kind === "question" ? [run.run_id, w.kind, run.step_count, w.question].join("|")
      : [run.run_id, w.kind, w.gate, w.category, w.verdict, w.reason, w.question].join("|");
    var stale = asks && answeredPause(run); // the card they just answered: never draw it again
    if (asks && !stale) {
      answered = null;
      if (stepLog.approvalSig !== sig) {
        tail.textContent = "";
        var build = w.kind === "plan" ? buildPlanReview : w.kind === "question" ? buildQuestion : w.kind === "interrupted" ? buildInterrupted : buildApproval;
        var card = build(run);
        tail.appendChild(card);
        stepLog.approvalSig = sig;
        bringIntoView(card);
      }
      return;
    }
    if (stepLog.approvalSig) { stepLog.approvalSig = ""; tail.textContent = ""; }
    if (run.done || (answered && (answered.runId !== run.run_id || run.step_count > answered.step))) answered = null;
    if (answered && !run.done && !tail.firstChild) tail.appendChild(el("p", "answered-line", answered.text));
    else if (!answered && tail.firstChild && !tail.querySelector(".step-row")) tail.textContent = "";
    var last = steps.length ? steps[steps.length - 1] : null;
    var waiting = !run.done && run.status === "waiting_for_user" && !(last && last.label === "Waiting for you");
    if (waiting && !tail.firstChild) {
      var row = el("div", "step-row waiting");
      var head = el("div", "step-head");
      head.appendChild(el("span", "step-num", "\u2026"));
      head.appendChild(el("span", "step-label", "Waiting for you"));
      row.appendChild(head);
      tail.appendChild(row);
    } else if (!waiting && !answered && tail.firstChild) {
      tail.textContent = "";
    }
  }

  function refreshNow() {
    if (!currentRunId) return;
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    // A new token drops the response of a request still in flight, so it cannot start a second chain.
    var token = {};
    runPoll = token;
    poll(currentRunId, token);
  }

  function setComposer(run) {
    var off = !!(run.done || run.over);
    var dead = !!(run.over && !run.done); // nothing runs it and it has no end to follow up on
    // Words typed while the run was going were meant for it: the first Send after it ends only asks.
    if (off && composerRunning && $("message-input").value.trim()) draftHeld = true;
    composerRunning = !off;
    if (!off) draftHeld = false; // a run thought to be over is working after all
    // KAN-554: after a run ends, the same box takes a follow-up task.
    $("composer").hidden = dead;
    $("message-input").disabled = dead;
    $("message-send").disabled = dead || followUpSending;
    // While the person is in control the server refuses /message, so the composer hands back with the text as its note.
    var hand = !off && !!run.in_takeover;
    setText($("message-label"), off && !dead ? "Ask for something more" : "Tell Operon something");
    $("message-send").textContent = off && !dead ? "Start follow-up" : hand ? "Give back with this note" : "Send";
    $("message-input").placeholder = dead ? "This task has ended. Start a new one from the home page."
      : off ? "Now also do this..."
      : hand ? "For example: I signed in, carry on" : "For example: use metres";
    if (draftHeld && !dead) showHeldNote();
    else if (off) $("message-note").hidden = true;
    renderFollowHint(off && !dead);
  }

  function stopRun() {
    if (!currentRunId || !window.confirm("Stop this run?")) return;
    api("/app/api/runs/" + encodeURIComponent(currentRunId) + "/stop", { method: "POST", body: { by_person: true } }).then(refreshNow).catch(function (e) {
      if (e && e.status === 401) return;
      if (noGoodAnswer(e)) {
        refreshNow();
        window.alert("Operon gave no good answer; the run may have been stopped. Check it before you try again.");
        return;
      }
      window.alert(e.detail || "Could not stop the run.");
    });
  }

  function sendMessage(ev) {
    ev.preventDefault();
    var input = $("message-input");
    var text = input.value.trim();
    if (!text || !currentRunId || input.disabled) return;
    if (lastRun && lastRun.done) {
      // Enter must not turn a message for the ended run into a new task by itself.
      if (draftHeld) { draftHeld = false; showHeldNote(); return; }
      startFollowUp(text);
      return;
    }
    if (inControl()) { toggleControl(text); return; }
    var note = $("message-note");
    $("message-send").disabled = true;
    api("/app/api/runs/" + encodeURIComponent(currentRunId) + "/message", { method: "POST", body: { note: text } }).then(function () {
      // Keep a draft typed while this request was in flight (KAN-391).
      if (input.value.trim() === text) { input.value = ""; draftHeld = false; }
      note.textContent = "Sent. Operon will read it on its next step.";
      note.hidden = false;
    }).catch(function (e) {
      if (e && e.status === 401) return;
      note.textContent = noGoodAnswer(e)
        ? "Operon gave no good answer; your message may have arrived. Check the run before you send it again."
        : e.detail || "Could not send the message.";
      note.hidden = false;
    }).then(function () { if (lastRun && !lastRun.done && !lastRun.over) $("message-send").disabled = false; });
  }

  // A new run that is told what the ended one did (KAN-554).
  var followUpSending = false;
  var composerRunning = false;
  var draftHeld = false;

  function showHeldNote() {
    var note = $("message-note");
    setText(note, "The run ended while you were typing. Press Start follow-up again to send this as a new task.");
    note.hidden = false;
  }

  // The open run may not be the one followed, and an ended run is not polled again: set its box here.
  function followUpSendingDone() {
    followUpSending = false;
    if (lastRun) setComposer(lastRun);
  }

  function startFollowUp(text) {
    if (followUpSending) return;
    var after = currentRunId;
    var note = $("message-note");
    var body = { intent: text, environment: lastRun.environment, max_steps: settings.maxSteps, follow_up_of: after };
    if (settings.mode) body.permission_mode = settings.mode;
    var choice = followChoice();
    if (choice) body.model = followModelId(choice); // picked by name, also when it is the default
    followUpSending = true;
    $("message-send").disabled = true;
    note.hidden = true;
    api("/app/api/runs", { method: "POST", body: body }).then(function (run) {
      followUpSendingDone();
      refreshRuns();
      if (currentRunId === after) navigate("/app/runs/" + encodeURIComponent(run.run_id));
    }).catch(function (e) {
      followUpSendingDone();
      if (currentRunId !== after) return;
      $("message-send").disabled = false;
      if (e && e.status === 401) return;
      note.textContent = noGoodAnswer(e)
        ? "Operon didn't answer, and the task may have started. Look for it in the list before you press Start follow-up again."
        : e.detail || "Could not start the follow-up.";
      note.hidden = false;
    });
  }

  // ---- finished run (KAN-394, KAN-583): the answer first, the report when asked for, cleaned bundle ----
  var SHORT_ANSWER = 120;
  var ANSWER_CUT = 4000; // the server cuts a longer answer to this many characters, the last one "…"
  var ERROR_CUT = 400; // and the run's error to this many
  var filesShown = "";

  function over(run) { return !!(run && (run.done || run.over)); }

  function lastAnswer(rows) {
    for (var i = rows.length - 1; i >= 0; i--) {
      if (rows[i].checked_by !== "retried" && rows[i].answer) return String(rows[i].answer);
    }
    return "";
  }

  function isCut(text, limit) {
    return /\u2026$/.test(text) && Array.from(text).length >= limit;
  }

  function isShortAnswer(text) {
    var said = shownAnswer(text).trim();
    return said.length <= SHORT_ANSWER && !/[\r\n]/.test(said);
  }

  // The headline of a task that is over: a short answer itself, else what became of the task.
  function endedHeadline(run, rows) {
    if (run.state !== "finished") return (run.state_note && run.state_note.title) || run.state_label || "";
    var answer = lastAnswer(rows);
    if (!answer.trim()) return "Operon finished this task";
    return isShortAnswer(answer) ? shownAnswer(answer).trim() : "Operon's answer is below";
  }

  // The report fetched since this task was last seen to end, never another run's.
  function endedReport(run) {
    var report = over(run) && stepLog && stepLog.report;
    return report && report.run_id === run.run_id ? report : null;
  }

  function endedCost(run) {
    var report = endedReport(run);
    return report ? " \u00b7 " + costText(report.cost_usd) : "";
  }

  // What cannot have left a site. Anything else after a visit, and the site is not named.
  var STAYS = /^(Read (text on the screen|the controls on screen|a file|the clipboard)|Scrolled (up|down|left|right)|Looked closer at the screen|Waited|Ended the task|Stopped before typing|Typed text|Hovered over( \(-?\d+, -?\d+\))?)$/;

  // The person's own clicks while in control are in no step, so a task with a takeover names no site,
  // and none is named before the report says there was none.
  function siteSentence(run, report) {
    if (run.environment !== "browser" || !report || report.takeovers !== 0) return "";
    var host = "", stays = false;
    stepData(run).forEach(function (row) {
      if (row.checked_by === "retried") return;
      var label = String(row.label || "");
      // A stop that only gave the answer touched nothing. One that waits for the person is not that.
      if (row.action_type === "stop" && row.answer && label !== "Waiting for you") return;
      var visits = !row.action_type || row.action_type === "navigate" || row.action_type === "batch";
      labelParts(label).forEach(function (part) {
        var visit = visits ? visitedHost(part) : "";
        if (visit) { host = visit; stays = !/\(\+\d+ more\)$/.test(part); } else if (!STAYS.test(part)) stays = false;
      });
      if (/\u2026$/.test(label)) stays = false;
    });
    return host && stays ? "Operon read this on " + host + ". " : "";
  }

  function writtenFiles(rows) {
    var found = [];
    rows.forEach(function (row) {
      (row.tools || []).forEach(function (t) {
        var m = t.name === "write_file" && t.ok !== false && /^Wrote \d+ bytes to ([\s\S]+)$/.exec(String(t.result || ""));
        if (!m) return;
        var path = m[1];
        if (/\u2026$/.test(path)) { // cut: the call's own line may still hold it whole
          var ran = /^write_file: (.+)$/.exec(String(t.ran || ""));
          path = ran && !/\u2026$/.test(ran[1]) ? ran[1] : "";
        }
        if (path && found.indexOf(path) < 0) found.push(path);
      });
    });
    return found;
  }

  function renderWritten(paths) {
    var sig = JSON.stringify(paths);
    var box = $("ended-files");
    box.hidden = !paths.length;
    if (sig === filesShown) return;
    filesShown = sig;
    box.textContent = "";
    if (!paths.length) return;
    box.appendChild(el("h2", null, "Files Operon wrote"));
    var ul = box.appendChild(el("ul"));
    paths.forEach(function (path) { ul.appendChild(el("li", null, path)); });
  }

  function renderEnded(run) {
    var ended = over(run);
    var finished = ended && run.state === "finished";
    var report = endedReport(run);
    var rows = stepData(run);
    var answer = finished ? lastAnswer(rows) : "";
    if (finished && !answer && report) answer = report.summary_card.final_answer || "Operon gave no final answer.";
    // A short answer from the steps is the headline; the headline is not changed when the report comes.
    var below = !!answer && !(isShortAnswer(answer) && lastAnswer(rows));
    $("ended-answer").hidden = !below;
    setText($("ended-answer"), below ? shownAnswer(answer) : "");
    var line = "";
    if (run.state_note) line = (finished ? siteSentence(run, report) : "") + run.state_note.text;
    if (isCut(answer, ANSWER_CUT)) {
      line += " This is only the start of the answer. Download the report to see all of it.";
    }
    $("ended-line").hidden = !line;
    setText($("ended-line"), line);
    var written = ended ? writtenFiles(rows) : [];
    renderWritten(written);
    $("ended").hidden = !(below || line || written.length);
    $("run").classList.toggle("ended", ended);
    $("run").classList.toggle("no-steps", ended && !run.step_count && !rows.length);
    $("live-img").alt = ended ? "The last screen of this task" : "Live view of the run";
    $("live-keys").hidden = ended; // nothing can be typed into a task that is over
    var again = $("again-btn");
    again.hidden = !ended;
    setText(again, run.state === "finished" ? "Run again" : "Try again");
    renderReport(run);
    // The step row's "Final answer:" line goes only while the page shows those words elsewhere.
    if (answer || (ended && stepLog && stepLog.reportOpen && report)) $("run").setAttribute("data-final", "1");
    else $("run").removeAttribute("data-final");
  }

  // Closed until asked for. Only a task that is over has one.
  function renderReport(run) {
    var box = $("report");
    var log = stepLog;
    var ended = over(run);
    $("finish").hidden = !ended;
    var open = !!(ended && log && log.reportOpen);
    $("report-btn").setAttribute("aria-expanded", open ? "true" : "false");
    setText($("report-btn"), open ? "Hide report" : "Show report");
    box.hidden = !open;
    if (!ended) { box.textContent = ""; if (log) log.drawn = null; return; }
    if (!open) return;
    var report = endedReport(run);
    if (!report) {
      log.drawn = null;
      setText(box, log.failed ? "The report could not be loaded." : "Loading the report...");
    } else if (log.drawn !== report) { // a poll must not close what was opened inside it
      log.drawn = report;
      renderFinish(report);
    }
  }

  function refreshEnded() {
    if (!lastRun) return;
    renderHeader(lastRun);
    renderEnded(lastRun);
  }

  function toggleReport() {
    var log = stepLog;
    if (!log || !lastRun) return;
    log.reportOpen = !log.reportOpen;
    if (log.reportOpen && log.failed && !log.busy) fetchReport(lastRun, log, true);
    renderEnded(lastRun);
  }

  function clearFinish() {
    filesShown = "";
    ["ended", "ended-answer", "ended-line", "ended-files", "finish", "report", "again-btn", "follow-hint", "follow-model-row"].forEach(function (id) {
      $(id).hidden = true;
    });
    ["ended-answer", "ended-line", "ended-files", "report"].forEach(function (id) { $(id).textContent = ""; });
    $("run").classList.toggle("ended", false);
    $("run").classList.toggle("no-steps", false);
    $("run").removeAttribute("data-final");
    $("live-keys").hidden = false;
    if (stepLog) stepLog.drawn = null;
  }

  function listCard(box, title, items, empty) {
    var part = box.appendChild(el("div", "report-part"));
    part.appendChild(el("h2", null, title));
    if (!items.length) { part.appendChild(el("p", "none", empty)); return; }
    var ul = part.appendChild(el("ul"));
    items.forEach(function (text) { ul.appendChild(el("li", null, text)); });
  }

  function withMore(items, more) {
    return more ? items.concat(["and " + more + " more"]) : items;
  }

  function downloadBundle(runId, button) {
    button.disabled = true;
    fetch("/observer/api/export/" + encodeURIComponent(runId), { headers: { "X-API-Key": getKey() }, cache: "no-store" })
      .then(function (res) {
        if (res.status === 401) { showConnect("That key was not accepted."); throw new ApiError(401, ""); }
        if (!res.ok) throw new Error("export failed");
        return res.blob();
      })
      .then(function (blob) {
        var url = URL.createObjectURL(blob);
        var a = el("a");
        a.href = url;
        a.download = runId + ".zip";
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(function () { URL.revokeObjectURL(url); }, 10000);
      })
      .catch(function (e) { if (!(e && e.status === 401)) window.alert("Could not download the report."); })
      .then(function () { button.disabled = false; });
  }

  function plainText(text) {
    return String(text || "").replace(/\s+/g, " ").trim().replace(/\u2026$/, "").toLowerCase();
  }

  // A run that did not finish: the raw error once, closed, and the model's last words if it does not hold them all.
  function unfinishedWords(sum, state, card) {
    var why = state === "couldnt_finish" ? plainText(card.why) : "";
    var said = plainText(card.final_answer);
    var shown = !!why && why.indexOf(said) >= 0;
    // The server cuts a long error: when it is only the start of the last words, show those, whole, instead.
    var cutStart = !shown && !!why && /\u2026$/.test(card.why) && said.indexOf(why) === 0;
    if (state === "couldnt_finish" && card.why && !cutStart) {
      var details = el("details", "raw-error");
      details.appendChild(el("summary", null, "The error, word for word"));
      details.appendChild(el("p", "raw-error-text", card.why));
      // The saved error is itself limited, so the download is not promised to hold more.
      if (isCut(card.why, ERROR_CUT)) details.appendChild(el("p", "none", "This is only the start."));
      sum.appendChild(details);
    }
    if (said && !shown) {
      sum.appendChild(el("h2", null, "What Operon said last"));
      sum.appendChild(el("p", "final-answer", shownAnswer(card.final_answer)));
      if (isCut(card.final_answer, ANSWER_CUT)) {
        sum.appendChild(el("p", "none", "This is only the start. Download the report to see all of it."));
      }
    }
  }

  // A step's cost is often under a cent: show its size, so the rows can be told apart.
  function stepCostText(cost) {
    if (typeof cost !== "number" || cost <= 0 || cost >= 0.01) return costText(cost);
    return cost < 0.0001 ? "<$0.0001" : "$" + cost.toFixed(4);
  }

  // KAN-576: where the time and money went, closed until asked for.
  function stepTimes(data) {
    var details = el("details", "step-times");
    details.appendChild(el("summary", null, "Time, cost and model per step"));
    var table = el("table");
    var head = el("tr");
    ["Step", "What", "Time", "Cost", "Model"].forEach(function (name) { head.appendChild(el("th", null, name)); });
    table.appendChild(el("thead")).appendChild(head);
    var body = table.appendChild(el("tbody"));
    function row(step, what, part) {
      var tr = body.appendChild(el("tr"));
      var models = part.models.length ? part.models.join(", ") : (part.cost_usd === 0 ? "none" : "not recorded");
      [step, what, typeof part.seconds === "number" ? part.seconds.toFixed(1) + " s" : "not recorded",
        stepCostText(part.cost_usd), models].forEach(function (text) { tr.appendChild(el("td", null, text)); });
    }
    data.rows.forEach(function (part) { row(String(part.step), plainLabel(part.label), part); });
    if (data.other) row("", "Other (planning, waiting, between steps)", data.other);
    row("", "Total", data.total);
    details.appendChild(table);
    return details;
  }

  // What the open report holds. A finished task's answer is already higher up.
  function renderFinish(report) {
    var box = $("report");
    var card = report && report.summary_card;
    if (!card || currentRunId !== report.run_id) return;
    box.textContent = "";
    listCard(box, "What it did", withMore((card.done || []).map(plainLabel), card.done_more), "Nothing was done.");
    listCard(box, "What it typed", withMore((card.values || []).map(function (v) {
      return "Step " + v.step + ": " + v.value;
    }), card.values_more), "No typed values.");
    listCard(box, "How it was checked", card.checked || [], "Nothing was checked.");
    listCard(box, "What it couldn't do", withMore((card.could_not || []).map(plainLabel), card.could_not_more), "Nothing left over.");
    if (report.state !== "finished") {
      var words = el("div", "report-part");
      unfinishedWords(words, report.state, card);
      if (words.firstChild) box.appendChild(words);
    }
    if (report.model) listCard(box, "Model", [report.model.name], "");
    if (report.step_table) box.appendChild(stepTimes(report.step_table));
  }

  // The words under "Ask for something more": a follow-up starts at once.
  function renderFollowHint(shown) {
    var hint = $("follow-hint");
    hint.hidden = !shown;
    renderFollowModel(shown);
    if (!shown) return;
    setText(hint, "Starts a new task right away. It knows what this one did."
      + ((settings.mode || server.mode) === "auto"
        ? " Ask me is set to never. Blocked actions still stop, and the intent check, if on, can still ask." : ""));
  }

  // The button that had the keyboard is gone or turned off: it goes to "Run again".
  function keepFocus(held) {
    if (held === $("live-keys") || held.disabled || held.isConnected === false
        || (held.closest && held.closest("[hidden]")) || (held.getClientRects && !held.getClientRects().length)) {
      $("again-btn").focus();
    }
  }

  // ---- "Run again": fills Home from an ended task and starts nothing (KAN-583)
  function envRadio(value) { return document.querySelector('input[name="env"][value="' + value + '"]'); }

  function runAgain() {
    var run = lastRun;
    if (!run) return;
    var draft = $("task-input").value.trim();
    var text = String(run.intent || "");
    if (((draft && draft !== text.trim()) || given.files.length || given.folder)
        && !window.confirm("Replace what you typed on Home with this task?")) return;
    given.files = [];
    given.folder = null;
    var env = run.environment === "desktop" ? "desktop" : "browser";
    var before = document.querySelector('input[name="env"]:checked').value;
    if (again && again.env === before) before = again.before; // run again twice: keep the person's own choice
    var model = run.model && run.model.offered ? run.model.id : "";
    again = { run: run, env: env, before: before, given: null, folder: run.work_folder ? "waiting" : "", model: model };
    navigate("/app");
    $("task-input").value = text;
    envRadio(env).checked = true;
    pickedModel = model; // after navigate: opening Home drops the pick
    $("review-plan").checked = !!run.review_plan;
    $("schedule-on").checked = false;
    $("home-error").hidden = true;
    if (given.on) fillAgainFolder(true); // known already: Start cannot get ahead of the folder
    renderGiven();
    renderAgain();
  }

  // A sample or an emptied box: what "Run again" set and the person has not changed since goes back.
  function dropAgain() {
    if (!again) return;
    if (document.querySelector('input[name="env"]:checked').value === again.env) envRadio(again.before).checked = true;
    if (again.run.review_plan) $("review-plan").checked = false;
    if (again.model && pickedModel === again.model) pickedModel = "";
    if (again.given && given.folder === again.given) given.folder = null;
    clearAgain();
    renderGiven();
  }

  // The folder waits for the server to say it takes folders, and goes if it says it no longer does.
  function fillAgainFolder(answered) {
    if (!again) return;
    if (again.given && answered && !given.on) again.folder = "missed";
    else if (again.folder !== "waiting") return;
    var path = String(again.run.work_folder);
    if (again.folder === "waiting" && answered && given.on && !given.files.length && path.indexOf("[secret]") < 0) {
      given.folder = again.given = { path: path };
      again.folder = "";
      renderGiven();
    } else {
      again.folder = "missed";
    }
    renderAgain();
  }

  // Everything the new task will not have as the earlier one had it.
  function againText() {
    var run = again.run;
    var text = String(run.intent || "");
    var lines = ["Filled in from your earlier task. Nothing starts until you press Start."];
    if (!text) lines.push("The task text cannot be shown. Type it again.");
    if (run.files && run.files.length) lines.push("Add these files again: " + run.files.join(", ") + ".");
    if (again.folder === "waiting") lines.push("The folder is still being filled in: " + run.work_folder + ".");
    if (again.folder === "missed") lines.push("The folder could not be filled in: " + run.work_folder + ".");
    if (run.model) {
      var env = document.querySelector('input[name="env"]:checked').value;
      var model = taskModel(env);
      if (!run.model.offered) {
        // Where the model is set at install, Options has nothing to pick.
        lines.push("This task used " + run.model.name + ", which is no longer offered."
          + (server.modelChoice && !server.modelChoice[env] ? "" : " Pick a model in Options."));
      } else if (model && model !== run.model.id) {
        lines.push("The model was " + run.model.name + "; it is now " + modelName(model) + ".");
      }
    }
    var now = settings.mode || server.mode;
    var was = MODE_WORDS[run.permission_mode];
    if (was && now !== run.permission_mode) {
      lines.push("Ask me was \"" + was + "\"" + (now ? "; it is now \"" + MODE_WORDS[now] + "\"." : "."));
    }
    if (run.max_steps && run.max_steps !== settings.maxSteps) {
      lines.push("The step limit was " + run.max_steps + "; it is now " + settings.maxSteps + ". You can change it in Settings.");
    }
    if (run.start_url) lines.push("It started at " + run.start_url + "; name the site in the task if it matters.");
    if (run.follow_up) lines.push("It followed up on an earlier task. The new one will not know what that one did.");
    if (text.indexOf("[secret]") >= 0) lines.push("A secret in the text is hidden as [secret]. Type it again before you start.");
    return lines.join(" ");
  }

  function renderAgain() {
    if (!again) return;
    setText($("again-note"), againText());
    $("again-note").hidden = false;
  }

  function clearAgain() {
    again = null;
    $("again-note").hidden = true;
    setText($("again-note"), "");
  }

  function initEnded() {
    $("again-btn").addEventListener("click", runAgain);
    $("report-btn").addEventListener("click", toggleReport);
    $("report-download").addEventListener("click", function () {
      if (currentRunId) downloadBundle(currentRunId, $("report-download"));
    });
    $("task-input").addEventListener("input", function () { if (!$("task-input").value.trim()) dropAgain(); });
    $("set-max").addEventListener("change", renderAgain);
  }

  // The report of a task that is over. While it runs, the same route only brings the older steps.
  function fetchReport(run, log, ended) {
    var turn = log.turn = (log.turn || 0) + (ended ? 1 : 0);
    if (ended) { log.report = null; log.failed = false; log.busy = true; }
    function stale() { return stepLog !== log || (ended && log.turn !== turn); }
    api("/app/api/runs/" + encodeURIComponent(run.run_id) + "/report").then(function (report) {
      if (stale()) return;
      mergeSteps((report && report.timeline) || []);
      if (!ended) return;
      log.busy = false;
      if (report && report.run_id === run.run_id && report.summary_card) log.report = report;
      else log.failed = true;
      refreshEnded();
    }).catch(function () { // the status window still shows the newest steps
      if (stale() || !ended) return;
      log.busy = false;
      log.failed = true;
      refreshEnded();
    });
  }

  // Once while it runs, once when nothing runs it any more, once when it is done.
  function loadReportOnce(run) {
    var log = stepLog;
    var phase = run.done ? "done" : run.over ? "over" : "start";
    if (phase === "start" && (log.asked.over || log.asked.done)) { // working again: that report is old
      log.asked.over = log.asked.done = false;
      log.turn += 1;
      log.report = null;
      log.failed = log.busy = false;
    }
    if (log.asked[phase]) return;
    log.asked[phase] = true;
    fetchReport(run, log, phase !== "start");
  }

  function renderSteps(run) {
    if (!stepLog) newStepLog();
    var steps = run.recent_steps || [];
    renderPlan(run.plan, run.over);
    mergeSteps(steps);
    renderTail(run, steps);
    loadReportOnce(run);
  }

  // ---- live view ----
  function setLiveButton() {
    $("live-toggle").setAttribute("aria-pressed", live.on ? "true" : "false");
    $("live-text").textContent = live.on ? "Hide picture" : "Show picture";
  }

  // The caption says what the picture on screen is.
  function setCaption(text) { $("live-caption").textContent = text || ""; }

  // ``before``: the picture is the step's before-image. A live frame left on screen never is.
  function stepCaption(run, before) {
    var steps = (run && run.recent_steps) || [];
    if (!steps.length) return "";
    return "The screen " + (before ? "before" : "after") + " step " + steps[steps.length - 1].step;
  }

  // A live frame left on screen once nothing streams it is not "now" any more.
  function staleFrame() {
    if ($("live-caption").textContent === "On screen now") setCaption(stepCaption(lastRun));
  }

  function showLiveNote(text) {
    var note = $("live-note");
    note.textContent = text || "";
    note.hidden = !text;
  }

  function showFrameUrl(url, caption) {
    var img = $("live-img");
    var old = live.objectUrl;
    live.objectUrl = url;
    live.shownFrame = false;
    img.src = url;
    img.hidden = false;
    setCaption(caption);
    showLiveNote("");
    if (old) URL.revokeObjectURL(old);
  }

  function clearImage() {
    $("live-img").hidden = true;
    $("pointer").hidden = true;
    live.shownFrame = false;
    $("live-img").removeAttribute("src");
    if (live.objectUrl) { URL.revokeObjectURL(live.objectUrl); live.objectUrl = null; }
    // Forget the loaded screenshot and drop any fetch in flight, so it loads again when shown.
    live.shotPath = null;
    live.shotToken++;
    control.picture = null;
    setCaption("");
  }

  function closeLive() {
    staleFrame();
    live.frame = null;
    live.frameAt = 0;
    if (live.retry) { clearTimeout(live.retry); live.retry = null; }
    if (live.ws) {
      var ws = live.ws;
      live.ws = null;
      ws.onclose = null;
      ws.onmessage = null;
      try { ws.close(); } catch (e) { /* already closed */ }
    }
  }

  function openLive() {
    if (live.ws || !live.on || !currentRunId || live.taken === currentRunId) return;
    var runId = currentRunId;
    api("/app/api/stream-token", { method: "POST", body: { scope: "view" } }).then(function (t) {
      if (live.ws || !live.on || currentRunId !== runId || (lastRun && (lastRun.done || lastRun.over))) return;
      var scheme = window.location.protocol === "https:" ? "wss://" : "ws://";
      var ws = new WebSocket(scheme + window.location.host + "/ws/stream", ["x-stream-token", t.token]);
      ws.binaryType = "blob";
      live.ws = ws;
      ws.onmessage = function (ev) {
        if (typeof ev.data === "string") {
          // The stream carries one run's frames at a time. Once another run starts, stop showing this
          // socket and fall back to the selected run's own screenshots (the status poll sets that up).
          var msg = null;
          try { msg = JSON.parse(ev.data); } catch (e) { /* not JSON: a step event the log shows */ }
          if (msg && msg.type === "run_started" && msg.run_id) {
            if (msg.run_id === runId) {
              live.taken = null;
            } else {
              live.taken = runId;
              closeLive();
              clearImage();
              if (lastRun && currentRunId === runId) updateLiveView(Object.assign({}, lastRun, { live_view: false }));
            }
          }
          return;
        }
        if (live.taken === runId) return; // another run owns the stream: never show its frames here
        live.shotPath = null; // so the step's own screenshot loads again over this frame later
        live.shotToken++; // a screenshot still on its way is older than this frame
        live.frame = ev.data;
        live.frameAt = Date.now();
        showFrameUrl(URL.createObjectURL(ev.data), "On screen now");
        live.shownFrame = true;
      };
      ws.onclose = function () {
        if (live.ws !== ws) return;
        live.ws = null;
        live.frameAt = 0;
        staleFrame();
        if (live.on && currentRunId === runId && !(lastRun && (lastRun.done || lastRun.over))) {
          live.retry = setTimeout(function () { live.retry = null; openLive(); }, 1500);
        }
      };
    }).catch(function () {
      if (live.on && currentRunId === runId) live.retry = setTimeout(function () { live.retry = null; openLive(); }, 3000);
    });
  }

  // The big picture is the last step's screenshot_url from the step feed, which already leaves out a
  // secret step's image; a step with none (a secret step) shows no picture.
  function lastShotUrl(run) {
    var steps = run.recent_steps || [];
    var last = steps.length ? steps[steps.length - 1] : null;
    return (last && last.screenshot_url) || null;
  }

  function loadShot(run) {
    var path = lastShotUrl(run);
    if (!path || path === live.shotPath) return;
    live.shotPath = path;
    var mine = ++live.shotToken;
    var caption = stepCaption(run, run.recent_steps[run.recent_steps.length - 1].screen_before);
    fetch(path, { headers: { "X-API-Key": getKey() }, cache: "no-store" })
      .then(function (res) { if (!res.ok) throw new Error("no image"); return res.blob(); })
      .then(function (blob) {
        if (mine !== live.shotToken || currentRunId !== run.run_id) return;
        showFrameUrl(URL.createObjectURL(blob), caption);
      })
      .catch(function () { live.shotPath = null; });
  }

  function updateLiveView(run) {
    if (!live.on) {
      closeLive();
      clearImage();
      showLiveNote("The picture is hidden.");
      return;
    }
    var over = !!(run.done || run.over) || run.state === "never_started"; // or cut off before its first step
    if (over || !run.live_view) {
      closeLive();
      if (lastShotUrl(run)) {
        loadShot(run);
      } else if (run.recent_steps && run.recent_steps.length) {
        clearImage();
        showLiveNote("No picture for this step.");
      } else if (!over) {
        clearImage();
        showLiveNote("Live view is not available for this run");
      } else {
        clearImage();
        showLiveNote("There is no picture for this task.");
      }
      return;
    }
    if (!live.ws) openLive();
    showCurrent(run);
  }

  function waitingText(run) {
    return run.environment === "browser" && run.state === "working" && !run.step_count
      ? "Getting a clean browser ready" : "Waiting for the first picture";
  }

  // "On screen now" is said only of a frame that came after the newest step was seen. When none comes
  // within a second, the step's own screenshot is shown until the next frame, with the socket left open.
  function showCurrent(run) {
    var steps = run.recent_steps || [];
    var newest = steps.length ? steps[steps.length - 1].step : 0;
    if (newest > (live.stepNo || 0)) {
      live.stepNo = newest;
      live.stepAt = Date.now();
    }
    var fresh = !!live.frameAt && live.frameAt >= (live.stepAt || 0);
    if (run.in_takeover) { // the person drives the live picture: never put an old screenshot under their hand
      live.shotToken++;
      live.shotPath = null;
      if (!live.frame) {
        if (live.objectUrl) clearImage();
        showLiveNote("Waiting for the live picture");
        return;
      }
      if (!live.shownFrame) {
        showFrameUrl(URL.createObjectURL(live.frame), "");
        live.shownFrame = true;
      }
      setCaption(fresh ? "On screen now" : "The last live picture");
      return;
    }
    if (fresh) return;
    if (live.shownFrame) setCaption("The last live picture");
    if (live.frameAt && Date.now() - live.stepAt < 1000) return;
    if (lastShotUrl(run)) {
      loadShot(run);
    } else if (steps.length) {
      clearImage();
      showLiveNote("No picture for this step.");
    } else if (!live.objectUrl) {
      showLiveNote(waitingText(run));
    }
  }

  // ---- take control and hand back (KAN-392) ----
  // The server decides who has control (run.in_takeover); the page only mirrors it. On a browser run the
  // person's clicks, keys and wheel on the live image go to /input, which the server refuses unless the run is
  // in takeover. Input is sent whenever the run has a live view (a browser, or a remote desktop the API
  // streams); a desktop run with no live view is driven with the person's own mouse and keyboard.
  var NAMED_KEYS = /^(Enter|Tab|Backspace|Delete|Escape|Insert|Home|End|PageUp|PageDown|Arrow(Up|Down|Left|Right)|F([1-9]|1[0-2]))$/;
  var control = { queue: Promise.resolve(), wheelDy: 0, wheelAt: null, wheelTimer: null, wheelRunId: null, clickAt: null, clickTimer: null, clickRunId: null, picture: null, busy: false, was: false, inputErrors: 0 };

  function inControl() { return !!(lastRun && lastRun.in_takeover && !lastRun.done && !lastRun.over); }
  function drivesLive() { return inControl() && !!lastRun.live_view; }

  function controlError(text) { setText($("control-error"), text || ""); }

  function updateControl(run) {
    var btn = $("control-btn");
    var on = !!run.in_takeover && !run.done && !run.over;
    // At the plan check nothing has a screen to take over yet: the card is the whole answer.
    btn.hidden = !!(run.done || run.over) || (!on && !!run.waiting && run.waiting.kind === "plan");
    btn.textContent = on ? "Give back control" : "Take control";
    btn.classList.toggle("on", on);
    btn.disabled = control.busy;
    $("control-banner").hidden = !on;
    $("live-box").classList.toggle("in-control", on);
    $("frame").classList.toggle("in-control", on);
    var img = $("live-img");
    var keys = $("live-keys");
    var drive = on && !!run.live_view;
    img.classList.toggle("drivable", drive);
    $("live-box").classList.toggle("drivable", drive);
    keys.tabIndex = drive && !$("live-box").hidden ? 0 : -1;
    keys.setAttribute("aria-label", drive ? "Live view. You have control: clicks and keys go to the run's browser. Press Ctrl+Escape to leave the live view." : "Type into the live view");
    setText($("control-hint"), run.live_view
      ? "Click and type in the picture. Operon waits until you give control back."
      : run.environment === "desktop"
        ? "Use your own mouse and keyboard. Press Give back control when you are done."
        : "Input cannot be sent from here: the live view is not showing this run. Press Give back control when you are done.");
    $("control-escape").hidden = !run.live_view;
    if (on && !control.was && drive && !img.hidden) keys.focus();
    if (!drive) { keys.blur(); keys.value = ""; }
    if (!on) controlError("");
    control.was = on;
  }

  // Hand back may carry a note (the composer's text): the route takes {"note": text}, as the CLI sends it.
  function toggleControl(noteText) {
    if (!currentRunId || !lastRun || control.busy) return;
    var handing = inControl();
    var runId = currentRunId;
    var path = "/app/api/runs/" + encodeURIComponent(runId) + (handing ? "/handback" : "/takeover");
    var typed = typeof noteText === "string" ? noteText : $("message-input").value;
    var text = handing ? typed.trim() : "";
    var opts = { method: "POST" };
    if (text) opts.body = { note: text };
    control.busy = true;
    $("control-btn").disabled = true;
    controlError("");
    // Hand back only after queued clicks and keys have been sent: /input is refused once the person is no longer in control.
    var ready = Promise.resolve();
    if (handing) {
      flushPointer();
      ready = control.queue;
    }
    ready.then(function () {
      return api(path, opts);
    }).then(function (run) {
      // Keep a draft typed while this hand-back was in flight, and only clear the run that sent the note.
      var input = $("message-input");
      if (text && currentRunId === runId && input.value.trim() === text) input.value = "";
      if (run && run.run_id === currentRunId) lastRun = Object.assign({}, lastRun, { in_takeover: run.in_takeover });
    }).catch(function (e) {
      if (e && e.status === 401) return;
      window.alert(noGoodAnswer(e)
        ? "Operon gave no good answer; the change may have gone through. Check who has control before you try again."
        : e.detail || "Could not change who has control.");
    }).then(function () {
      control.busy = false;
      refreshNow();
    });
  }

  function sendInput(body) {
    var id = currentRunId;
    // An input made before an error was on screen must not clear it: the person has not seen it yet (KAN-435).
    var errorsSeen = control.inputErrors;
    // One at a time, in the order the person made them.
    control.queue = control.queue.then(function () {
      if (!drivesLive() || currentRunId !== id) return null;
      return api("/app/api/runs/" + encodeURIComponent(id) + "/input", { method: "POST", body: body }).then(function () {
        if (control.inputErrors === errorsSeen) controlError("");
      }).catch(function (e) {
        if (e && e.status === 401) return;
        control.inputErrors += 1;
        // No answer at all, or any 5xx without Operon's own words (a call that crashed part-way): the input may
        // have run (KAN-435).
        if (noGoodAnswer(e)) {
          controlError("Operon gave no good answer; your input may have run. Check the screen before you send it again.");
          return;
        }
        controlError(e.detail);
      });
    });
  }

  // Where a pointer event landed on the picture, as fractions of the screenshot (the image is letterboxed by
  // object-fit: contain, so the picture is smaller than the element). Null outside the picture.
  function imageRatio(ev) {
    var img = $("live-img");
    var rect = img.getBoundingClientRect();
    var nw = img.naturalWidth, nh = img.naturalHeight;
    // A new live frame is set about ten times a second, and until it has loaded the image reports size 0 while the
    // last frame is still on screen. The person is pointing at that frame, so use its size: never drop the input.
    if ((!nw || !nh) && control.picture) { nw = control.picture.w; nh = control.picture.h; }
    if (!nw || !nh || !rect.width || !rect.height) return null;
    var scale = Math.min(rect.width / nw, rect.height / nh);
    var w = nw * scale, h = nh * scale;
    var x = (ev.clientX - rect.left - (rect.width - w) / 2) / w;
    var y = (ev.clientY - rect.top - (rect.height - h) / 2) / h;
    if (x < 0 || x > 1 || y < 0 || y > 1) return null;
    return { x_ratio: x, y_ratio: y };
  }

  function keyBody(ev) {
    var k = ev.key;
    if (k === "Control" || k === "Shift" || k === "Alt" || k === "Meta") return null;
    // AltGr on a Windows European layout reports ctrl and alt together: a printable character with both is text.
    var altGr = k.length === 1 && ((ev.ctrlKey && ev.altKey) || (ev.getModifierState && ev.getModifierState("AltGraph")));
    if (altGr && !ev.metaKey) return { input_type: "type", text: k };
    var chord = ev.ctrlKey || ev.altKey || ev.metaKey;
    if (!chord && k.length === 1) return { input_type: "type", text: k };
    var name = k.length === 1 ? k.toLowerCase() : k;
    if (k.length !== 1 && !NAMED_KEYS.test(k)) return null;
    var parts = [];
    if (ev.ctrlKey) parts.push("ctrl");
    if (ev.altKey) parts.push("alt");
    if (ev.metaKey) parts.push("meta");
    if (ev.shiftKey && (k.length !== 1 || chord)) parts.push("shift");
    parts.push(name);
    return { input_type: "key", key: parts.join("+") };
  }

  function flushWheel() {
    control.wheelTimer = null;
    var dy = Math.max(-5000, Math.min(5000, Math.round(control.wheelDy)));
    var at = control.wheelAt;
    var runId = control.wheelRunId;
    control.wheelDy = 0;
    control.wheelAt = null;
    control.wheelRunId = null;
    // A wheel buffered on one run must not scroll another after the page switches.
    if (dy && at && runId && currentRunId === runId) sendInput({ input_type: "scroll", x_ratio: at.x_ratio, y_ratio: at.y_ratio, delta_y: dy });
  }

  // A double-click is one dblclick, not two clicks. Wait briefly so the second click can cancel the first.
  function flushClick() {
    if (!control.clickTimer) return;
    clearTimeout(control.clickTimer);
    control.clickTimer = null;
    var at = control.clickAt;
    var runId = control.clickRunId;
    control.clickAt = null;
    control.clickRunId = null;
    // A click buffered on one run must not land on another after the page switches.
    if (at && runId && currentRunId === runId) sendInput({ input_type: "click", x_ratio: at.x_ratio, y_ratio: at.y_ratio });
  }

  // Send a scroll that is still waiting, so a click or key made after it cannot reach the run first.
  function flushWaitingWheel() {
    if (control.wheelTimer) { clearTimeout(control.wheelTimer); flushWheel(); }
  }

  // Send any waiting scroll and click before the input that follows them. A waiting click always came after a
  // waiting scroll (the wheel and click handlers each send what the other left waiting), so the scroll goes first.
  function flushPointer() {
    flushWaitingWheel();
    flushClick();
  }

  function initControl() {
    var img = $("live-img");
    var keys = $("live-keys");
    $("control-btn").addEventListener("click", function () { toggleControl(); });
    img.addEventListener("load", function () {
      if (img.naturalWidth && img.naturalHeight) control.picture = { w: img.naturalWidth, h: img.naturalHeight };
    });
    img.addEventListener("click", function (ev) {
      if (!drivesLive()) return;
      keys.focus();
      var at = imageRatio(ev);
      if (!at) return;
      // The scroll came first, so it lands first, whether this press turns out a click or a double-click.
      flushWaitingWheel();
      if (ev.detail >= 2) return;
      // A second single click is its own click. Send the one still waiting, then wait on this one.
      if (control.clickTimer) flushClick();
      control.clickAt = at;
      control.clickRunId = currentRunId;
      control.clickTimer = setTimeout(flushClick, 250);
    });
    img.addEventListener("dblclick", function (ev) {
      if (!drivesLive()) return;
      ev.preventDefault();
      flushWaitingWheel();
      var waiting = !!control.clickTimer;
      if (waiting) { clearTimeout(control.clickTimer); control.clickTimer = null; }
      control.clickAt = null;
      control.clickRunId = null;
      var at = imageRatio(ev);
      if (!at) return;
      // A slow double-click: the 250 ms timer already sent the first click, so only the second press is left.
      // dblclick would make the run's browser click twice more.
      sendInput({ input_type: waiting ? "dblclick" : "click", x_ratio: at.x_ratio, y_ratio: at.y_ratio });
    });
    // The capture field is editable, so an input method can compose in it; the image cannot take composition.
    keys.addEventListener("keydown", function (ev) {
      if (!drivesLive() || ev.isComposing) return;
      // The click that focused the field, and a scroll still waiting, have to land before the key that follows them.
      flushPointer();
      // Tab and Escape go to the run, so this is the local way out of the live view.
      if (ev.key === "Escape" && ev.ctrlKey && !ev.altKey && !ev.metaKey && !ev.shiftKey) {
        ev.preventDefault();
        keys.blur();
        $("control-btn").focus();
        return;
      }
      var body = keyBody(ev);
      if (!body) return;
      ev.preventDefault();
      sendInput(body);
    });
    keys.addEventListener("compositionend", function (ev) {
      var text = ev.data;
      keys.value = "";
      if (!drivesLive() || !text) return;
      flushPointer();
      sendInput({ input_type: "type", text: text });
    });
    img.addEventListener("wheel", function (ev) {
      if (!drivesLive()) return;
      var at = imageRatio(ev);
      if (!at) return;
      ev.preventDefault();
      flushClick();
      var px = ev.deltaMode === 1 ? ev.deltaY * 40 : ev.deltaY;
      control.wheelDy += px;
      control.wheelAt = at;
      control.wheelRunId = currentRunId;
      if (!control.wheelTimer) control.wheelTimer = setTimeout(flushWheel, 80);
    }, { passive: false });
  }

  // ---- wiring ----
  function init() {
    readFragmentKey();
    setSidebar(false);

    SAMPLES.forEach(function (text) {
      var b = el("button", "sample", text);
      b.type = "button";
      b.addEventListener("click", function () {
        $("task-input").value = text;
        dropAgain();
        $("task-input").focus();
      });
      $("samples").appendChild(b);
    });

    $("set-max").value = String(settings.maxSteps);
    renderMode();

    $("task-form").addEventListener("submit", submitTask);
    initTaskFiles();
    initSchedule();
    initReplay();
    initEnded();
    $("task-input").addEventListener("keydown", function (ev) {
      if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); $("task-form").requestSubmit(); }
    });
    $("new-run").addEventListener("click", function () {
      if (currentRunId !== null) { navigate("/app"); return; }
      toggleSettings(false);
      setSidebar(false);
      $("task-input").focus();
    });
    $("sidebar-toggle").addEventListener("click", function () {
      var open = $("sidebar").hidden;
      setSidebar(open);
      if (open) $("new-run").focus();
    });
    window.matchMedia(WIDE).addEventListener("change", function () { setSidebar(false); });
    $("waiting-open").addEventListener("click", function () {
      var first = waitingRuns()[0];
      if (first) navigate("/app/runs/" + encodeURIComponent(first.run_id));
    });

    $("options-btn").addEventListener("click", function () { setOptions($("options").hidden); });
    $("review-plan").addEventListener("change", renderOptions);
    Array.prototype.forEach.call(document.querySelectorAll('input[name="env"]'), function (radio) {
      radio.addEventListener("change", function () { renderOptions(); renderAgain(); });
    });
    $("model-select").addEventListener("change", function () {
      pickedModel = $("model-select").value;
      renderOptions();
      renderAgain();
    });
    $("set-model").addEventListener("change", function () {
      settings.model = $("set-model").value;
      saveSettings(settings);
      renderMode();
    });
    $("follow-model").addEventListener("change", function () { followModel = $("follow-model").value; });

    $("stop-run").addEventListener("click", stopRun);
    $("composer").addEventListener("submit", sendMessage);

    $("live-toggle").addEventListener("click", function () {
      live.on = !live.on;
      setLiveButton();
      if (lastRun) updateLiveView(lastRun);
      showPicture();
    });
    initControl();
    $("live-back").addEventListener("click", function () {
      view.picked = null;
      showPicture();
      $("expand").focus(); // its own button is gone
    });
    // Only drawn: the click itself is sent by initControl, from the same fractions.
    $("live-img").addEventListener("click", function (ev) {
      var at = drivesLive() && imageRatio(ev);
      if (!at) return;
      view.you = at;
      placePointer();
    });
    ["live-img", "step-img"].forEach(function (id) {
      $(id).addEventListener("load", function () { placePointer(); });
    });
    if (window.ResizeObserver) new window.ResizeObserver(function () { placePointer(true); }).observe($("stage"));
    $("expand").addEventListener("click", function () {
      var expanded = $("run").classList.toggle("expanded");
      $("expand").setAttribute("aria-pressed", expanded ? "true" : "false");
    });

    // settings
    $("settings-btn").addEventListener("click", function () {
      // On a phone the list is over the page, so this press always means "show Settings".
      toggleSettings(!isWide() || $("settings-panel").hidden, true);
    });
    $("settings-close").addEventListener("click", function () { toggleSettings(false, true); });
    ["set-mode", "mode-select"].forEach(function (id) {
      $(id).addEventListener("change", function () {
        settings.mode = $(id).value;
        saveSettings(settings);
        renderMode();
      });
    });
    $("set-max").addEventListener("change", function () {
      var n = parseInt($("set-max").value, 10);
      if (!(n >= 1)) n = 1;
      if (n > 200) n = 200;
      settings.maxSteps = n;
      $("set-max").value = String(n);
      saveSettings(settings);
    });
    $("forget-key").addEventListener("click", function () {
      try { localStorage.removeItem(KEY_NAME); } catch (e) { /* ignore */ }
      toggleSettings(false);
      showConnect("");
    });
    document.addEventListener("keydown", function (ev) {
      if ($("replay-panel").open) { // on the document: a button that turns off loses the focus
        if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") { ev.preventDefault(); moveReplay(ev.key === "ArrowLeft" ? -1 : 1); }
        else if (ev.key === "Escape") closeReplay();
        return;
      }
      if (ev.key === "Escape" && lightbox) { closeLightbox(); return; }
      if (ev.key === "Escape" && $("folder-panel").open) { closePicker(); return; }
      if (ev.key !== "Escape" || !$("connect").hidden) return;
      if (!isWide() && !$("sidebar").hidden) { setSidebar(false); $("sidebar-toggle").focus(); return; }
      toggleSettings(false, true);
    });

    // connect panel
    $("connect-form").addEventListener("submit", function (ev) {
      ev.preventDefault();
      var key = $("connect-key").value.trim();
      if (!key) { connectError("Paste the access key first."); $("connect-key").focus(); return; }
      try { localStorage.setItem(KEY_NAME, key); } catch (e) { /* ignore */ }
      $("connect-key").value = "";
      hideConnect();
      refreshRuns();
      loadDefaults();
      route();
    });

    window.addEventListener("popstate", route);

    if (!getKey()) showConnect("");
    route();
    refreshRuns();
    setInterval(function () {
      refreshRuns();
      if (currentRunId === null) refreshInterrupted(); // a restart with the page open shows up
      if (currentRunId === null) refreshSchedules();
      if (currentRunId === null) loadDefaults(); // the server may have been restarted
    }, 5000);
  }

  init();
})();
