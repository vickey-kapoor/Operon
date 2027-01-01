/* Operon Run room (KAN-389): start a run and watch it from a local page.
 * Plain JavaScript, no build step, no network but this server. Run intents and model text are
 * untrusted: every piece of text goes in with textContent, never as HTML. */
(function () {
  "use strict";

  var KEY_NAME = "operon.apiKey";
  var SETTINGS_NAME = "operon.settings";
  // A suggestion's name and the words it puts in the task box.
  var SAMPLES = [
    ["Research", "Compare three quiet keyboards under $100 and tell me which to buy"],
    ["Fill form", "Fill in the contact form on example.com with my details"],
    ["Files", "Read the price list I attach and tell me the dearest item"]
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

  // A step's answer line. A give-up's row is titled "Gave up", so its reason drops "Model gave up: ".
  function answerLine(s) {
    return s.gave_up ? shownAnswer(s.answer).replace(/^Model gave up: /, "") : "Final answer: " + shownAnswer(s.answer);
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
    quitReplay(false);
    closeLarge();
    // Already asking: a refused background poll must not take the focus or wipe what is being typed.
    if (!$("connect").hidden) return;
    $("connect").hidden = false;
    $("sidebar").inert = $("work").inert = $("rail").inert = true;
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
    $("sidebar").inert = $("work").inert = $("rail").inert = false;
    document.querySelector(".bar").inert = false;
  }

  function ApiError(status, detail, said, runId) {
    this.status = status;
    this.runId = runId || ""; // KAN-645: the other task, when a refusal names one
    this.detail = detail;
    this.said = !!said; // the detail is the server's own words, not a stand-in
  }

  // KAN-439: no answer, an unreadable success, or a 5xx without Operon's own words: what was sent may
  // have gone through. The page says so and never sends it again by itself.
  function noGoodAnswer(e) {
    return !(e && e.status) || (e.status >= 500 && !e.said);
  }

  // KAN-645: a refusal that names the task on this PC's desktop gets a link to it, after its words.
  function linkRefusal(node, e) {
    if (!e || !e.runId) return;
    var a = el("a", "", "Open that task");
    a.href = "/app/runs/" + encodeURIComponent(e.runId);
    a.addEventListener("click", function (ev) {
      if (ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.button !== 0) return;
      ev.preventDefault();
      navigate(a.getAttribute("href"));
    });
    node.appendChild(document.createTextNode(" "));
    node.appendChild(a);
  }

  // An alert cannot hold that link, so on a task's page such a refusal shows in the line by the message box.
  function noteRefusal(runId, e) {
    if (!e || !e.runId || runId !== currentRunId) return false;
    var note = $("message-note");
    sentStep = null; // the next draw must not take it away
    note.textContent = e.detail;
    linkRefusal(note, e);
    note.hidden = false;
    return true;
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
          var other = body !== unread && body && typeof body.run_id === "string" ? body.run_id : "";
          throw new ApiError(res.status, said || ("Request failed (" + res.status + ")"), said, other);
        }
        if (body !== unread) return body;
        if (init.method !== "GET") throw new ApiError(0, "");
        return null;
      });
    });
  }

  // ---- settings kept on this computer ----
  function loadSettings() {
    var s = { mode: "", maxSteps: 25, model: "", tools: {} };
    try {
      var saved = JSON.parse(localStorage.getItem(SETTINGS_NAME) || "{}");
      if (typeof saved.mode === "string" && ["", "ask", "risky", "auto"].indexOf(saved.mode) >= 0) s.mode = saved.mode;
      var n = parseInt(saved.maxSteps, 10);
      if (n >= 1 && n <= 200) s.maxSteps = n;
      if (typeof saved.model === "string") s.model = saved.model;
      var tools = saved.tools || {};
      Object.keys(tools).forEach(function (id) { if (typeof tools[id] === "boolean") s.tools[id] = tools[id]; });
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
    var pair = comparePath();
    toggleSettings(false);
    stopRunWork();
    closePicker();
    closeRedo();
    if (id !== openWhenOver) openWhenOver = null; // the person went elsewhere
    if (pair) showCompare(pair.id, pair.other);
    else {
      leaveCompare();
      if (id) showRun(id); else showHome();
    }
    renderSidebarCurrent();
    setSidebar(false); // closes the list where it lies over the page; on a wide screen it stays
  }

  // ---- header ----
  function setPill(text, kind) {
    var pill = $("status-pill");
    pill.hidden = !text;
    setText(pill, text || "");
    setText($("large-state"), text || "");
    pill.className = "pill" + (kind ? " " + kind : "");
  }

  function setHeaderForHome() {
    $("app").classList.add("on-home");
    $("run-title").hidden = true;
    $("run-model").hidden = true;
    $("run-limit-note").hidden = true;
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
    var classes = { working: "work-now", needs_you: "wait" };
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

  // Said on the "Tasks" button that stands for the list on a narrow screen, and on the history button.
  function renderWaiting() {
    var waiting = waitingRuns();
    var n = waiting.length;
    $("waiting-count").hidden = !n;
    setText($("waiting-count"), !n ? "" : n + (n === 1 ? " needs you" : " need you"));
    // On a task page the list is closed: its button says when another task waits.
    var others = waiting.filter(function (r) { return r.run_id !== currentRunId; }).length;
    $("history-dot").hidden = !others;
    var name = "Task history"
      + (!others ? "" : others === 1 ? ", 1 task needs you" : ", " + others + " tasks need you");
    $("history-btn").setAttribute("aria-label", name);
    $("history-btn").setAttribute("title", name);
  }

  // ---- the day a task was last touched, in this computer's own time zone (KAN-628) ----
  var WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
  var MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December"];

  // ``seconds`` is the server's updated_at. A row without one gets no heading.
  function dayLabel(seconds, now) {
    if (typeof seconds !== "number") return "";
    var when = new Date(seconds * 1000);
    // Whole calendar days, not 24 hour spans: rounding takes up the hour a clock change adds or removes.
    var ago = Math.round((new Date(now.getFullYear(), now.getMonth(), now.getDate())
      - new Date(when.getFullYear(), when.getMonth(), when.getDate())) / 86400000);
    if (ago <= 0) return "Today";
    if (ago === 1) return "Yesterday";
    if (ago < 7) return WEEKDAYS[when.getDay()];
    return when.getDate() + " " + MONTHS[when.getMonth()]
      + (when.getFullYear() === now.getFullYear() ? "" : " " + when.getFullYear());
  }

  // Redrawn only when something changed; keyboard focus stays on the same task.
  function renderSidebar() {
    renderWaiting();
    var now = new Date();
    var rows = recentRuns.slice(0, 20).map(function (run) {
      var line = statusLine(run);
      // A row shows one word at most; its whole state line is in its title and its name.
      var word = run.state === "needs_you" ? "Needs you" : run.state === "working" ? "Working" : "";
      // The day is part of the signature, so the groups turn over at midnight with no new run.
      return { id: run.run_id, intent: run.intent, text: line.text, cls: line.cls, word: word,
        day: dayLabel(run.updated_at, now) };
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
      var day = "";
      rows.forEach(function (row) {
        if (row.day && row.day !== day) box.appendChild(el("h2", "r-day", row.day));
        day = row.day;
        var a = el("a");
        a.href = "/app/runs/" + encodeURIComponent(row.id);
        a.dataset.runId = row.id;
        a.title = row.text;
        a.appendChild(el("span", "r-intent", row.intent));
        a.appendChild(el("span", "r-status sr-only", row.text));
        if (row.word) {
          var word = el("span", "r-word " + row.cls, row.word);
          word.setAttribute("aria-hidden", "true"); // the line before it already says so
          a.appendChild(word);
        }
        a.addEventListener("click", function (ev) {
          if (ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.button !== 0) return;
          ev.preventDefault();
          // Back to the open task from Settings or from the history: it is still there, typed words and all.
          if (row.id === currentRunId && ($("app").classList.contains("in-settings") || $("app").classList.contains("history"))) {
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
      if (!elsewhere && links[i].dataset.runId === (compared ? compared.id : currentRunId)) links[i].setAttribute("aria-current", "page");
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

  // The list is beside Home on a wide screen. On a task page it opens over the page from the rail, and on a
  // narrow screen it takes the place of the page.
  function isWide() { return window.matchMedia(WIDE).matches; }

  function setSidebar(open) {
    var wide = isWide();
    var onTask = !$("app").classList.contains("on-home");
    var side = $("sidebar");
    var history = wide && onTask && open;
    var hide = (!wide || onTask) && !open;
    var had = hide && !side.hidden && side.contains(document.activeElement);
    side.hidden = hide;
    $("app").classList.toggle("history", history);
    $("scrim").hidden = $("side-close").hidden = !history;
    $("work").inert = $("rail").inert = history;
    $("history-btn").setAttribute("aria-expanded", history ? "true" : "false");
    $("sidebar-toggle").setAttribute("aria-expanded", !wide && open ? "true" : "false");
    setText($("toggle-text"), !wide && open ? "Close" : "Your tasks");
    if (had) $(wide ? "history-btn" : "sidebar-toggle").focus();
    if (!open) showUnseenCard();
  }

  function closeHistory() {
    setSidebar(false);
    $("history-btn").focus();
  }

  // Settings is a page in the work area. Home or the run stay as they are underneath, hidden by CSS only.
  var settingsScroll = 0;

  function toggleSettings(open, back) {
    var panel = $("settings-panel");
    var was = !panel.hidden;
    if (!open && !was) return;
    // First: a work area that is not shown cannot be scrolled, and one behind the history cannot be used.
    if (open && (!isWide() || $("app").classList.contains("history"))) setSidebar(false);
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
    // Where the list is closed, the button went with it.
    if (back) $(!isWide() ? "sidebar-toggle" : $("sidebar").hidden ? "history-btn" : "settings-btn").focus();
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
    else if (nowhere(focused) && box.pressedActs === acts) held = box.pressedKey; // a button turned off drops the focus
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
    lateFocus({ at: focused, acts: acts }, next || $("task-input"), { preventScroll: true }); // the redraw took it
  }

  // Called before a pressed button is turned off, so the redraw that follows still knows where the person was.
  function rememberPress(box, button) {
    if (document.activeElement !== button) return;
    box.pressedKey = button.dataset.focusKey;
    box.pressedActs = acts;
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
    var other = cutOff.error && cutOff.refused ? cutOff.refused.runId : "";
    var sig = JSON.stringify([cutOff.runs, Object.keys(cutOff.resuming), cutOff.error, other]);
    if (sig === cutOff.shown) return;
    cutOff.shown = sig;
    $("interrupted").hidden = !cutOff.runs.length && !cutOff.error;
    $("interrupted-error").textContent = cutOff.error;
    if (other) linkRefusal($("interrupted-error"), cutOff.refused);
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
    if (cutOff.resuming[runId] || !claim(runId)) return;
    cutOff.resuming[runId] = true;
    rememberPress($("interrupted-list"), button);
    button.disabled = true;
    cutOff.error = "";
    cutOff.refused = null;
    renderInterrupted();
    postResume(runId).then(function () {
      release(runId);
      delete cutOff.resuming[runId];
      cutOff.token += 1; // a list read before the resume would bring the run back
      cutOff.runs = cutOff.runs.filter(function (r) { return r.run_id !== runId; });
      renderInterrupted();
      refreshRuns();
      if (currentRunId === null && !compared) navigate("/app/runs/" + encodeURIComponent(runId));
    }).catch(function (e) {
      release(runId);
      delete cutOff.resuming[runId];
      if (!(e && e.status === 401)) {
        cutOff.error = resumeProblem(e);
        cutOff.refused = e;
        if (currentRunId !== null) tell(runId, cutOff.error); // Home, which holds that line, is not on screen
      }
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

  // The same words for a saved task and for a task's own page (KAN-639).
  function toolsWords(on, changed) {
    return on + (on === 1 ? " tool on" : " tools on") + (changed ? ", " + changed + " changed" : "");
  }

  function scheduleText(item) {
    var parts = [item.next_at ? "Next: " + whenText(item.next_at) : "Done"];
    if (item.repeat === "weekly") parts.push("every week");
    if (item.model) parts.push("Model: " + modelName(item.model));
    if (item.tools_on !== undefined) parts.push(toolsWords(item.tools_on, item.tools_changed));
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
    function refuse(problem) {
      if (intent) setOptions(true); // what is wrong is put right in there
      err.textContent = problem;
      err.hidden = false;
    }
    if (!intent) { refuse("Type a task first."); return; }
    var env = document.querySelector('input[name="env"]:checked').value;
    var body = {
      intent: intent, environment: env, max_steps: settings.maxSteps, at: $("schedule-at").value,
      repeat: $("schedule-weekly").checked ? "weekly" : "once"
    };
    if (settings.mode) body.permission_mode = settings.mode;
    var model = sentModel(env, true);
    if (model) body.model = model;
    var picked = pickedModel;
    var choice = Object.assign({}, toolChoice());
    var attached = given.files.length || given.folder;
    var other = !body.at ? "Pick a date and time."
      : attached ? "Files and folders cannot be scheduled. Remove them, or untick Run it later."
      : $("review-plan").checked ? "A scheduled task cannot show its plan first. Untick one of the two."
      : modelProblem(env);
    withTools(body, choice, "Scheduling", "nothing was scheduled. Press Schedule again.", function (rows) {
      var problem = toolsProblem(attached, rows, choice) || other;
      if (problem) { refuse(problem); return; }
      var picks = sentTools(rows, choice);
      if (picks) body.abilities = picks;
      postSchedule(body, intent, picked);
    });
  }

  function postSchedule(body, intent, picked) {
    var err = $("home-error");
    var send = $("send");
    send.disabled = true;
    send.textContent = send.title = "Scheduling";
    api("/app/api/schedules", { method: "POST", body: body }).then(function (item) {
      send.disabled = false;
      if (pickedModel === picked) pickedModel = "";
      renderOptions();
      if ($("task-input").value.trim() === intent) $("task-input").value = "";
      renderOptions();
      clearAgain();
      renderOptions(); // the list is the person's own again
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
      if (!given.on && toolChoice().task_files !== true) { given.files = []; given.folder = null; }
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
    $("task-files").hidden = !filesOn();
    if (!filesOn()) setAddMenu(false);
    var list = $("file-chips");
    list.textContent = "";
    given.files.forEach(function (item) {
      list.appendChild(fileChip(item.file.name, function () {
        given.files = given.files.filter(function (other) { return other !== item; });
        renderGiven();
        $("add-btn").focus();
      }));
    });
    if (given.folder) {
      list.appendChild(fileChip(given.folder.path, function () {
        given.folder = null;
        renderGiven();
        $("add-btn").focus();
      }));
    }
    list.hidden = !list.firstChild;
    $("upload-btn").disabled = !!given.folder;
    $("folder-btn").disabled = given.files.length > 0;
    renderOptions();
  }

  // The "+" menu. A refresh leaves it as it is: only the person, a new page or files being off close it.
  function setAddMenu(open) {
    $("add-menu").hidden = !open;
    $("add-btn").setAttribute("aria-expanded", open ? "true" : "false");
  }

  function closeAddMenu() {
    setAddMenu(false);
    $("add-btn").focus();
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
    var mark = markKeyboard();
    $("folder-use").disabled = true;
    $("folder-error").hidden = true;
    var query = path ? "?path=" + encodeURIComponent(path) : "";
    // Where the server has files off, the person has switched them on for this task (KAN-639).
    if (!given.on) query += (query ? "&" : "?") + "for_task=true";
    api("/app/api/folders" + query).then(function (listing) {
      if (token !== picker.token) return;
      showListing(listing);
      lateFocus(mark, $("folder-path"));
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
    $("add-btn").focus();
  }

  // A modal dialog still lets Tab step out to the browser itself: wrap it at both ends.
  function wrapTab(ev) {
    if (ev.key !== "Tab") return;
    var stops = Array.prototype.slice.call(ev.currentTarget.querySelectorAll("a[href], input, button:not(:disabled), textarea"))
      // not a hidden one, nor a text area that Tab skips
      .filter(function (node) { return node.getClientRects().length > 0 && !(node.tagName === "TEXTAREA" && node.tabIndex < 0); });
    var edge = ev.shiftKey ? stops[0] : stops[stops.length - 1];
    if (document.activeElement !== edge) return;
    ev.preventDefault();
    stops[ev.shiftKey ? stops.length - 1 : 0].focus();
  }

  function initTaskFiles() {
    $("add-btn").addEventListener("click", function () {
      var open = $("add-menu").hidden;
      setAddMenu(open);
      if (open) $($("upload-btn").disabled ? "folder-btn" : "upload-btn").focus();
    });
    $("upload-btn").addEventListener("click", function () { closeAddMenu(); $("file-input").click(); });
    $("file-input").addEventListener("change", addFiles);
    $("folder-btn").addEventListener("click", function () { closeAddMenu(); openPicker(); });
    // Tabbing out of the menu closes it, and so does a click elsewhere, which keeps what it gave the keyboard to.
    $("task-files").addEventListener("focusout", function (ev) {
      if (ev.relatedTarget && !$("task-files").contains(ev.relatedTarget)) setAddMenu(false);
    });
    document.addEventListener("click", function (ev) {
      if ($("add-menu").hidden || $("task-files").contains(ev.target)) return;
      setAddMenu(false);
      if (nowhere(document.activeElement)) $("add-btn").focus();
    });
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
    renderRunTools(run); // with what else the task was given (KAN-639)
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
      learnTools((body && body.abilities) || null);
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

  function optionOf(choice, id) { return choice.options.filter(function (o) { return o.id === id; })[0]; }

  // Offered and usable: a company with no key saved is listed, greyed out, and never picked for the person.
  function offers(choice, id) {
    var found = optionOf(choice, id);
    return !!found && found.available !== false;
  }

  // A saved model that cannot be used there is left out, never sent.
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
    var text = o.name + ", " + (known
      ? priceText(o.input_usd) + " in and " + priceText(o.output_usd) + " out per million tokens" : "price not known");
    if (known && o.long) {
      text += ", " + priceText(o.long.input_usd) + " and " + priceText(o.long.output_usd)
        + " above " + o.long.above.toLocaleString("en-US") + " tokens";
    }
    return text;
  }

  // Rebuilt only when the choices change: a refresh must not close an open list or move the keyboard.
  function fillSelect(select, items, value) {
    var sig = JSON.stringify(items);
    if (select.itemsShown !== sig) {
      select.itemsShown = sig;
      select.textContent = "";
      var groups = {};
      items.forEach(function (item) {
        var option = el("option", "", item.text);
        option.value = item.value;
        option.disabled = !!item.disabled;
        var parent = select;
        if (item.group) {
          parent = groups[item.group];
          if (!parent) {
            parent = groups[item.group] = el("optgroup");
            parent.label = item.group;
            select.appendChild(parent);
          }
        }
        parent.appendChild(option);
      });
      select.value = value;
    } else if (select.value !== value) {
      select.value = value;
    }
  }

  // A company with no key says so in its group's name; how to add one is said under Settings.
  function modelItem(o) {
    var off = o.available === false;
    return { value: o.id, text: modelText(o), group: o.company && o.company + (off ? " (no key saved, see Settings)" : ""),
      disabled: off };
  }

  function screenOnlyWords(o) {
    return o.name + " works from the screen only, so it cannot use attached files or a folder."
      + " Remove them or pick a Gemini model.";
  }

  // Why a new task cannot start on the model shown, or "".
  function modelProblem(env) {
    var choice = choiceFor(env);
    var picked = choice && optionOf(choice, taskModel(env));
    if (!picked) return "";
    if (picked.available === false) return picked.name + " has no key saved, so this task cannot start.";
    return picked.screen_only && (given.files.length || given.folder) ? screenOnlyWords(picked) : "";
  }

  // Why the model saved in Settings is not used, or "". Said under Settings and at the task box's picker, for
  // the ``choices`` shown there: a saved model that is itself a default has no default to be passed over for.
  function savedGone(choices) {
    if (!settings.model) return "";
    var saved = allModels().filter(function (o) { return o.id === settings.model; })[0];
    if (saved && saved.available !== false) return "";
    var isDefault = choices.some(function (c) { return c && c.default === settings.model; });
    return (saved ? saved.name + " has no key saved" : settings.model + " is no longer offered")
      + (isDefault ? "." : ", so the default is used.");
  }

  // The line under the picker: why the saved model is not the one shown, then about the one shown.
  function modelNote(env, choice, picked) {
    var picks = pickedModel && offers(choice, pickedModel);
    // "Run again" of a task on that same model says it in its own note.
    var said = again && again.run.model && !again.run.model.offered && again.run.model.id === settings.model;
    // It can also be usable for the other kind of task only: a model set as that one's default.
    var passed = savedGone([choice]) || (settings.model && !optionOf(choice, settings.model)
      ? modelName(settings.model) + " is not offered for " + env + " tasks, so the default is used." : "");
    return [picks || said ? "" : passed, shownNote(picked)].filter(Boolean).join(" ");
  }

  // About the model shown: how to add its key when it cannot be used, else that it works from the screen only.
  function shownNote(picked) {
    if (!picked) return "";
    if (picked.available === false) return picked.add_key || "";
    if (!picked.screen_only) return "";
    return given.files.length || given.folder ? screenOnlyWords(picked) : picked.name + " works from the screen only.";
  }

  function showNote(id, words) {
    $(id).hidden = !words;
    setText($(id), words);
  }

  function renderModelOption(env) {
    var choice = choiceFor(env);
    $("model-opt").hidden = !choice;
    showNote("model-note", choice ? modelNote(env, choice, optionOf(choice, taskModel(env))) : "");
    if (!choice) return;
    fillSelect($("model-select"), choice.options.map(function (o) {
      var item = modelItem(o);
      if (o.id === choice.default) item.text += ", default";
      return item;
    }), taskModel(env));
    // Closed, the control shows the name only; the price and "default" are in its list and its description,
    // without the name, which a screen reader has already read as the picked value.
    var picked = optionOf(choice, taskModel(env));
    if (!picked) return;
    setText($("model-name"), String(picked.name));
    $("model-select").title = modelText(Object.assign({}, picked, { name: "" })).replace(/^, /, "")
      + (picked.id === choice.default ? ", default" : "");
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
    var gone = savedGone([browser, desktop]);
    fillSelect($("set-model"), [{ value: "", text: usual }].concat(models.map(modelItem)),
      gone ? "" : settings.model);
    showNote("set-model-gone", gone);
    showNote("set-model-add", (browser || desktop).add_key || "");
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
    var picked = optionOf(choice, followModelId(choice));
    var add = picked && picked.available === false ? " " + picked.add_key : "";
    setText($("follow-model-note"), lastRun.model.name
      + (lastRun.model.add_key ? " has no key saved." : " is no longer offered.")
      + " Pick a model for this follow-up." + add);
    fillSelect($("follow-model"), choice.options.map(modelItem), followModelId(choice));
  }

  // ---- what a task sends of the tools list (KAN-639) ----
  // ``base`` is the server's list per environment for its own model and "Ask me", ``asked`` the lists judged for
  // another one. ``again`` is what "Run again" filled in, until the person changes the list.
  var tools = { base: null, sig: "", asked: {}, again: null, note: "" };
  function envPicked() {
    var radio = document.querySelector('input[name="env"]:checked');
    return radio ? radio.value : "browser";
  }

  // What a list must be judged for: "" for the server's own list, else the query that asks for another.
  function queryFor(env, model, mode) {
    var parts = [];
    var choice = choiceFor(env);
    if (model && !(choice && model === choice.default)) parts.push("model=" + encodeURIComponent(model));
    if (mode && mode !== server.mode) parts.push("permission_mode=" + encodeURIComponent(mode));
    return parts.join("&");
  }

  function toolsQuery(env) { return queryFor(env, choiceFor(env) ? taskModel(env) : "", settings.mode); }

  // One request for each environment and query; one that fails is forgotten, so it is asked again.
  function askTools(env, query) {
    var key = env + "&" + query;
    if (tools.asked[key]) return tools.asked[key];
    var asked = tools.asked[key] = { rows: null };
    asked.load = api("/app/api/defaults" + (query ? "?" + query : "")).then(function (body) {
      var rows = body && body.abilities && body.abilities[env];
      if (!rows) throw new Error("no tools list");
      asked.rows = rows;
      if (tools.asked[key] === asked) { renderOptions(); renderGiven(); }
      return rows;
    });
    asked.load.catch(function () { if (tools.asked[key] === asked) delete tools.asked[key]; });
    return asked;
  }

  function learnTools(base) {
    var sig = JSON.stringify(base);
    if (sig === tools.sig) return;
    tools.sig = sig;
    tools.base = base;
    tools.asked = {};
  }

  // The rows for the environment, model and "Ask me" shown; the last ones read while another list is on its way.
  function toolRows() {
    if (!tools.base) return null;
    var env = envPicked();
    var base = tools.base[env];
    if (!base) return null;
    var query = toolsQuery(env);
    if (!query) return base;
    return askTools(env, query).rows || tools.shown || base;
  }

  // ``go`` with the list judged for what ``body`` sends, never another model's (``toolRows`` shows the last one
  // read while the next is on its way). Where the person changed a switch and that list is not in hand, the button
  // waits for it; if it cannot be read, nothing is sent.
  function withTools(body, choice, waiting, nothing, go) {
    var env = body.environment, query = queryFor(env, body.model, body.permission_mode);
    var rows = query ? (tools.asked[env + "&" + query] || {}).rows : tools.base && tools.base[env];
    if (rows || !Object.keys(choice).length) { go(rows); return; }
    var send = $("send");
    send.disabled = true;
    send.textContent = send.title = waiting;
    function done() {
      send.disabled = false;
      renderOptions();
    }
    askTools(env, query).load.then(function (read) {
      done();
      go(read);
    }, function (e) {
      done();
      if (e && e.status === 401) return;
      $("home-error").textContent = "Operon couldn't read the tools for this task, so " + nothing;
      $("home-error").hidden = false;
    });
  }

  function toolChoice() { return tools.again || settings.tools || {}; }

  function toolRow(rows, id) { return (rows || []).filter(function (row) { return row.id === id; })[0]; }

  function toolOn(row, choice) {
    if (row.locked) return row.on;
    if (!row.available) return false;
    return choice[row.id] === undefined ? row.on : choice[row.id];
  }

  // Only what the person changed and the server will take; null sends nothing.
  function sentTools(rows, choice) {
    rows = rows || toolRows();
    choice = choice || toolChoice();
    var sent = {}, any = false;
    Object.keys(choice).forEach(function (id) {
      var row = toolRow(rows, id);
      if (rows && !(row && row.available && !row.locked && choice[id] !== row.on)) return;
      sent[id] = choice[id];
      any = true;
    });
    return any ? sent : null;
  }

  // Whether this task may be given files or a folder: the server's setting, unless the person changed the row.
  // What the task asks for, before a list says whether its model can have it.
  function filesWanted(choice) { return choice.task_files === undefined ? given.on : choice.task_files; }

  function filesOn(rows, choice) {
    choice = choice || toolChoice();
    var row = toolRow(rows || toolRows(), "task_files");
    return row && !row.available ? given.on : filesWanted(choice);
  }

  function toolsProblem(attached, rows, choice) {
    if (attached === undefined) attached = given.files.length || given.folder;
    return attached && !filesOn(rows, choice)
      ? "\u201cUse my files or a folder\u201d is off in Tools. Turn it on, or remove what is attached." : "";
  }

  // ---- options of a new task ----
  var optionsShown = ""; // what the Options button says now
  var MODE_WORDS = { risky: "before risky steps", ask: "before every step", auto: "never" };

  function desktopLabel() {
    if (server.environment === null) return "A desktop";
    return server.environment === "live" ? "This PC's desktop" : "A separate desktop, not this PC";
  }

  // What is not on its usual setting, so a closed Options button hides nothing. "Never" is always said.
  // The model and what is attached are in sight in the task box, so the button does not repeat them.
  function changedOptions() {
    var parts = [];
    function add(text, cls) { parts.push({ text: text, cls: cls || "" }); }
    if (document.querySelector('input[name="env"]:checked').value === "desktop") add("Works in: " + desktopLabel());
    var shown = settings.mode || server.mode;
    if (!shown) add("Ask me: not known yet");
    else if (shown === "auto") add("Ask me: never", "warn");
    else if (shown !== server.mode) add("Ask me: " + MODE_WORDS[shown]);
    if ($("review-plan").checked) add("Plan first");
    if ($("schedule-on").checked) {
      var at = $("schedule-at").value;
      add(at ? "Runs " + whenText(at) + ($("schedule-weekly").checked ? ", every week" : "") : "Runs later, no time picked");
    }
    return parts;
  }

  // The task box is as tall as its words, up to its CSS max-height, after which it scrolls. Measured again
  // only when the words or the width change, so a refresh moves nothing.
  function growTask() {
    var box = $("task-input");
    var sig = box.value + "|" + box.clientWidth;
    if (!box.style || box.grownFor === sig || !box.scrollHeight) return; // no layout: the page is not shown
    var main = $("main");
    var scrolled = [main.scrollTop, box.scrollTop];
    box.style.height = "auto";
    box.style.height = box.scrollHeight + "px";
    main.scrollTop = scrolled[0];
    box.scrollTop = scrolled[1];
    box.grownFor = sig;
  }

  function renderOptions() {
    growTask(); // Run again, a sent task and a new page all come through here
    var later = $("schedule-on").checked;
    var at = $("schedule-at").value;
    $("schedule-fields").hidden = !later;
    if (!$("send").disabled) $("send").textContent = $("send").title = sendLabel();
    $("schedule-line").hidden = !later;
    setText($("schedule-line"), !later ? "" : !at ? "Pick a date and time in Options."
      : "This task will run on " + whenText(at) + ($("schedule-weekly").checked ? " and every week after that" : "")
        + ". Operon must be running then.");
    $("desktop-label").textContent = desktopLabel();
    renderModelOption(document.querySelector('input[name="env"]:checked').value);
    renderTools();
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
    renderOptions();
  }

  // ---- the tools list (KAN-639) ----
  var TOOLS_FOOT = "For your next task. Safety checks and spending limits always stay on.";
  var TOOL_WARNINGS = { run_shell: "Can change or delete things on this computer.",
    secrets: "It still asks on sites you have not allowed." };
  var TOOL_ICONS = {
    structure_read: "M4 6h10M4 12h10M4 18h10M18 6h2M18 12h2M18 18h2", zoom: "M11 4a7 7 0 100 14 7 7 0 000-14M16 16l5 5M11 8v6M8 11h6",
    settle_detect: "M12 3a9 9 0 100 18 9 9 0 000-18M12 7v5l3 2", change_note: "M13 3L5 13h6l-1 8 8-11h-6z",
    smart_capture: "M4 5h16v14H4zM10 9l5 3-5 3z", structure: "M5 4l13 6-6 2-2 6z",
    fresh_look: "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12M12 9a3 3 0 100 6 3 3 0 000-6",
    focus_guard: "M4 5h16v14H4zM4 9h16M8 14l2 2 4-4", batch_hint: "M5 5l6 7-6 7M13 5l6 7-6 7",
    ask_user: "M4 5h16v11H9l-5 4zM10 9a2 2 0 113 2c-1 .5-1 1-1 1", running_plan: "M5 6l1 1 2-2M5 12l1 1 2-2M5 18l1 1 2-2M12 6h7M12 12h7M12 18h7",
    subtask_planner: "M12 4a3 3 0 100 6 3 3 0 000-6M6 15a3 3 0 100 6 3 3 0 000-6M18 15a3 3 0 100 6 3 3 0 000-6M10.500 9.500L7.500 15M13.500 9.500l3 5.500",
    stuck_model: "M12 3a9 9 0 100 18 9 9 0 000-18M9.500 9.500a2.500 2.500 0 114 2c-1 .7-1.500 1-1.500 2M12 17v.01",
    loop_flag: "M4 12a8 8 0 0114-5l2 2M20 4v5h-5M20 12a8 8 0 01-14 5l-2-2M4 20v-5h5",
    lessons: "M9 18h6M10 21h4M12 3a6 6 0 00-4 10c1 1 1 2 1 2h6s0-1 1-2a6 6 0 00-4-10",
    done_check: "M12 3a9 9 0 100 18 9 9 0 000-18M8 12l3 3 5-6", done_proof: "M9 3h6v3H9zM15 5h4v16H5V5h4M9 14l2 2 4-4",
    intent_check: "M12 3l8 3v6c0 5-4 8-8 9-4-1-8-4-8-9V6z", read_file: "M14 3H6v18h12V7zM14 3v4h4M9 12h6M9 16h6",
    list_dir: "M3 6h6l2 2h10v11H3z", write_file: "M4 20l1-4L16 5l3 3L8 19zM13 8l3 3",
    http_get: "M12 3a9 9 0 100 18 9 9 0 000-18M3 12h18M12 3c3 3 3 15 0 18M12 3c-3 3-3 15 0 18", run_shell: "M4 5h16v14H4zM8 10l2 2-2 2M13 14h3",
    task_files: "M20 11l-8 8a5 5 0 01-7-7l8-8a3 3 0 015 5l-8 8a1 1 0 01-2-2l7-7", browser_profile: "M12 4a4 4 0 100 8 4 4 0 000-8M4 21c0-4 4-6 8-6s8 2 8 6",
    secrets: "M8 10a5 5 0 100 10 5 5 0 000-10M12 11l8-8M17 6l3 3"
  };

  // One change, by the person: it becomes their kept choice. A change back to the server's setting is forgotten.
  function setTools(wanted) {
    var rows = toolRows();
    var next = Object.assign({}, toolChoice());
    wanted.forEach(function (pair) {
      var id = pair[0], on = pair[1], row = toolRow(rows, id);
      if (row && row.on === on) delete next[id]; else next[id] = on;
    });
    keepTools(next);
  }

  function keepTools(choice) {
    tools.again = null;
    settings.tools = choice;
    saveSettings(settings);
    renderOptions();
    renderGiven();
  }

  function setTool(id, on) {
    var wanted = [[id, on]];
    if (id === "structure" && on) wanted.push(["structure_read", true]); // clicking by name reads the names too
    if (id === "structure_read" && !on) wanted.push(["structure", false]);
    tools.note = "";
    setTools(wanted);
  }

  function toolIcon(id) {
    var svg = $("tools-btn").querySelector("svg").cloneNode(true); // the same size and line as the button's
    svg.firstElementChild.setAttribute("d", TOOL_ICONS[id] || "M12 5v14M5 12h14");
    return svg;
  }

  // Built once: a refresh only moves the switches, so the keyboard and the scroll stay where they are.
  // The same rows for Home's list and the "Run again with changes" box (KAN-640), whose ids have a ``prefix``.
  function buildTools(box, rows, prefix, change) {
    var sig = rows.map(function (row) { return row.id; }).join(",");
    if (box.built === sig) return;
    box.built = sig;
    box.textContent = "";
    var group = "";
    rows.forEach(function (row) {
      if (row.group !== group) { group = row.group; box.appendChild(el("h3", "", group)); }
      var label = el("label", "tool-row");
      label.setAttribute("data-id", row.id);
      label.appendChild(toolIcon(row.id));
      var name = el("span", "tool-name", row.name);
      if (row.costs_extra) name.appendChild(el("span", "tool-tag", "costs extra"));
      label.appendChild(name);
      var input = el("input");
      input.type = "checkbox";
      input.id = prefix + "tool-" + row.id;
      input.setAttribute("role", "switch");
      input.setAttribute("aria-label", row.name);
      input.setAttribute("aria-describedby", prefix + "tool-about-" + row.id);
      input.addEventListener("change", function () { change(row.id, input.checked); });
      label.appendChild(input);
      var about = el("small");
      about.id = prefix + "tool-about-" + row.id;
      label.appendChild(about);
      box.appendChild(label);
    });
  }

  // The warning, or what else it needs, under a row that is on.
  function toolExtra(row, rows, choice) {
    function off(id) { var other = toolRow(rows, id); return !other || !toolOn(other, choice); }
    var words = TOOL_WARNINGS[row.id] || "";
    var needs = row.id === "run_shell" ? off("intent_check") : row.id === "task_files"
      ? off("read_file") || off("list_dir") : row.id === "zoom";
    if (row.note && needs) words = words ? words + " " + row.note : row.note;
    return words;
  }

  function renderTools() {
    var rows = toolRows();
    $("tools-wrap").hidden = !rows;
    if (!rows) return;
    tools.shown = rows;
    var choice = toolChoice();
    buildTools($("tools-rows"), rows, "", setTool);
    var count = paintTools(rows, choice, "");
    setText($("tools-count"), String(count));
    $("tools-btn").setAttribute("aria-label", "Tools, " + count + " on");
    $("tools-normal").disabled = !Object.keys(choice).length;
    setText($("tools-foot"), tools.note || TOOLS_FOOT);
  }

  // Moves the switches to ``choice`` over the rows' own values; how many are on.
  function paintTools(rows, choice, prefix) {
    var count = 0;
    rows.forEach(function (row) {
      var input = $(prefix + "tool-" + row.id), about = $(prefix + "tool-about-" + row.id), on = toolOn(row, choice);
      if (on) count += 1;
      input.checked = on;
      input.disabled = row.locked || !row.available;
      input.parentNode.className = "tool-row" + (input.disabled ? " no" : "");
      var words = input.disabled ? row.why_not || "" : row.says;
      var extra = !input.disabled && on ? toolExtra(row, rows, choice) : "";
      if (about.shown === words + "|" + extra) return;
      about.shown = words + "|" + extra;
      about.textContent = words;
      if (extra) { about.appendChild(el("span", "", " ")); about.appendChild(el("em", "", extra)); }
    });
    return count;
  }

  // Below the button, or beside it where there is no room below.
  function placeTools() {
    var list = $("tools-list");
    if (list.hidden) return;
    var at = $("tools-btn").getBoundingClientRect();
    var height = Math.min(640, window.innerHeight - 32);
    var top = at.bottom + 8, left = at.left;
    if (top + height > window.innerHeight - 16) { top = window.innerHeight - 16 - height; left = at.right + 8; }
    list.style.height = height + "px";
    list.style.top = top + "px";
    list.style.left = Math.max(16, Math.min(left, window.innerWidth - list.offsetWidth - 16)) + "px";
  }

  function showTools(open) {
    $("tools-list").hidden = !open;
    $("tools-btn").setAttribute("aria-expanded", open ? "true" : "false");
    if (!open) tools.note = "";
    renderTools();
    placeTools();
  }

  function initTools() {
    $("tools-btn").addEventListener("click", function () { showTools($("tools-list").hidden); });
    $("tools-all-on").addEventListener("click", function () {
      tools.note = "Run commands and Use saved passwords stay as they were. Turn those on yourself.";
      setTools((toolRows() || []).filter(function (row) { return !TOOL_WARNINGS[row.id]; })
        .map(function (row) { return [row.id, true]; }));
    });
    $("tools-all-off").addEventListener("click", function () {
      tools.note = "";
      setTools((toolRows() || []).map(function (row) { return [row.id, false]; }));
    });
    $("tools-normal").addEventListener("click", function () {
      tools.note = "";
      keepTools({});
      $("tools-all-on").focus(); // the pressed button is now off
    });
    // Tabbing out closes it, and so does a press elsewhere.
    $("tools-wrap").addEventListener("focusout", function (ev) {
      if (ev.relatedTarget && !$("tools-wrap").contains(ev.relatedTarget)) showTools(false);
    });
    document.addEventListener("pointerdown", function (ev) {
      if (!$("tools-list").hidden && !$("tools-wrap").contains(ev.target)) showTools(false);
    });
    window.addEventListener("resize", placeTools);
    $("main").addEventListener("scroll", placeTools);
    $("run-tools").addEventListener("click", function () {
      var open = $("run-tools-used").hidden;
      $("run-tools-used").hidden = !open;
      $("run-tools").setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  // The task page's one line, only for a task whose abilities were chosen.
  function renderRunTools(run) {
    var button = $("run-tools"), box = $("run-tools-used");
    var on = run && run.abilities;
    if (!on && !button.shown) return; // no task so far had a line
    var sig = JSON.stringify(on ? [run.run_id, on, run.abilities_changed, run.model && run.model.name] : null);
    if (button.shown === sig) return;
    button.shown = sig;
    button.hidden = !on;
    box.hidden = true;
    button.setAttribute("aria-expanded", "false");
    box.textContent = "";
    if (!on) return;
    var changed = run.abilities_changed || [];
    var words = toolsWords(on.length, changed.length);
    setText(button, (run.model && run.model.name ? run.model.name + " \u00b7 " : "") + words);
    function part(title, names) {
      if (!names.length) return;
      var p = box.appendChild(el("p"));
      p.appendChild(el("strong", "", title));
      p.appendChild(el("span", "", names.join(", ")));
    }
    function names(want) {
      return changed.filter(function (c) { return c.on === want; }).map(function (c) { return c.name; });
    }
    var turnedOn = names(true);
    part("You turned on", turnedOn);
    part("You turned off", names(false));
    var rest = on.filter(function (name) { return turnedOn.indexOf(name) < 0; });
    part(changed.length ? "Also on" : "On", rest.length || box.firstChild ? rest : ["Nothing"]);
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
    $("add-menu").hidden = true;
    $("add-btn").setAttribute("aria-expanded", "false");
    showTools(false);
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
    var env = document.querySelector('input[name="env"]:checked').value;
    var body = { intent: intent, environment: env, max_steps: settings.maxSteps };
    if (settings.mode) body.permission_mode = settings.mode;
    if ($("review-plan").checked) body.review_plan = true;
    var model = sentModel(env);
    if (model) body.model = model;
    var picked = pickedModel;
    var sent = given.files.slice();
    var folder = given.folder;
    var choice = Object.assign({}, toolChoice());
    var other = modelProblem(env);
    withTools(body, choice, "Starting", "nothing started. Press Start again.", function (rows) {
      var problem = other || toolsProblem(sent.length || folder, rows, choice);
      if (problem) {
        err.textContent = problem;
        err.hidden = false;
        return;
      }
      var picks = sentTools(rows, choice);
      if (picks) body.abilities = picks;
      postTask(body, intent, picked, sent, folder);
    });
  }

  function postTask(body, intent, picked, sent, folder) {
    var err = $("home-error");
    var send = $("send");
    send.disabled = true;
    send.textContent = send.title = "Starting";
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
          linkRefusal(err, e);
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
  var live = { on: true, ws: null, retry: null, objectUrl: null, shotPath: null, shotToken: 0, taken: null, takes: 0,
    frame: null, frameAt: 0, shownFrame: false, stepNo: 0, stepAt: 0 };
  // KAN-582: the step the person picked (its key), and where they last clicked while in control.
  var view = { picked: null, you: null };
  var lastRun = null;

  function stopRunWork() {
    closeLarge();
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
    $("message-send").disabled = busy(); // what another task is waiting for does not hold this one
    controlError("");
    setText($("large-how"), "");
    $("home").hidden = true;
    $("run").hidden = false;
    freeStepLog();
    answered = null;
    boxFor = draftFor = null;
    heldFor = sentStep = null;
    stopAsked = false;
    followModel = "";
    $("message-note").hidden = true;
    $("message-input").value = "";
    $("message-label").textContent = $("message-input").placeholder = BOX_WORDS.message[0];
    $("steps").textContent = "";
    clearFinish();
    renderRunFiles({});
    $("run-title").hidden = true;
    $("run-model").hidden = true;
    $("run-limit-note").hidden = true;
    showStop(null);
    $("stop-run").hidden = true;
    $("composer").hidden = false;
    setText($("headline-text"), "Loading the task");
    $("working-row").hidden = false;
    setText($("run-live"), "");
    setPill(""); // no state is known before the first answer
    setLiveButton();
    showLiveNote("Loading...");
    loadDefaults(); // the follow-up hint says it
    var token = {};
    runPoll = token;
    poll(id, token);
  }

  function poll(id, token) {
    var takes = live.takes; // how often another run had taken the screen when this was asked
    api("/app/api/runs/" + encodeURIComponent(id)).then(function (run) {
      if (runPoll !== token) return;
      // KAN-490: the run is on screen again. An answer older than the last take does not count.
      if (run.live_view && live.takes === takes) live.taken = null;
      renderRun(run);
      if (!run.done) scheduleNextPoll(id, token, 1500);
    }).catch(function (e) {
      if (runPoll !== token) return;
      if (e && e.status === 404) {
        setPill("Run not found", "bad");
        setText($("headline-text"), "This task is not here");
        setText($("run-live"), "This task is not here");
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
    if (run.in_takeover && !run.done && !run.over) return { text: "Your turn", kind: "progress" };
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
    if (run.in_takeover) return "You're in control";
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

  // The bold line under the steps says what is happening while Operon works. The state, a question, an end
  // and a change of control are read out once, from a line nobody sees.
  function renderHeader(run) {
    var ended = !!(run.done || run.over);
    var title = $("run-title");
    title.hidden = false;
    setText(title, run.intent);
    var busy = !ended && !run.in_takeover && (run.state === "working" || (run.state === "needs_you" && answeredPause(run)));
    setText($("headline-text"), busy ? headlineFor(run, stepData(run)) : "");
    $("working-row").hidden = !busy;
    var p = pillFor(run);
    setPill(p.text, p.kind);
    var name = (!ended && run.model && run.model.name) || "";
    $("run-model").hidden = !name || !!run.abilities; // the tools line names the model
    setText($("run-model"), name);
    $("run-limit-note").hidden = !run.limit_note; // KAN-624
    setText($("run-limit-note"), run.limit_note || "");
    $("frame").classList.toggle("needs-you", !ended && !run.in_takeover && run.state === "needs_you");
    setText($("run-live"), !ended && !run.in_takeover && run.state === "working"
      ? run.state_label || "" : headlineFor(run, stepData(run)));
  }

  var stopAsked = false; // "Stop this task?" is up; a poll keeps it, and it goes when the task ends

  function showStop(run) {
    var ended = !!(run && (run.done || run.over));
    if (ended) stopAsked = false;
    $("stop-ask").hidden = !stopAsked;
    $("stop-run").hidden = ended || stopAsked;
    $("screen-actions").classList.toggle("asking", stopAsked);
  }

  // The steps of a task that is over fold into one button, unless the person was in them when it ended.
  function renderFold(run) {
    var log = stepLog;
    if (!log || !run) return;
    var ended = !!(run.done || run.over);
    if (!ended) log.folded = null;
    else if (log.folded === null || log.folded === undefined) {
      var held = log.list && log.list.contains && log.list.contains(document.activeElement);
      log.folded = !(view.picked || held);
    }
    var count = run.step_count || 0;
    var fold = $("steps-fold");
    fold.hidden = !ended || !count;
    var folded = !fold.hidden && !!log.folded;
    setText(fold, folded ? "Show " + stepsText(count) : "Hide steps");
    fold.setAttribute("aria-expanded", folded ? "false" : "true");
    $("steps").classList.toggle("folded", folded);
  }

  // ---- scrolling ----
  // A new line follows only someone at the end. On a wide screen the conversation scrolls by itself; on a
  // narrow one the whole page does, with the picture under the conversation.
  function atEnd(box, down) {
    return (down ? box.scrollHeight - box.scrollTop - box.clientHeight : box.scrollWidth - box.scrollLeft - box.clientWidth) <= 8;
  }

  function scroller() { return isWide() ? $("talk") : $("main"); }

  // Where ``node`` starts in ``box``'s scrolled content.
  function topIn(box, node) {
    return node.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop;
  }

  // Where the conversation ends in that box: on a narrow screen the picture comes after it.
  function talkEnd(box) {
    if (box === $("talk")) return box.scrollHeight;
    return topIn(box, $("chat")) + $("chat").getBoundingClientRect().height;
  }

  // Someone on a narrow screen who went on down to the picture is past the end, and is left there.
  function talkAtEnd() {
    var box = scroller();
    var past = box.scrollTop + box.clientHeight - talkEnd(box);
    return past >= -8 && (box === $("talk") || past <= 8 || box.scrollTop <= 8);
  }

  function talkToEnd() {
    var box = scroller();
    var end = talkEnd(box) - box.clientHeight;
    // An answer taller than the column is read from its start.
    var card = $("ended");
    if (!card.hidden && card.getBoundingClientRect) end = Math.min(end, topIn(box, card));
    box.scrollTop = end;
  }

  // For presses at the picture: on a narrow screen the page is not moved from under it.
  function toNewest() {
    if (isWide()) talkToEnd();
    $("shots").scrollLeft = $("shots").scrollWidth;
  }

  // The picked step is brought into sight, in the list and in the strip. Not in the list on a narrow screen,
  // where that would move the page off the picture that was just picked.
  function reveal(row) {
    [[$("talk"), isWide() && row.node, "scrollTop", "top", "bottom"], [$("shots"), row.thumb, "scrollLeft", "left", "right"]]
      .forEach(function (part) {
        var box = part[0], node = part[1];
        if (!node || !node.getBoundingClientRect || !box.getBoundingClientRect) return;
        var outer = box.getBoundingClientRect(), inner = node.getBoundingClientRect();
        var before = inner[part[3]] - outer[part[3]], after = inner[part[4]] - outer[part[4]];
        if (before < 0) box[part[2]] += before;
        else if (after > 0) box[part[2]] += Math.min(after, before);
      });
  }

  function renderRun(run) {
    var held = document.activeElement; // before anything is drawn
    var endsNow = !!(lastRun && !lastRun.done && !lastRun.over && (run.done || run.over))
      && !!($("run").contains && ($("run").contains(held) || $("large").contains(held))); // the stage may be there
    var asked = !!($("run-ask").contains && $("run-ask").contains(held));
    var down = talkAtEnd(), across = atEnd($("shots"), false);
    // A task that was already over when it was last drawn, or when opened, is read from where it is.
    var settled = over(run) && over(lastRun || run);
    lastRun = run;
    document.title = run.intent + " - Operon";
    showStop(run);
    if (syncRow(run)) renderSidebar();
    setComposer(run);
    renderRunFiles(run);
    renderSteps(run);
    renderHeader(run);
    renderEnded(run);
    renderFold(run);
    updateLiveView(run);
    // Taking control always shows the live picture again: input must never land on an old one.
    if (run.in_takeover && !run.done && !run.over && !control.was) { quitReplay(false); view.picked = null; }
    showPicture(); // before updateControl: the live box has to be on screen to take the keyboard
    updateControl(run);
    lockSteering();
    // The live view loses the keyboard under someone who may still be typing (a password, say): it goes to words that
    // no key presses or types into, never to a button or the message box.
    if (held === $("live-keys") && (!run.in_takeover || !run.live_view || run.done || run.over)) $($("large").open ? "large-state" : "screen-title").focus({ preventScroll: true });
    // A task that ends, or a plan check that takes "Take over" away, passes the keyboard on.
    else if (endsNow || (held === $("control-btn") && held.hidden) || (asked && nowhere(held))) keepFocus(held);
    // A new line never pulls anyone away from a picked step or from what they scrolled up to read.
    if (!view.picked) {
      if (down && !settled) talkToEnd();
      if (across) $("shots").scrollLeft = $("shots").scrollWidth;
    }
    if (over(run)) compareWhenOver(run);
  }

  // ---- step log (KAN-390) ----
  // Only the server's masked fields are read here: label, channel, thought, answer, tools, screenshot_url,
  // screen_before, ok, step, checked_by and environment_block. The raw action, detail, why and text keys of a step are never shown.
  var CHANNEL_NAMES = { pixels: "Pixels", structure: "Screen structure", code: "Code" };
  var RESULT_SHORT = 160;
  var SHOTS_WITHOUT_OBSERVER = 6;
  var stepLog = null;
  var shotWatcher = null;

  function newStepLog() {
    var box = $("steps");
    box.textContent = "";
    var list = el("ol", "step-list");
    var tail = $("run-ask"); // what waits for the person is pinned under the conversation, not among the steps
    tail.textContent = "";
    box.appendChild(list);
    $("shots").textContent = "";
    stepLog = { plan: $("plan-box"), planSig: "", list: list, tail: tail, rows: {}, order: [], asked: {}, said: [], folded: null };
  }

  function freeStepLog() {
    quitReplay(false);
    closeLarge();
    $("replay-btn").hidden = true;
    $("run-ask").textContent = "";
    $("run-ask").hidden = false;
    scroller().scrollTop = 0;
    $("stage").classList.remove("blank");
    $("frame").classList.remove("needs-you");
    $("frame").classList.remove("in-control");
    $("live-box").classList.remove("in-control");
    $("run-plan").open = false;
    $("shots").textContent = "";
    $("run-plan").hidden = true;
    $("steps-fold").hidden = true;
    view.picked = null;
    view.you = null;
    if (shotWatcher) { shotWatcher.disconnect(); shotWatcher = null; }
    if (stepLog) {
      Object.keys(stepLog.rows).forEach(function (k) {
        var row = stepLog.rows[k];
        if (row.blobUrl) URL.revokeObjectURL(row.blobUrl);
        row.blobUrl = null;
      });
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

  // The plan is folded away under the task. ``asking``: the plan card below holds it already.
  function renderPlan(plan, over, asking) {
    var card = stepLog.plan;
    var sig = JSON.stringify([plan || null, !!over, !!asking]);
    if (sig === stepLog.planSig) return;
    stepLog.planSig = sig;
    card.textContent = "";
    var steps = (plan && plan.steps) || [];
    $("run-plan").hidden = !steps.length || !!asking;
    if (!steps.length) return;
    var done = steps.filter(function (item) { return item.status === "done"; }).length;
    setText($("plan-count"), "Plan \u00b7 " + done + " of " + steps.length + " done");
    var ul = el("ul", "plan-list");
    steps.forEach(function (item) {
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

  // A step is a line in the list and a button in the strip of pictures.
  function buildRow(key, s) {
    var node = el("li", "step-row");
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
    var more = el("div", "step-more");
    more.hidden = true;
    var body = el("div", "step-body");
    more.appendChild(body);
    node.appendChild(button);
    node.appendChild(answer);
    node.appendChild(more);
    var thumb = el("button", "shot");
    thumb.type = "button";
    thumb.tabIndex = -1;
    thumb.setAttribute("aria-pressed", "false");
    var shot = el("span", "shot-picture");
    thumb.appendChild(shot);
    button.addEventListener("click", function () { choose(key, false); });
    thumb.addEventListener("click", function () { choose(key, true); });
    var row = { key: key, node: node, button: button, mark: mark, said: said, label: label, answer: answer, more: more,
      body: body, thumb: thumb, shot: shot, wanted: false, sig: "", shotUrl: null, blobUrl: null, size: null,
      inflight: false, tries: 0 };
    fillRow(row, s);
    return row;
  }

  // Updates a row in place, so the keyboard stays on its button.
  function fillRow(row, s) {
    var failed = s.ok === false;
    row.node.className = "step-row" + (failed ? " bad" : "") + (s.gave_up ? " gave-up" : "");
    // A give-up did nothing that worked, so no tick: a neutral dot (KAN-634).
    row.mark.textContent = failed ? "\u2717" : s.gave_up ? "\u00b7" : "\u2713";
    row.said.textContent = failed ? "Failed" : s.gave_up ? "Stopped" : "Done";
    row.label.textContent = plainLabel(s.label);
    row.thumb.setAttribute("aria-label", row.said.textContent + " " + row.label.textContent);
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
  }

  function rowSig(s) {
    return JSON.stringify([s.label, s.channel, s.thought, s.answer, s.tools, s.environment_block, s.ok]);
  }

  // The server withholds a picture it served before: the strip's picture, the large one and any
  // answer still on its way all go.
  function dropThumb(row) {
    row.token = (row.token || 0) + 1;
    row.inflight = false;
    row.shotUrl = null;
    row.tries = 0;
    row.size = null;
    row.shot.textContent = "";
    if (row.blobUrl) {
      URL.revokeObjectURL(row.blobUrl);
      row.blobUrl = null;
    }
    showPicture(); // a picked step's picture goes with it
    replayWait(); // and Play does not wait for one that is no longer coming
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
        var img = el("img", "shot-img");
        img.alt = "";
        img.addEventListener("load", function () {
          if (row.blobUrl !== img.src) return;
          row.size = { w: img.naturalWidth, h: img.naturalHeight };
          showPicture();
        });
        img.src = row.blobUrl;
        row.shot.appendChild(img);
        if (old) URL.revokeObjectURL(old);
        showPicture();
        replayWait();
      })
      .catch(function () {
        if (row.token !== token) return;
        // Tried again by itself: an ended task has no poll to ask again. The picture stays "on its way"
        // meanwhile, so nothing says it failed and Play waits until the tries are used up.
        if (row.tries < 3) {
          setTimeout(function () {
            if (row.token !== token || stepLog !== log) return;
            row.inflight = false;
            loadThumb(row, row.data && row.data.screenshot_url);
          }, 400);
          return;
        }
        row.inflight = false;
        showPicture();
        replayWait();
      });
  }

  // A step's picture is fetched once somebody can see it: its button in the strip, or the step picked.
  function wantShot(row) {
    row.wanted = true;
    if (row.data && row.data.screenshot_url) loadThumb(row, row.data.screenshot_url);
  }

  function watchShot(row) {
    if (typeof window === "undefined" || !window.IntersectionObserver) return;
    if (!shotWatcher) {
      shotWatcher = new window.IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          var seen = entry.isIntersecting && stepLog && stepLog.rows[entry.target.dataset.key];
          if (seen && seen.thumb === entry.target) wantShot(seen);
        });
      }, { root: $("shots"), rootMargin: "0px 100px" });
    }
    row.thumb.dataset.key = row.key;
    shotWatcher.observe(row.thumb);
  }

  // The newest pictures when nothing says which are in view, and the step the pointer is on.
  function wantedShots() {
    var keys = stepLog.order;
    if (typeof window === "undefined" || !window.IntersectionObserver) {
      keys.slice(-SHOTS_WITHOUT_OBSERVER).forEach(function (key) { wantShot(stepLog.rows[key]); });
    }
    for (var i = keys.length - 1; i >= 0; i--) {
      var row = stepLog.rows[keys[i]];
      if (row.data.checked_by === "retried" || clickSpot(row.data.label) === undefined) continue;
      wantShot(row);
      break;
    }
  }

  function mergeSteps(steps) {
    var log = stepLog;
    var seen = {};
    var added = false;
    var fresh = [];
    steps.forEach(function (s) {
      var key = stepKey(s, seen);
      var row = log.rows[key];
      if (!row) {
        row = buildRow(key, s);
        log.rows[key] = row;
        log.order.push(key);
        fresh.push(row);
        added = true;
      }
      row.data = s; // the newest the server said: the replay reads this, never the picture
      var sig = rowSig(s);
      if (row.sig !== sig) {
        if (row.sig) {
          fillRow(row, s);
          row.shotUrl = null;
          row.tries = 0;
        }
        row.sig = sig;
      }
      if (!s.screenshot_url) dropThumb(row);
      else if (row.wanted) loadThumb(row, s.screenshot_url);
    });
    if (added) layoutSteps();
    fresh.forEach(watchShot);
    wantedShots();
    syncReplay();
    showPicture();
  }

  function place(box, nodes) {
    nodes.forEach(function (node, i) {
      if (box.children[i] !== node) box.insertBefore(node, box.children[i] || null);
    });
  }

  // Steps in order, each followed by what the person said while it was the newest.
  function layoutSteps() {
    var log = stepLog;
    log.order.sort(function (a, b) {
      var x = sortKey(a), y = sortKey(b);
      return x[0] - y[0] || x[1] - y[1];
    });
    var said = log.said || [];
    function after(key) {
      return said.filter(function (item) { return item.after === key; }).map(function (item) { return item.node; });
    }
    var nodes = after("");
    log.order.forEach(function (key) { nodes = nodes.concat([log.rows[key].node], after(key)); });
    place(log.list, nodes);
    place($("shots"), log.order.map(function (key) { return log.rows[key].thumb; }));
  }

  // The person's own words, once the server has taken them. Kept for the open run only.
  function say(runId, text) {
    if (runId !== currentRunId || !stepLog) return;
    var node = el("li", "said");
    node.appendChild(el("span", "sr-only", "You said: "));
    node.appendChild(el("span", "said-text", text));
    stepLog.said.push({ node: node, after: stepLog.order.length ? stepLog.order[stepLog.order.length - 1] : "" });
    layoutSteps();
    talkToEnd(); // their own words, on any screen
    $("shots").scrollLeft = $("shots").scrollWidth;
  }

  // The person picked a step, in the list or in the strip.
  function choose(key, fromStrip) {
    quitReplay(false);
    pickStep(key);
    if (!view.picked) { toNewest(); return; }
    if (fromStrip && stepLog.folded) { stepLog.folded = false; renderFold(lastRun); }
    reveal(stepLog.rows[key]);
  }

  function arrowShots(ev) {
    if (!stepLog) return;
    var rows = stepRows();
    var at = rows.map(function (row) { return row.thumb; }).indexOf(document.activeElement);
    var to = ev.key === "ArrowLeft" ? at - 1 : ev.key === "ArrowRight" ? at + 1
      : ev.key === "Home" ? 0 : ev.key === "End" ? rows.length - 1 : -1;
    if (at < 0 || !rows[to]) return;
    ev.preventDefault();
    rows[at].thumb.tabIndex = -1;
    rows[to].thumb.tabIndex = 0;
    rows[to].thumb.focus();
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

  // The stage takes the shown picture's own proportions.
  function fitStage() {
    var img = $(view.picked ? "step-img" : "live-img");
    var style = $("stage").style;
    if (img.naturalWidth && img.naturalHeight && style && style.setProperty) {
      style.setProperty("--ratio", String(img.naturalWidth / img.naturalHeight));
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
    setText(back, lastRun && (lastRun.done || lastRun.over) ? "Show the last picture" : "Back to live");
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
    var rows = stepRows();
    // The ring in the strip: the picked step, or else the newest.
    var ringed = row || rows[rows.length - 1];
    var inStrip = rows.some(function (other) { return other.thumb === document.activeElement; });
    rows.forEach(function (other) {
      var on = other === row;
      other.button.setAttribute("aria-pressed", on ? "true" : "false");
      other.button.setAttribute("aria-expanded", on ? "true" : "false");
      other.more.hidden = !on;
      other.thumb.setAttribute("aria-pressed", on ? "true" : "false");
      other.thumb.classList.toggle("shown", other === ringed);
      other.thumb.tabIndex = (inStrip ? other.thumb === document.activeElement : other === ringed) ? 0 : -1;
    });
    $("shots").hidden = !live.on;
    $("expand").hidden = !live.on;
    var address = lastRun && lastRun.environment === "browser"
      ? siteAddress(rows.map(function (other) { return other.data; }), row ? row.data.step : null) : "";
    setText($("site-address"), address);
    $("site-address").title = address;
    $("site-address").hidden = !address;
    fitStage();
    placePointer();
  }

  function pickStep(key) {
    view.picked = view.picked === key ? null : key;
    var row = view.picked && stepLog.rows[key];
    if (row) {
      if (!row.blobUrl) row.tries = 0; // a picture that failed to load is asked for again
      wantShot(row);
    }
    showPicture();
  }

  // ---- replay (KAN-567) ----
  // It walks the picked-step view, so the list, the strip, the picture and the caption all follow.
  var REPLAY_MS = 1500;
  var replay = { key: null, timer: null, playing: false };

  // The steps the list shows, in its order; an action retried within a step is not replayed.
  function replayKeys() {
    if (!stepLog) return [];
    return stepLog.order.filter(function (key) { return stepLog.rows[key].data.checked_by !== "retried"; });
  }

  function stopTimer() {
    if (replay.timer) clearTimeout(replay.timer);
    replay.timer = null;
  }

  function stopPlaying() {
    stopTimer();
    replay.playing = false;
    setText($("replay-play"), "Play");
  }

  // Leaves the replay where it is being shown from: the picture goes back to the live or last one.
  function quitReplay(focus) {
    if (!replay.key) return;
    stopPlaying();
    replay.key = null;
    $("run").classList.remove("replaying");
    $("replay-bar").hidden = true;
    showReplayButton();
    view.picked = null;
    showPicture();
    if (focus) $("replay-btn").focus();
    toNewest();
  }

  function describeReplayStep(keys) {
    var at = keys.indexOf(replay.key);
    var s = stepLog.rows[replay.key].data;
    setText($("replay-count"), "Step " + (at + 1) + " of " + keys.length);
    setText($("replay-label"), plainLabel(s.label));
    var focused = document.activeElement;
    $("replay-back").disabled = at <= 0;
    $("replay-next").disabled = at >= keys.length - 1;
    if (focused && focused.disabled) lateFocus(null, $("replay-play")); // at either end, also while playing
  }

  // Play counts down only once the step's picture, or the note that there is none, is on screen.
  function replayWait() {
    if (!replay.key || !replay.playing || replay.timer || !stepLog) return;
    var row = stepLog.rows[replay.key];
    if (row.inflight) return;
    replay.timer = setTimeout(function () {
      replay.timer = null;
      var keys = replayKeys();
      var next = keys[keys.indexOf(replay.key) + 1];
      if (next) showReplayStep(next);
      else {
        var had = $("replay-bar").contains(document.activeElement);
        var mark = markKeyboard();
        quitReplay(false);
        if (had) lateFocus(mark, $("replay-btn")); // the bar is gone from under the keyboard
      }
    }, REPLAY_MS);
  }

  function showReplayStep(key) {
    stopTimer(); // the previous step's countdown never runs on
    replay.key = key;
    view.picked = key;
    var row = stepLog.rows[key];
    if (!row.blobUrl) row.tries = 0;
    wantShot(row);
    showPicture();
    describeReplayStep(replayKeys());
    reveal(row);
    replayWait();
  }

  // Replay is there once the task is over; while it runs there is Take over and Stop.
  function showReplayButton() {
    var ended = !!(lastRun && (lastRun.done || lastRun.over));
    $("replay-btn").hidden = !ended || !!replay.key || !replayKeys().length;
  }

  // After every merge of steps: the button, and a replay left open follows the newest data.
  function syncReplay() {
    var keys = replayKeys();
    showReplayButton();
    if (!replay.key) return;
    if (lastRun && !lastRun.done && !lastRun.over) { // it is working again: back to the live picture
      var had = $("replay-bar").contains(document.activeElement);
      var mark = markKeyboard();
      quitReplay(false);
      if (had) lateFocus(mark, $("large").open ? $("large-close") : $("message-input"));
      return;
    }
    wantShot(stepLog.rows[replay.key]);
    describeReplayStep(keys);
  }

  function startReplay() {
    var keys = replayKeys();
    if (!keys.length) return;
    if (!live.on) togglePictures();
    replay.playing = true;
    setText($("replay-play"), "Pause");
    $("run").classList.add("replaying");
    $("replay-bar").hidden = false;
    $("replay-btn").hidden = true;
    $("replay-play").focus();
    showReplayStep(keys[0]);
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
    setText($("replay-play"), "Pause");
    if (keys.indexOf(replay.key) >= keys.length - 1 && keys.length > 1) showReplayStep(keys[0]);
    else replayWait();
  }

  function initReplay() {
    $("replay-btn").addEventListener("click", startReplay);
    $("replay-back").addEventListener("click", function () { moveReplay(-1); });
    $("replay-next").addEventListener("click", function () { moveReplay(1); });
    $("replay-play").addEventListener("click", togglePlay);
    $("replay-done").addEventListener("click", function () { quitReplay(true); });
    $("replay-bar").addEventListener("keydown", function (ev) {
      if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
      ev.preventDefault();
      moveReplay(ev.key === "ArrowLeft" ? -1 : 1);
    });
  }

  // ---- the larger picture ----
  // The page's own stage moves into the dialog, so live frames, a picked step, the pointer and control
  // by mouse and keyboard keep working in it.
  var largeOpener = null;

  function openLarge() {
    if (!live.on || $("large").open) return;
    largeOpener = document.activeElement || $("expand");
    $("large-body").appendChild($("stage"));
    $("large").showModal();
    $("large-close").focus();
    showPicture();
  }

  function restoreStage() {
    if (!largeOpener) return;
    var opener = largeOpener;
    largeOpener = null;
    $("frame").appendChild($("stage"));
    showPicture();
    // The close event comes after the browser gave the focus back, and the person may have moved on since.
    var now = document.activeElement;
    if (now !== opener && !nowhere(now)) return;
    opener.focus();
    keepFocus(opener); // hidden by now: on to the message box
  }

  function closeLarge() {
    if (!$("large").open) return;
    $("large").close();
    restoreStage();
  }

  function initLarge() {
    $("expand").addEventListener("click", openLarge);
    $("large-close").addEventListener("click", closeLarge);
    // Only the backdrop, which reports the dialog itself from outside its box: never its words or its edge.
    $("large").addEventListener("click", function (ev) {
      if (ev.target !== $("large")) return;
      var box = $("large").getBoundingClientRect();
      if (ev.clientX < box.left || ev.clientX > box.right || ev.clientY < box.top || ev.clientY > box.bottom) closeLarge();
    });
    // While the run's browser has the keyboard, Escape is the run's.
    $("large").addEventListener("cancel", function (ev) {
      if (drivesLive() && document.activeElement === $("live-keys")) ev.preventDefault();
    });
    $("large").addEventListener("close", restoreStage);
    // Tab in the live view is the run's while the person drives it; its own handler has taken it by now.
    $("large").addEventListener("keydown", function (ev) { if (!ev.defaultPrevented) wrapTab(ev); });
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
    if (w.kind === "gave_up") return "I can't go on.";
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

  // A card is a group named by its own question; its lines describe it, and nothing here is announced by itself.
  function askCard(cls, run, lines) {
    var card = el("section", "approve-card" + (cls ? " " + cls : ""));
    card.setAttribute("role", "group");
    card.setAttribute("aria-labelledby", "ask-title");
    var title = el("h2", "ask-title", askWords(run));
    title.id = "ask-title";
    card.appendChild(title);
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

  // ``accepted`` runs once the server has taken the answer. A button that was pressed from the keyboard is
  // gone afterwards, so the keyboard goes to the message box.
  // ``picked``: the words are a button's, not the person's typing, so a failure does not quote them as typed.
  function answer(run, path, body, text, btns, accepted, picked) {
    var pressed = document.activeElement;
    var had = btns.indexOf(pressed) >= 0;
    var typed = !picked && body && (body.text || body.note); // words from the box, if this answer carries any
    if (!claim(run.run_id)) return;
    var mark = markKeyboard(); // after the claim, which may have moved the keyboard to the box
    api("/app/api/runs/" + encodeURIComponent(run.run_id) + "/" + path, { method: "POST", body: body }).then(function () {
      var here = run.run_id === currentRunId;
      if (here) {
        answered = { runId: run.run_id, text: text, step: run.step_count, question: run.waiting && run.waiting.question };
        if (stepLog) {
          stepLog.approvalSig = "";
          stepLog.tail.textContent = "";
          stepLog.tail.appendChild(el("p", "answered-line", text));
        }
      }
      if (accepted) accepted();
      release(run.run_id);
      if (here && had) lateFocus(mark, $("message-input"));
      refreshNow();
    }).catch(function (e) {
      release(run.run_id);
      if (had && run.run_id === currentRunId) lateFocus(mark, pressed);
      if (e && e.status === 401) return;
      if (noGoodAnswer(e)) {
        refreshNow();
        tell(run.run_id, "Operon gave no good answer; your answer may have arrived. Check the run before you answer again.", typed);
        return;
      }
      if (e && e.status === 409) refreshNow(); // KAN-473: show what the run asks now
      if (!(e.runId && noteRefusal(run.run_id, e))) tell(run.run_id, e.detail || "Could not send your answer.", typed);
    });
  }

  function buildApproval(run) {
    var w = run.waiting;
    var blocked = w.verdict === "deny";
    var step = stepAsked(w);
    var lines = [];
    if (blocked) {
      lines.push(el("p", "ask-text", "Your rules don't allow this step, so it can't be approved here. " +
        "Operon can skip it and carry on, or you can take over and do it yourself."));
    } else if (w.kind === "approval" && categoryWords(w) && !step.category) {
      lines.push(el("p", "ask-text", w.category === "intent" ? "This step may not match what you asked for."
        : "This step would " + categoryWords(w) + "."));
    }
    lines.push(el("p", "approve-why", reasonText(w.reason, blocked ? DENY_ENDINGS : APPROVE_ENDINGS)));
    if (!blocked) lines.push(el("p", "ask-text", "Operon is waiting for you."));
    var card = askCard(blocked ? "blocked" : "", run, lines);
    var actions = el("div", "approve-actions");
    var approve = null;
    if (!blocked) {
      var yes = w.kind === "needs_you" ? "Continue" : step.yes ? "Yes, " + step.yes : "Yes";
      approve = askButton("btn-approve", yes);
      actions.appendChild(approve);
    }
    // What to do instead is typed in the message box under the card.
    var decline = askButton(blocked ? "btn-approve" : "btn-decline", blocked ? "Skip this step" : "No");
    actions.appendChild(decline);
    card.appendChild(actions);
    var all = [decline].concat(approve ? [approve] : []);
    if (approve) approve.addEventListener("click", function () {
      answer(run, "approve", { question: w.question }, "You approved. Continuing\u2026", all);
    });
    decline.addEventListener("click", function () {
      answer(run, "decline", {}, blocked ? "You skipped this step. Continuing\u2026" : "You said no. Continuing\u2026", all);
    });
    return card;
  }

  // KAN-393: the plan before the start. One step per line; only textContent and value are ever set.
  function buildPlanReview(run) {
    var steps = (run.plan && run.plan.steps) || [];
    var withheld = steps.length > 0 && steps.every(function (item) { return !item.text; });
    var reason = String(run.waiting.reason || "");
    var headline = askWords(run);
    // The title already says the first sentence: the card holds only what the server adds to it.
    if (reason.indexOf(headline + ".") === 0) reason = reason.slice(headline.length + 1).trim();
    var card = askCard("plan-review", run, reason ? [el("p", "approve-why", reason)] : []);
    var box = null, list = null, label = null;
    if (withheld) {
      card.appendChild(el("p", "approve-why", "The plan cannot be shown, so it cannot be edited."));
    } else {
      if (steps.length) {
        list = el("ol", "plan-steps");
        steps.forEach(function (item) { list.appendChild(el("li", "", String(item.text))); });
        card.appendChild(list);
      }
      label = el("label", "plan-edit-label", "The plan, one step per line");
      label.htmlFor = "plan-edit";
      box = el("textarea", "text-input plan-edit");
      box.id = "plan-edit";
      box.rows = Math.max(4, steps.length + 1);
      box.value = steps.map(function (item) { return String(item.text); }).join("\n");
      label.hidden = box.hidden = !!list;
      card.appendChild(label);
      card.appendChild(box);
    }
    var actions = el("div", "approve-actions");
    var start = askButton("btn-approve", "Start");
    actions.appendChild(start);
    if (list) {
      var change = askButton("btn-decline", "Change");
      change.addEventListener("click", function () {
        if (busy()) return;
        list.hidden = change.hidden = true;
        label.hidden = box.hidden = false;
        // As tall as its lines; the card shrinks it when there is not the room, and it scrolls inside.
        box.rows = Math.max(2, steps.length);
        if (box.scrollHeight) box.style.height = box.scrollHeight + 2 + "px";
        box.focus();
      });
      actions.appendChild(change);
    }
    card.appendChild(actions);
    var all = [start];
    start.addEventListener("click", function () {
      var lines = box ? box.value.split("\n").map(function (l) { return l.trim(); }).filter(Boolean) : [];
      // With no plan and nothing written (or nothing shown), this is a plain OK.
      var body = { question: run.waiting.question };
      if (box && (steps.length || lines.length)) body.plan = lines;
      answer(run, "approve", body, "You started with the plan. Continuing\u2026", all);
    });
    return card;
  }

  // KAN-575: the model's own question. Words from the message box answer it, or one of the model's ready-made
  // answers (KAN-633); skipping approves nothing.
  function buildQuestion(run) {
    var w = run.waiting;
    var lines = [];
    // A short question is the title itself; a longer one is shown whole here.
    if (askWords(run) !== w.reason) lines.push(el("p", "approve-why", w.reason || "Paused."));
    lines.push(el("p", "ask-text", "Don't type a password or code here; press Take over and type it on screen."));
    var card = askCard("question-card", run, lines);
    // With choices the row is tall, and pinned to the card's foot it would cover the question: it scrolls instead.
    var actions = el("div", w.choices ? "approve-actions choices" : "approve-actions");
    var all = [];
    (w.choices || []).forEach(function (choice) {
      var button = askButton("btn-choice", choice);
      actions.appendChild(button);
      all.push(button);
      // Sent and shown as a typed answer is; the words in the message box stay there.
      button.addEventListener("click", function () {
        answer(run, "answer", { text: choice, question: w.question }, "You answered. Continuing\u2026", all,
          function () { say(run.run_id, choice); }, true);
      });
    });
    // Beside choices Skip is words only, so the choices are what stands out.
    var skip = askButton(w.choices ? "btn-decline btn-quiet" : "btn-decline", "Skip");
    skip.title = "Continue without answering";
    actions.appendChild(skip);
    all.push(skip);
    card.appendChild(actions);
    skip.addEventListener("click", function () {
      answer(run, "approve", { question: w.question }, "You continued without answering.", all);
    });
    return card;
  }

  // KAN-634: Operon gave up and waits before the task ends. Words from the message box are what to try next.
  function buildGaveUp(run) {
    var w = run.waiting;
    var lines = [];
    if (w.reason) lines.push(el("p", "ask-text", w.reason));
    if (w.until) {
      var at = new Date(w.until).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
      lines.push(el("p", "approve-why", "If nobody helps, this task ends at " + at + "."));
    }
    var card = askCard("gave-up-card", run, lines);
    var actions = el("div", "approve-actions");
    var take = askButton("btn-approve", "Take over");
    var end = askButton("btn-decline btn-quiet", "End task");
    actions.appendChild(take);
    actions.appendChild(end);
    card.appendChild(actions);
    take.addEventListener("click", function () {
      // As the top button does; with the run already in the person's hands there is nothing to take.
      if (!inControl()) toggleControl("");
    });
    end.addEventListener("click", function () {
      answer(run, "end", { question: w.question }, "You ended the task.", [take, end]);
    });
    return card;
  }

  // KAN-558: not answer(): after a resume a run that had been waiting asks again at the same step, and
  // that card must be drawn, not taken for one already answered.
  function buildInterrupted(run) {
    var card = askCard("", run, [el("p", "approve-why", run.waiting.reason || "Interrupted by a restart.")]);
    var actions = el("div", "approve-actions");
    var button = el("button", "btn-approve", "Resume");
    button.type = "button";
    var refused = null;
    button.addEventListener("click", function () {
      var had = document.activeElement === button;
      if (!claim(run.run_id)) return;
      var mark = markKeyboard();
      if (refused) refused.hidden = true;
      postResume(run.run_id).then(function () {
        // The card goes with the press: the next poll draws whatever the run asks then.
        if (stepLog && run.run_id === currentRunId) {
          stepLog.approvalSig = "";
          stepLog.tail.textContent = "";
        }
        release(run.run_id);
        if (had && run.run_id === currentRunId) lateFocus(mark, $("message-input"));
        refreshNow();
      }).catch(function (e) {
        release(run.run_id);
        if (e && e.status === 401) return;
        refreshNow();
        if (!e || !e.runId || run.run_id !== currentRunId) { tell(run.run_id, resumeProblem(e)); return; }
        if (!refused) { // KAN-645: on the card, where its link can be followed
          refused = el("p", "error-line");
          refused.setAttribute("role", "alert");
          card.appendChild(refused);
        }
        refused.textContent = resumeProblem(e);
        linkRefusal(refused, e);
        refused.hidden = false;
      });
    });
    actions.appendChild(button);
    card.appendChild(actions);
    return card;
  }

  // On a narrow screen the page scrolls, and a new card can be drawn out of sight: it is brought into view.
  // Only the page moves, never the keyboard. A card drawn while the run is not shown (Settings, or the list
  // on a phone) cannot scroll: it waits here.
  var unseenCard = null;

  function showUnseenCard() {
    var card = unseenCard;
    unseenCard = null;
    if (card && stepLog && stepLog.tail.firstChild === card) bringIntoView(card);
  }

  function bringIntoView(card) {
    if (!card.getBoundingClientRect) return;
    setTimeout(function () { // the page above it is drawn after the card in the same poll
      if (card.getClientRects && !card.getClientRects().length) { unseenCard = card; return; }
      var page = $("main");
      if (page.scrollHeight <= page.clientHeight) return; // a wide screen: the card is pinned in view
      var main = page.getBoundingClientRect(), at = card.getBoundingClientRect();
      if (at.top >= main.top && at.bottom <= main.bottom) return;
      var still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      card.scrollIntoView({ block: "start", behavior: still ? "auto" : "smooth" });
    }, 0);
  }

  function renderTail(run, steps) {
    var tail = stepLog.tail;
    if (run.over && !run.done) { // nothing runs it: nothing to answer and nothing to wait for
      stepLog.approvalSig = "";
      tail.textContent = "";
      return;
    }
    // In control, only that card is shown: what waits stays as it is, typed text and all, until Hand back.
    if (run.in_takeover && !run.done) return;
    var w = run.waiting;
    var asks = !run.done && run.status === "waiting_for_user" && w && (w.kind === "approval" || w.kind === "needs_you" || w.kind === "plan" || w.kind === "question" || w.kind === "gave_up" || w.kind === "interrupted");
    // A plan or question card holds typed text, so only a new pause (a later step) may redraw it.
    // KAN-473: the question is part of it, so a card never keeps a button for a question no longer asked.
    // KAN-633: so are the choices, which the server withholds once one of them is a saved secret.
    var sig = !asks ? "" : w.kind === "plan" || w.kind === "question" ? [run.run_id, w.kind, run.step_count, w.question, w.choices].join("|")
      : [run.run_id, w.kind, w.gate, w.category, w.verdict, w.reason, w.question, w.until].join("|");
    var stale = asks && answeredPause(run); // the card they just answered: never draw it again
    if (asks && !stale) {
      answered = null;
      if (stepLog.approvalSig !== sig) {
        tail.textContent = "";
        var build = w.kind === "plan" ? buildPlanReview : w.kind === "question" ? buildQuestion
          : w.kind === "gave_up" ? buildGaveUp : w.kind === "interrupted" ? buildInterrupted : buildApproval;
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

  // ---- the message box ----
  // One box, and what it says it does: its "purpose" is the kind, plus the question it is about.
  var BOX_WORDS = {
    message: ["Message Operon", "send it to Operon as a message"],
    decline: ["No, do this instead\u2026", "say no and tell Operon to do this instead"],
    plan: ["Ask for a different plan", "ask for a new plan with it"],
    answer: ["Or type an answer", "send it as your answer"],
    tryit: ["Or tell Operon what to try", "send it as what to try"],
    handback: ["Tell me what you did", "hand back with this note"],
    followup: ["What should I do next?", "start a new task with it"]
  };
  var boxFor = null;   // the purpose the box last showed
  var draftFor = null; // the purpose the words now in it were typed for
  var heldFor = null;  // the purpose the "this changed" note was last shown for
  var sentStep = null; // the step count when "Sent." was said
  // ONE ANSWER AT A TIME. Whatever answers or steers a run (a card's buttons, Send and Enter, Take over and
  // Hand back, Resume) claims the run first and releases it on the server's reply. Until then the others are
  // off and refuse, so /approve and /decline cannot both go for one question. It is kept by run id: a late reply
  // for one task never frees or locks another. Stop claims nothing and is never turned off: it is the safe way
  // out, above all when a request hangs.
  var sending = {};

  function busy() { return !!sending[currentRunId]; }

  function claim(runId) {
    if (sending[runId]) return false;
    sending[runId] = true;
    lockSteering();
    return true;
  }

  function release(runId) {
    delete sending[runId];
    // An ended run is not polled again: set its box here.
    if (lastRun) setComposer(lastRun);
    lockSteering();
  }

  // Run again after every draw, which may have built the card anew.
  function lockSteering() {
    var off = busy();
    var held = document.activeElement;
    Array.prototype.forEach.call($("run-ask").querySelectorAll("button"), function (b) { b.disabled = off; });
    Array.prototype.forEach.call($("run-ask").querySelectorAll("textarea"), function (t) { t.readOnly = off; });
    $("control-btn").disabled = off;
    if (!off) return;
    $("message-send").disabled = true;
    // A button turned off drops the keyboard: the message box takes it.
    if (held && held.disabled) lateFocus(null, $("message-input"));
  }

  // LATE FOCUS. A reply or a poll may move the keyboard only if it is still where the press or the lock left it
  // and the person has not typed, clicked or focused anything since (``acts`` counts those), and never out of a
  // field holding words. With no press behind it, only a keyboard that is nowhere is picked up.
  var acts = 0;

  function markKeyboard() { return { at: document.activeElement, acts: acts }; }

  // Nowhere: on the page itself, or on something a draw has turned off, hidden or removed.
  function nowhere(node) {
    return !node || node === document.body || node.disabled || node.isConnected === false
      || !!(node.closest && node.closest("[hidden]")) || !!(node.getClientRects && !node.getClientRects().length);
  }

  function lateFocus(mark, target, how) {
    var now = document.activeElement;
    if (mark && mark.acts !== acts) return;
    if (!nowhere(now)) {
      if (!mark || now !== mark.at) return;
      if ((now.tagName === "TEXTAREA" || now.tagName === "INPUT") && now.value) return;
    }
    target.focus(how);
  }

  // A reply can come after the person moved on: it says which task it is about, and gives back the words
  // ``typed`` for it, which the box no longer holds.
  function tell(runId, words, typed) {
    if (runId !== currentRunId) words = "About the task you left: " + words + (typed ? " You had typed: " + typed : "");
    window.alert(words);
  }

  function boxPurpose(run) {
    if (!run) return "message";
    if (run.done || run.over) return "followup";
    if (run.in_takeover) return "handback";
    var w = run.waiting;
    if (!w || run.status !== "waiting_for_user" || answeredPause(run)) return "message";
    var kind = w.kind === "question" ? "answer" : w.kind === "gave_up" ? "tryit" : w.kind === "plan" ? "plan"
      : w.kind === "approval" || w.kind === "needs_you" ? "decline" : "message";
    return kind === "message" ? kind : kind + "|" + w.question;
  }

  // Words typed for one purpose are never sent for another by the same press.
  function heldDraft() { return draftFor !== null && draftFor !== boxPurpose(lastRun); }

  function setComposer(run) {
    var off = !!(run.done || run.over);
    var dead = !!(run.over && !run.done); // nothing runs it and it has no end to follow up on
    var input = $("message-input");
    // KAN-554: after a run ends, the same box takes a follow-up task.
    $("composer").hidden = dead;
    input.disabled = dead;
    $("message-send").disabled = dead || busy();
    var purpose = boxPurpose(run);
    var was = boxFor;
    var words = dead ? "This task has ended. Start a new one from the home page." : BOX_WORDS[purpose.split("|")[0]][0];
    setText($("message-label"), words);
    input.placeholder = words;
    if (!String(input.value).trim()) draftFor = null;
    else if (draftFor === null) draftFor = boxFor === null ? purpose : boxFor;
    boxFor = purpose;
    if (sentStep < 0) sentStep = run.step_count;
    // "Sent." is old news once a card asks or the next step is in.
    if (sentStep !== null && (purpose !== "message" || run.step_count > sentStep)) { $("message-note").hidden = true; sentStep = null; }
    if (draftFor !== null && draftFor !== purpose && !dead) showHeldNote();
    // The note a press brought up stays until the words are sent or cleared, or the purpose changes again.
    else if ((heldFor !== null && (heldFor !== purpose || draftFor === null)) || (off && was !== purpose)) {
      $("message-note").hidden = true;
      heldFor = null;
    }
    renderFollowHint(off && !dead);
  }

  function showHeldNote() {
    var note = $("message-note");
    setText(note, "This changed while you were typing. Press Send again to "
      + BOX_WORDS[boxPurpose(lastRun).split("|")[0]][1] + ".");
    note.hidden = false;
    heldFor = boxPurpose(lastRun);
    sentStep = null;
  }

  // Words from the box that the server has taken: shown in the conversation, and the box is emptied of them.
  function sentFromBox(runId, text) {
    return function () {
      if (runId !== currentRunId) return;
      say(runId, text);
      var input = $("message-input");
      // Keep a draft typed while this request was in flight (KAN-391).
      if (input.value.trim() === text) { input.value = ""; draftFor = null; heldFor = null; $("message-note").hidden = true; }
    };
  }

  // Claims nothing (see ONE ANSWER AT A TIME).
  function stopRun() {
    if (!currentRunId) return;
    var runId = currentRunId;
    api("/app/api/runs/" + encodeURIComponent(runId) + "/stop", { method: "POST", body: { by_person: true } }).then(refreshNow).catch(function (e) {
      if (e && e.status === 401) return;
      if (noGoodAnswer(e)) {
        refreshNow();
        tell(runId, "Operon gave no good answer; the run may have been stopped. Check it before you try again.");
        return;
      }
      tell(runId, e.detail || "Could not stop the run.");
    });
  }

  // Stop asks in place: nothing is sent before "Stop task".
  function askStop() {
    stopAsked = true;
    showStop(lastRun);
    $("stop-keep").focus();
  }

  function keepGoing() {
    stopAsked = false;
    showStop(lastRun);
    $("stop-run").focus();
  }

  function sendMessage(ev) {
    ev.preventDefault();
    var input = $("message-input");
    var text = input.value.trim();
    if (!text || !currentRunId || input.disabled || busy()) return;
    var purpose = boxPurpose(lastRun);
    var kind = purpose.split("|")[0];
    // Enter must not send words typed for something else, or turn a message into a new task by itself.
    if (heldDraft()) { draftFor = purpose; showHeldNote(); return; }
    if (kind === "followup") { startFollowUp(text); return; }
    if (kind === "handback") { toggleControl(text); return; }
    var send = $("message-send");
    if (kind !== "message") {
      var question = lastRun.waiting.question;
      var words = kind === "answer" || kind === "tryit"; // both go to /answer
      var body = words ? { text: text, question: question } : { note: text, question: question };
      var line = kind === "answer" ? "You answered. Continuing\u2026" : kind === "tryit" ? "Continuing with that\u2026"
        : kind === "plan" ? "You asked for a new plan." : "You said no. Continuing\u2026";
      answer(lastRun, words ? "answer" : "decline", body, line, [send], sentFromBox(currentRunId, text));
      return;
    }
    var note = $("message-note");
    var runId = currentRunId;
    if (!claim(runId)) return;
    api("/app/api/runs/" + encodeURIComponent(runId) + "/message", { method: "POST", body: { note: text } }).then(function () {
      release(runId);
      if (runId !== currentRunId) return;
      sentFromBox(runId, text)();
      note.textContent = "Sent. Operon will read it on its next step.";
      note.hidden = false;
      sentStep = lastRun ? lastRun.step_count : -1; // -1: not read yet, the first draw says
    }).catch(function (e) {
      release(runId);
      if (e && e.status === 401) return;
      var words = noGoodAnswer(e)
        ? "Operon gave no good answer; your message may have arrived. Check the run before you send it again."
        : e.detail || "Could not send the message.";
      if (runId !== currentRunId) { tell(runId, words, text); return; }
      sentStep = null;
      note.textContent = words;
      if (e && e.runId) linkRefusal(note, e);
      note.hidden = false;
    });
  }

  // A new run that is told what the ended one did (KAN-554).
  // The open run may not be the one followed by the time the server answers: each branch below checks.
  function startFollowUp(text) {
    var after = currentRunId;
    var note = $("message-note");
    var body = { intent: text, environment: lastRun.environment, max_steps: settings.maxSteps, follow_up_of: after };
    if (settings.mode) body.permission_mode = settings.mode;
    var choice = followChoice();
    if (choice) body.model = followModelId(choice); // picked by name, also when it is the default
    if (!claim(after)) return;
    note.hidden = true;
    api("/app/api/runs", { method: "POST", body: body }).then(function (run) {
      release(after);
      refreshRuns();
      if (currentRunId === after) navigate("/app/runs/" + encodeURIComponent(run.run_id));
    }).catch(function (e) {
      release(after);
      if (e && e.status === 401) return;
      var words = noGoodAnswer(e)
        ? "Operon didn't answer, and the task may have started. Look for it in the list before you press Send again."
        : e.detail || "Could not start the follow-up.";
      if (currentRunId !== after) { tell(after, words, text); return; }
      note.textContent = words;
      linkRefusal(note, e);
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

  // The server's own sentences about the check (run_state.py), and what the answer card says for them.
  var CHECK_WORDS = {
    "A separate check agreed the task was done.": "Double-checked",
    "Nothing double-checked it, so compare it with the picture.": "Not double-checked. Compare it with the screen.",
    "Nothing double-checked it.": "Not double-checked."
  };

  function checkWords(text) {
    return Object.prototype.hasOwnProperty.call(CHECK_WORDS, text) ? CHECK_WORDS[text] : String(text || "");
  }

  // The report fetched since this task was last seen to end, never another run's.
  function endedReport(run) {
    var report = over(run) && stepLog && stepLog.report;
    return report && report.run_id === run.run_id ? report : null;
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

  function showLine(id, text) {
    $(id).hidden = !text;
    setText($(id), text);
  }

  // The answer card: how it was checked and the answer, or why there is none. Then the files.
  function renderEnded(run) {
    var ended = over(run);
    var finished = ended && run.state === "finished";
    var report = endedReport(run);
    var rows = stepData(run);
    var answer = finished ? lastAnswer(rows) : "";
    if (finished && !answer && report) answer = report.summary_card.final_answer || "Operon gave no final answer.";
    var note = run.state_note;
    var failed = run.state === "couldnt_finish";
    var title = !note || finished ? "" : failed ? "I couldn't finish." : note.title;
    var why = note && failed ? note.title : "";
    var line = !note ? "" : finished ? checkWords(note.text) : note.text;
    var more = note && finished ? siteSentence(run, report).trim() : "";
    if (isCut(answer, ANSWER_CUT)) {
      more = (more ? more + " " : "") + "This is only the start of the answer. Download the report to see all of it.";
    }
    showLine("ended-title", title);
    showLine("ended-why", why);
    showLine("ended-line", line);
    $("ended-line").classList.toggle("checked", finished && line === "Double-checked");
    showLine("ended-answer", answer ? shownAnswer(answer) : "");
    $("ended-answer").classList.toggle("short", isShortAnswer(answer));
    showLine("ended-site", more);
    var written = ended ? writtenFiles(rows) : [];
    renderWritten(written);
    $("ended").hidden = !(title || line || answer || written.length);
    $("run").classList.toggle("ended", ended);
    $("run").classList.toggle("no-steps", ended && !run.step_count && !rows.length);
    $("live-img").alt = ended ? "The last screen of this task" : "Live view of the run";
    $("live-keys").hidden = ended; // nothing can be typed into a task that is over
    var again = $("again-btn");
    again.hidden = !ended;
    setText(again, run.state === "finished" ? "Run again" : "Try again");
    orderButtons(run.state === "finished");
    renderReport(run);
    // The step row's "Final answer:" line goes only while the page shows those words elsewhere.
    if (answer || (ended && stepLog && stepLog.reportOpen && report)) $("run").setAttribute("data-final", "1");
    else $("run").removeAttribute("data-final");
    // KAN-634: the card of a waiting give-up says the reason, so its step row does not say it again.
    var waits = !run.done && !!run.waiting && run.waiting.kind === "gave_up" && !!run.waiting.reason;
    if (waits || (failed && onTheCard(run, lastAnswer(rows)))) $("run").setAttribute("data-said", "1");
    else $("run").removeAttribute("data-said");
  }

  // The main button first: the report of a finished task, else another try. Moved only when that changes.
  function orderButtons(finished) {
    var box = $("finish");
    if (box.finishedOrder === finished) return;
    box.finishedOrder = finished;
    (finished ? ["report-download", "again-btn", "compare-btn", "report-btn"]
      : ["again-btn", "compare-btn", "report-btn", "report-download"])
      .forEach(function (id) { box.appendChild($(id)); });
    box.classList.toggle("done-ok", finished);
    $("report-download").classList.toggle("black", finished);
    $("again-btn").classList.toggle("black", !finished);
  }

  // Closed until asked for. Only a task that is over has one.
  function renderReport(run) {
    var box = $("report");
    var log = stepLog;
    var ended = over(run);
    $("finish").hidden = !ended;
    $("compare-btn").hidden = !ended || run.state === "never_started";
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
    } else {
      if (log.drawn !== report) { // a poll must not close what was opened inside it
        log.drawn = report;
        renderFinish(report);
      }
      // Just asked for: it is brought into sight, once, without moving the page.
      if (log.wantsSight && box.getBoundingClientRect) scroller().scrollTop = topIn(scroller(), box);
      log.wantsSight = false;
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
    log.wantsSight = log.reportOpen;
    if (log.reportOpen && log.failed && !log.busy) fetchReport(lastRun, log, true);
    renderEnded(lastRun);
  }

  function clearFinish() {
    filesShown = "";
    ["ended", "ended-title", "ended-why", "ended-line", "ended-answer", "ended-site", "ended-files", "finish", "report",
      "again-btn", "compare-btn", "follow-hint", "follow-model-row"].forEach(function (id) {
      $(id).hidden = true;
    });
    ["ended-title", "ended-why", "ended-line", "ended-answer", "ended-site", "ended-files", "report"].forEach(function (id) { $(id).textContent = ""; });
    $("run").classList.toggle("ended", false);
    $("run").classList.toggle("no-steps", false);
    $("run").removeAttribute("data-final");
    $("run").removeAttribute("data-said");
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

  function downloadBundle(path, name, button) {
    var had = document.activeElement === button;
    button.disabled = true; // which drops the keyboard
    var mark = markKeyboard();
    fetch(path, { headers: { "X-API-Key": getKey() }, cache: "no-store" })
      .then(function (res) {
        if (res.status === 401) { showConnect("That key was not accepted."); throw new ApiError(401, ""); }
        if (!res.ok) throw new Error("export failed");
        return res.blob();
      })
      .then(function (blob) {
        var url = URL.createObjectURL(blob);
        var a = el("a");
        a.href = url;
        a.download = name;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(function () { URL.revokeObjectURL(url); }, 10000);
      })
      .catch(function (e) { if (!(e && e.status === 401)) window.alert("Could not download the report."); })
      .then(function () {
        button.disabled = false;
        if (had) lateFocus(mark, button);
      });
  }

  function plainText(text) {
    return String(text || "").replace(/\s+/g, " ").trim().replace(/\u2026$/, "").toLowerCase();
  }

  // KAN-635: whether the card above already quotes all of a give-up's reason, so it is not said a second time.
  function onTheCard(run, said) {
    var note = run && run.state === "couldnt_finish" && run.state_note;
    var given = /^\s*Model gave up:\s*/;
    if (!note || !given.test(String(said || ""))) return false;
    // The card's quote holds no double quotes (run_state._quoted), so the words are compared the same way.
    var reason = plainText(shownAnswer(String(said).replace(given, "")))
      .replace(/[\u201c\u201e\u201f\u301d\u275d\u2760\u2e42\u{1f676}\u{1f678}\u00ab]/gu, "\u2018")
      .replace(/[\u201d\u301e\u301f\u2033\u275e\u02ba\u02ee\u{1f677}\u00bb]/gu, "\u2019")
      .replace(/["\uff02]/g, "'")
      .replace(/(['\u2018\u2019\u201a\u201b`\u00b4\u2032\u2035\u02b9\u02bb\u02bc\u02c8\uff07\uff40\u275b\u275c\u275f])['\u2018\u2019\u201a\u201b`\u00b4\u2032\u2035\u02b9\u02bb\u02bc\u02c8\uff07\uff40\u275b\u275c\u275f]+/g, "$1");
    return !!reason && plainText(note.text).indexOf("\u201c" + reason + "\u201d") >= 0;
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
    if (said && !shown && !onTheCard(lastRun, card.final_answer)) {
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
    if (report.abilities) listCard(box, "Tools", report.abilities.length ? [report.abilities.join(", ")] : [], "None.");
    var count = lastRun && lastRun.run_id === report.run_id ? [stepsText(lastRun.step_count)] : [];
    listCard(box, "Steps and cost", count.concat([costText(report.cost_usd)]), "");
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

  // The button that had the keyboard is gone or turned off: it goes to the message box, or to "Run again"
  // when there is no box.
  function keepFocus(held) {
    if (!nowhere(held)) return;
    // Behind the larger picture nothing can take the keyboard.
    var to = $("large").open ? "large-close" : $("message-input").disabled ? "again-btn" : "message-input";
    lateFocus(null, $(to));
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
    tools.again = {};
    // By id: the list of this task's model may not be read yet, or not at all.
    (run.abilities_changed || []).forEach(function (change) { tools.again[change.id] = change.on; });
    renderOptions();
    $("review-plan").checked = !!run.review_plan;
    $("schedule-on").checked = false;
    $("home-error").hidden = true;
    if (filesWanted(toolChoice())) fillAgainFolder(true); // known already: Start cannot get ahead of the folder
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
    renderOptions(); // the tools list is the person's own again
    renderGiven();
  }

  // The folder waits until the task takes folders (the server's setting, or its own switch), and goes if it no
  // longer does.
  function fillAgainFolder(answered) {
    if (!again) return;
    var on = filesWanted(toolChoice());
    if (again.given && answered && !on) again.folder = "missed";
    else if (again.folder !== "waiting") return;
    var path = String(again.run.work_folder);
    if (again.folder === "waiting" && answered && on && !given.files.length && path.indexOf("[secret]") < 0) {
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
      if (run.model.add_key) {
        lines.push("This task used " + run.model.name + ", which has no key saved.");
      } else if (!run.model.offered) {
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
    tools.again = null;
    $("again-note").hidden = true;
    setText($("again-note"), "");
  }

  function initEnded() {
    $("again-btn").addEventListener("click", runAgain);
    $("report-btn").addEventListener("click", toggleReport);
    $("report-download").addEventListener("click", function () {
      if (!currentRunId) return;
      downloadBundle("/observer/api/export/" + encodeURIComponent(currentRunId), currentRunId + ".zip", $("report-download"));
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
    var w = run.waiting;
    renderPlan(run.plan, run.over, !run.done && !run.over && run.status === "waiting_for_user" && !!w && w.kind === "plan");
    mergeSteps(steps);
    renderTail(run, steps);
    loadReportOnce(run);
  }

  // ---- live view ----
  function setLiveButton() {
    $("live-toggle").setAttribute("aria-pressed", live.on ? "true" : "false");
    $("live-text").textContent = live.on ? "Hide picture" : "Show picture";
  }

  function togglePictures() {
    live.on = !live.on;
    setLiveButton();
    if (!live.on) { quitReplay(false); closeLarge(); }
    if (lastRun) updateLiveView(lastRun);
    showPicture();
  }

  // The caption says what the picture on screen is.
  function setCaption(text) {
    $("live-caption").textContent = text || "";
    renderLargeHow();
  }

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
          // The stream carries one run's frames at a time. Once another run takes the screen, stop showing this
          // socket and fall back to the selected run's own screenshots (the status poll sets that up).
          var msg = null;
          try { msg = JSON.parse(ev.data); } catch (e) { /* not JSON: a step event the log shows */ }
          if (msg && (msg.type === "run_started" || msg.type === "run_on_screen") && msg.run_id) {
            if (msg.run_id === runId) {
              live.taken = null;
            } else {
              live.taken = runId;
              live.takes = (live.takes || 0) + 1;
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
    var planning = !(run.done || run.over) && run.status === "waiting_for_user" && !!run.waiting && run.waiting.kind === "plan"
      && !run.step_count;
    $("stage").classList.toggle("blank", planning);
    if (!live.on) {
      closeLive();
      clearImage();
      var busy = !run.done && !run.over && run.state === "working";
      showLiveNote("The picture is hidden." + (busy ? " Operon keeps working." : ""));
      return;
    }
    if (planning) {
      closeLive();
      clearImage();
      showLiveNote("The screen shows here once Operon starts.");
      return;
    }
    var ended = !!(run.done || run.over) || run.state === "never_started"; // or cut off before its first step
    if (ended || !run.live_view) {
      closeLive();
      if (lastShotUrl(run)) {
        loadShot(run);
      } else if (run.recent_steps && run.recent_steps.length) {
        clearImage();
        showLiveNote("No picture for this step.");
      } else if (!ended) {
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
  var control = { queue: Promise.resolve(), wheelDy: 0, wheelAt: null, wheelTimer: null, wheelRunId: null, clickAt: null, clickTimer: null, clickRunId: null, picture: null, was: false, mark: null, inputErrors: 0 };

  function inControl() { return !!(lastRun && lastRun.in_takeover && !lastRun.done && !lastRun.over); }
  function drivesLive() { return inControl() && !!lastRun.live_view; }

  // The card holds it, and so does the larger picture: that dialog covers the card, and only the one in
  // sight is read out (the page behind a modal dialog is inert, a closed dialog is not shown).
  function controlError(text) {
    setText($("control-error"), text || "");
    setText($("large-error"), text || "");
  }

  // What the person driving from the larger picture would otherwise read on the card and under the title.
  function renderLargeHow() {
    var how = "";
    if (inControl()) {
      how = "You're in control. " + $("control-hint").textContent;
      if (lastRun.live_view) {
        how += " " + $("control-escape").textContent;
        var caption = $("live-caption").textContent;
        if (!$("live-img").hidden && caption && caption !== "On screen now") how += " This picture is not live.";
      }
    }
    setText($("large-how"), how);
  }

  function updateControl(run) {
    var btn = $("control-btn");
    var on = !!run.in_takeover && !run.done && !run.over;
    // At the plan check nothing has a screen to take over yet: the card is the whole answer.
    // A give-up's card holds its own Take over (KAN-634), so it is not offered twice.
    var onCard = !!run.waiting && (run.waiting.kind === "plan" || run.waiting.kind === "gave_up");
    btn.hidden = !!(run.done || run.over) || (!on && onCard);
    btn.textContent = on ? "Hand back" : "Take over";
    btn.classList.toggle("black", on);
    btn.disabled = busy();
    $("control-banner").hidden = !on;
    $("run-ask").hidden = on;
    $("live-box").classList.toggle("in-control", on);
    $("frame").classList.toggle("in-control", on);
    var img = $("live-img");
    var keys = $("live-keys");
    var drive = on && !!run.live_view;
    img.classList.toggle("drivable", drive);
    $("live-box").classList.toggle("drivable", drive);
    keys.tabIndex = drive && !$("live-box").hidden ? 0 : -1;
    keys.setAttribute("aria-label", drive ? "Live view. You're in control: clicks and keys go to the run's browser. Press Ctrl+Escape to leave the live view." : "Type into the live view");
    setText($("control-hint"), run.live_view
      ? "Click and type in the picture. Operon waits until you hand back."
      : run.environment === "desktop"
        ? "Use your own mouse and keyboard. Press Hand back when you are done."
        : "Input cannot be sent from here: the live view is not showing this run. Press Hand back when you are done.");
    $("control-escape").hidden = !run.live_view;
    // The live view takes the keyboard when control arrives, if nobody is using it; a click on the picture does too.
    if (on && !control.was && drive && !img.hidden) lateFocus(control.mark, keys);
    if (on) control.mark = null;
    if (!drive) { keys.blur(); keys.value = ""; }
    if (!on) controlError("");
    control.was = on;
    renderLargeHow();
  }

  // Hand back may carry a note (the composer's text): the route takes {"note": text}, as the CLI sends it.
  function toggleControl(noteText) {
    if (!currentRunId || !lastRun || busy()) return;
    var handing = inControl();
    var runId = currentRunId;
    var path = "/app/api/runs/" + encodeURIComponent(runId) + (handing ? "/handback" : "/takeover");
    // The Hand back button takes the box's words with it, unless they were typed for something else.
    var typed = typeof noteText === "string" ? noteText : heldDraft() ? "" : $("message-input").value;
    var text = handing ? typed.trim() : "";
    var opts = { method: "POST" };
    if (text) opts.body = { note: text };
    var had = document.activeElement === $("control-btn");
    claim(runId);
    var mark = markKeyboard();
    control.mark = handing ? null : mark; // the live view's turn comes with the poll that shows control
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
      if (text) say(runId, text);
      if (run && run.run_id === currentRunId) {
        lastRun = Object.assign({}, lastRun, { in_takeover: run.in_takeover });
        // The button says what a press now does, before the next poll draws the rest.
        $("control-btn").textContent = run.in_takeover ? "Hand back" : "Take over";
      }
    }).catch(function (e) {
      control.mark = null;
      if (e && e.status === 401) return;
      if (e && e.runId && noteRefusal(runId, e)) return;
      tell(runId, noGoodAnswer(e)
        ? "Operon gave no good answer; the change may have gone through. Check who has control before you try again."
        : e.detail || "Could not change who has control.", text);
    }).then(function () {
      release(runId);
      // A button turned off loses the keyboard: it gets it back.
      if (had && runId === currentRunId) {
        lateFocus(mark, $("control-btn"));
        if (document.activeElement === $("control-btn")) mark.at = $("control-btn");
      }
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
        // A task the person has left: its input errors are not this task's to show.
        if ((e && e.status === 401) || currentRunId !== id) return;
        control.inputErrors += 1;
        // No answer at all, or any 5xx without Operon's own words (a call that crashed part-way): the input may
        // have run (KAN-435).
        if (noGoodAnswer(e)) {
          controlError("Operon gave no good answer; your input may have run. Check the screen before you send it again.");
          return;
        }
        controlError(e.detail);
        if (e.runId) {
          linkRefusal($("control-error"), e);
          linkRefusal($("large-error"), e);
        }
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
        $($("large").open ? "large-close" : "control-btn").focus();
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
  // ---- two runs side by side (KAN-640) ----
  // A page of its own at /app/runs/{id}/compare[/{other}], built from the server's comparison. Nothing here
  // polls: both runs have ended. ``compared`` is the open page, and ``token`` drops a late reply.
  var compared = null;

  function comparePath() {
    var m = /^\/app\/runs\/([^/]+)\/compare(?:\/([^/]+))?\/?$/.exec(window.location.pathname);
    return m ? { id: decodeURIComponent(m[1]), other: m[2] ? decodeURIComponent(m[2]) : null } : null;
  }

  function compareAddress(id, other) {
    return "/app/runs/" + encodeURIComponent(id) + "/compare" + (other ? "/" + encodeURIComponent(other) : "");
  }

  function freePictures() {
    Object.keys(compared.urls).forEach(function (url) { URL.revokeObjectURL(compared.urls[url]); });
    compared.urls = {};
  }

  function leaveCompare() {
    $("compare").hidden = true;
    $("app").classList.remove("on-compare");
    if (!compared) return;
    freePictures();
    compared = null;
  }

  function showCompare(id, other) {
    var pressed = document.activeElement === $("compare-btn"); // the button is about to be hidden
    dropPendingPointer();
    currentRunId = null;
    lastRun = null;
    $("app").classList.remove("on-home");
    $("app").classList.add("on-compare");
    $("home").hidden = true;
    $("run").hidden = true;
    $("compare").hidden = false;
    setPill("");
    document.title = "Compare \u00b7 Operon Run room";
    // Another pick keeps what is on the page until the answer comes, so the keyboard stays where it is.
    var same = compared && compared.id === id;
    if (!same) {
      if (compared) freePictures();
      compared = { id: id, urls: {} };
      $("cmp-title").textContent = "";
      $("cmp-cols").textContent = "";
      $("cmp-download").hidden = true;
      $("cmp-again").hidden = true;
      $("cmp-sum").textContent = "Loading...";
      if (pressed) $("cmp-back").focus();
    }
    compared.other = other;
    compared.data = null;
    $("cmp-download").hidden = true;
    var token = compared.token = {};
    loadCompare(token, 1);
  }

  function loadCompare(token, attempt) {
    var page = compared;
    var path = "/app/api/runs/" + encodeURIComponent(page.id) + "/compare";
    if (page.other) path += "/" + encodeURIComponent(page.other);
    function stale() { return compared !== page || page.token !== token; }
    Promise.all([api(path), api("/app/api/runs?limit=100").catch(function () { return null; })]).then(function (got) {
      if (stale()) return;
      var data = got[0];
      var rows = ((got[1] && got[1].runs) || []).filter(function (row) {
        return row.over && row.state !== "never_started" && row.run_id !== page.id;
      }).sort(function (a, b) { return (b.started_at || 0) - (a.started_at || 0); });
      if (!page.other) { // the newest run of the same task is picked for the person
        var twin = rows.filter(function (row) { return row.intent === data.first.intent; })[0];
        if (twin) { navigate(compareAddress(page.id, twin.run_id), true); return; }
      }
      page.data = data;
      page.rows = rows;
      page.alone = !!got[1] && !rows.length; // said only when the list itself answered
      page.picked = {};
      drawCompare();
    }).catch(function (e) {
      if (stale() || (e && e.status === 401)) return;
      if (!noGoodAnswer(e)) {
        compareFailed(e.status === 404 ? "This run is no longer on this computer." : e.detail);
        return;
      }
      if (attempt < 3) {
        setTimeout(function () { if (!stale()) loadCompare(token, attempt + 1); }, 700);
        return;
      }
      compareFailed("The comparison could not be loaded.");
    });
  }

  function compareFailed(words) {
    $("cmp-again").hidden = true;
    $("cmp-title").textContent = "";
    $("cmp-cols").textContent = "";
    $("cmp-sum").textContent = words;
  }

  function secondsText(s) {
    if (typeof s !== "number") return "Not recorded";
    return s < 60 ? s + " s" : Math.floor(s / 60) + " min " + (s % 60) + " s";
  }

  function whenRun(seconds) {
    if (typeof seconds !== "number") return "";
    var when = new Date(seconds * 1000);
    function two(n) { return (n < 10 ? "0" : "") + n; }
    return dayLabel(seconds, new Date()) + ", " + two(when.getHours()) + ":" + two(when.getMinutes());
  }

  // The picker: other runs that ended, those of the same task first.
  function comparePicker(intent, run) {
    var rows = compared.rows.slice();
    if (run && !rows.some(function (row) { return row.run_id === run.run_id; })) {
      rows.push({ run_id: run.run_id, intent: run.intent, started_at: run.started_at }); // older than the list
    }
    if (!rows.length) return null;
    var select = el("select", "cmp-pick");
    select.id = "cmp-pick";
    select.setAttribute("aria-label", "Compare with");
    if (!run) {
      var none = el("option", null, "Pick a run");
      none.value = "";
      none.disabled = none.selected = true;
      select.appendChild(none);
    }
    [["Same task", true], ["Other tasks", false]].forEach(function (group) {
      var found = rows.filter(function (row) { return (row.intent === intent) === group[1]; });
      if (!found.length) return;
      var box = select.appendChild(el("optgroup"));
      box.label = group[0];
      found.forEach(function (row) {
        var words = whenRun(row.started_at) || "Time not recorded";
        var option = el("option", null, group[1] ? words : words + " \u00b7 " + row.intent);
        option.value = row.run_id;
        if (run && row.run_id === run.run_id) option.selected = true;
        box.appendChild(option);
      });
    });
    select.addEventListener("change", function () {
      // In place of the address, so Back leaves the comparison and does not walk through the picks.
      if (select.value) navigate(compareAddress(compared.id, select.value), true);
    });
    return select;
  }

  function compareChanges(run) {
    var box = el("div", "cmp-changes");
    run.changes.forEach(function (change) {
      box.appendChild(el("b", null, change.label));
      box.appendChild(el("span", null, change.value));
    });
    return box;
  }

  function compareOutcome(run, differentTasks) {
    var box = el("div", "cmp-outcome");
    if (differentTasks) box.appendChild(el("p", "cmp-soft", run.intent));
    var tone = run.state === "finished" ? " ok" : run.state === "couldnt_finish" ? " bad" : "";
    box.appendChild(el("p", "cmp-end" + tone, run.state_label));
    // A run that did not finish says why, in the words its own page uses.
    var words = run.state === "finished" ? shownAnswer(run.answer || "") : (run.state_note && run.state_note.title) || "";
    if (words) box.appendChild(el("p", "cmp-answer", words));
    return box;
  }

  function compareNumbers(run) {
    var list = el("dl", "cmp-numbers");
    [["Steps", String(run.steps), true], ["Time", secondsText(run.seconds), typeof run.seconds === "number"],
      ["Cost", typeof run.cost_usd === "number" ? costText(run.cost_usd) : "Not recorded",
        typeof run.cost_usd === "number"]].forEach(function (item) {
      var part = list.appendChild(el("div"));
      part.appendChild(el("dt", null, item[0]));
      part.appendChild(el("dd", item[2] ? null : "none", item[1]));
    });
    return list;
  }

  // The screen of the picked step. A picture is fetched once and kept while the page is open.
  function drawShot(figure, step) {
    figure.textContent = "";
    var box = figure.appendChild(el("div", "cmp-picture"));
    var caption = step ? "The screen " + (step.screen_before ? "before" : "after") + " step " + step.step : "";
    if (caption) figure.appendChild(el("figcaption", null, caption));
    var url = step && step.screenshot_url;
    if (!url) { box.textContent = "No picture was saved for this step."; return; }
    var page = compared;
    var wanted = figure.wanted = {};
    function show() {
      var img = el("img");
      img.alt = caption;
      img.src = page.urls[url];
      box.textContent = "";
      box.appendChild(img);
    }
    function fetchIt(attempt) {
      fetch(url, { headers: { "X-API-Key": getKey() }, cache: "no-store" })
        .then(function (res) { if (!res.ok) throw new Error("no image"); return res.blob(); })
        .then(function (blob) {
          if (compared !== page || figure.wanted !== wanted) return;
          if (!page.urls[url]) page.urls[url] = URL.createObjectURL(blob);
          show();
        })
        .catch(function () {
          if (compared !== page || figure.wanted !== wanted) return;
          if (attempt < 3) { setTimeout(function () { fetchIt(attempt + 1); }, 400); return; }
          box.textContent = "The picture could not be loaded.";
        });
    }
    if (page.urls[url]) show(); else fetchIt(1);
  }

  function compareSteps(run, side, differFrom, figure) {
    var list = el("ol", "cmp-steps");
    list.setAttribute("aria-label", "Steps");
    var steps = run.step_list;
    var picked = steps.length - 1; // the last step is picked at first
    var buttons = [];
    function pick(index) {
      buttons.forEach(function (button, i) { button.setAttribute("aria-pressed", i === index ? "true" : "false"); });
      drawShot(figure, steps[index]);
    }
    steps.forEach(function (step, i) {
      if (i === differFrom) list.appendChild(el("li", "cmp-split", "From here they differ"));
      var button = list.appendChild(el("li")).appendChild(el("button", "cmp-step"));
      button.type = "button";
      button.id = "cmp-" + side + "-" + i;
      var mark = button.appendChild(el("span", "cmp-mark" + (step.ok ? "" : " bad")));
      var icon = $(step.ok ? "cmp-ok" : "cmp-no").content;
      if (icon) mark.appendChild(icon.cloneNode(true));
      mark.appendChild(el("span", "sr-only", step.ok ? "Done" : "Failed"));
      button.appendChild(el("span", "cmp-label", plainLabel(step.label)));
      if (typeof step.seconds === "number") button.appendChild(el("small", null, secondsText(step.seconds)));
      button.addEventListener("click", function () { pick(i); });
      buttons.push(button);
    });
    pick(picked);
    return list;
  }

  // Seven parts in each column, empty ones too, so the two stay level.
  // ``from`` is the task of the run the person came from: its runs are "Same task" in the picker.
  function compareColumn(data, side, from) {
    var run = data[side];
    var name = side === "first" ? "First run" : "Second run";
    var box = el("section", "cmp-run");
    box.setAttribute("aria-label", name);
    var head = box.appendChild(el("header", "cmp-head"));
    head.appendChild(el("h2", null, name));
    var other = !run || run.run_id !== compared.id; // the picker is over the run the person did not come from
    var picker = other ? comparePicker(from, run) : null;
    if (picker) head.appendChild(picker);
    else if (run) head.appendChild(el("span", "cmp-soft", whenRun(run.started_at)));
    if (!run) {
      box.appendChild(el("p", "cmp-soft cmp-empty",
        compared.alone ? "No other run to compare with yet." : "Pick a run, or run this task again with changes."));
      return box;
    }
    box.appendChild(compareChanges(run));
    box.appendChild(compareOutcome(run, data.different_tasks));
    box.appendChild(compareNumbers(run));
    var notes = box.appendChild(el("p", "cmp-notes"));
    [run.time_note, run.takeover_note].forEach(function (note) { if (note) notes.appendChild(el("span", null, note)); });
    var figure = el("figure", "cmp-shot");
    var list = compareSteps(run, side, data.differ_from, figure);
    box.appendChild(run.step_list.length ? figure : el("div"));
    box.appendChild(list);
    return box;
  }

  function drawCompare() {
    var data = compared.data;
    var held = document.activeElement && document.activeElement.id;
    $("cmp-title").textContent = data.different_tasks ? "" : data.first.intent;
    var sum = $("cmp-sum");
    sum.textContent = data.sentence;
    if (data.caveat) sum.appendChild(el("span", "cmp-soft", " " + data.caveat));
    $("cmp-download").hidden = !data.second;
    $("cmp-again").hidden = false;
    var cols = $("cmp-cols");
    cols.textContent = "";
    var from = data.second && data.second.run_id === compared.id ? data.second : data.first;
    var changed = data.first.changes.length || (data.second && data.second.changes.length);
    cols.classList.toggle("unchanged", !changed);
    cols.appendChild(compareColumn(data, "first", from.intent));
    cols.appendChild(compareColumn(data, "second", from.intent));
    if (held && $(held) && $(held) !== document.activeElement) $(held).focus({ preventScroll: true });
  }

  function initCompare() {
    $("compare-btn").addEventListener("click", function () {
      // A run made with "Run again with changes" is compared with the run it was made from.
      if (currentRunId) navigate(compareAddress(currentRunId, lastRun && lastRun.compare_with));
    });
    $("cmp-back").addEventListener("click", function () {
      if (compared) navigate("/app/runs/" + encodeURIComponent(compared.id));
    });
    $("cmp-download").addEventListener("click", function () {
      var data = compared && compared.data;
      if (!data || !data.second) return;
      var path = compareAddress(data.first.run_id, data.second.run_id).replace("/app/", "/app/api/") + "/download";
      downloadBundle(path, "comparison-" + data.first.run_id + "-" + data.second.run_id + ".zip", $("cmp-download"));
    });
  }

  // ---- run again with changes (KAN-640) ----
  var openWhenOver = null; // the run just started from the box, while its page stays open
  var redo = null;        // the open box; a late reply for a closed one is dropped
  var REDO_ASKS = {
    auto: "Operon can book, buy or send without asking you.",
    ask: "Operon asks you before every step.",
    risky: "Operon does not ask before every booking or message. To be asked, choose Before every step."
  };

  // Its end opens the comparison, unless the person stopped it or is busy with the page.
  function compareWhenOver(run) {
    if (openWhenOver !== run.run_id) return;
    openWhenOver = null;
    if (!run.compare_with || (run.state !== "finished" && run.state !== "couldnt_finish")) return;
    if ($("message-input").value.trim() || $("large").open || $("app").classList.contains("in-settings")) return;
    navigate(compareAddress(run.compare_with, run.run_id));
  }

  function closeRedo() {
    if ($("redo-box").open) $("redo-box").close();
    redo = null;
  }

  function openRedo(runId) {
    redo = { id: runId, tools: {}, data: null, first: null, starting: false };
    $("redo-tools-rows").built = null; // another run's rows may sit there
    $("redo-tools-rows").hidden = true;
    $("redo-tools-btn").setAttribute("aria-expanded", "false");
    $("redo-form").hidden = true;
    showNote("redo-why", "");
    showNote("redo-model-why", "");
    showNote("redo-error", "");
    setText($("redo-cost"), "Loading...");
    $("redo-start").disabled = true;
    $("redo-cancel").disabled = false;
    $("redo-box").showModal();
    loadRedo();
  }

  // The box for the model and "Ask me" picked: which tools there are depends on both.
  function loadRedo() {
    var box = redo, query = [];
    if (box.first) {
      if (box.model) query.push("model=" + encodeURIComponent(box.model));
      query.push("permission_mode=" + box.mode);
    }
    var token = box.token = {};
    box.data = null;
    $("redo-start").disabled = true;
    showNote("redo-why", ""); // about the pick before this one
    showNote("redo-model-why", "");
    function stale() { return redo !== box || box.token !== token; }
    api("/app/api/runs/" + encodeURIComponent(box.id) + "/again" + (query.length ? "?" + query.join("&") : ""))
      .then(function (data) {
        if (stale()) return;
        box.data = data;
        if (!box.first) {
          box.first = data;
          box.model = data.model;
          box.mode = data.permission_mode;
        }
        renderRedo();
      }).catch(function (e) {
        if (stale() || (e && e.status === 401)) return;
        setText($("redo-cost"), "");
        showNote("redo-why", noGoodAnswer(e) ? "Operon didn't answer. Close this and try again." : e.detail);
      });
  }

  // What the person switched away from the first run's value. A grey row keeps the switch for a model it works
  // with, and sends nothing until then.
  function redoTools() { return sentTools(redo.data.rows, redo.tools) || {}; }

  function setRedoTool(id, on) {
    redo.tools[id] = on;
    if (id === "structure" && on) redo.tools.structure_read = true; // clicking by name reads the names too
    if (id === "structure_read" && !on) redo.tools.structure = false;
    renderRedo();
  }

  function redoChanges() {
    var data = redo.data;
    return data ? Object.keys(redoTools()).length + data.cannot_repeat.length + data.greyed_were_on : 0;
  }

  function redoCost() {
    var data = redo.data;
    var words = typeof data.cost_usd === "number" ? "The first run cost " + costText(data.cost_usd) + "."
      : "The first run's cost was not recorded.";
    var unpriced = data.rows.some(function (row) { return row.unpriced && toolOn(row, redo.tools); });
    if (unpriced || data.no_limit.indexOf(redo.model) >= 0 || data.limit_usd === null) return words + " No dollar limit works for this one.";
    return words + " This one stops at about " + costText(data.limit_usd) + ".";
  }

  function redoNotes() {
    var data = redo.data, notes = [];
    if (data.model_note) notes.push(data.model_note);
    if (data.same_folder) notes.push("It works in the same folder, with what the first run changed.");
    if (data.new_folder) notes.push("The first run had no folder. This one also works in the folder set in OPERON_WORK_FOLDER.");
    if (data.cannot_repeat.length) notes.push("Cannot be repeated now: " + data.cannot_repeat.join(", ") + ".");
    var back = data.rows.filter(function (row) { return row.off_now && toolOn(row, redo.tools); })
      .map(function (row) { return row.name; });
    if (back.length) notes.push("Used in the first run, but off in Operon's settings now: " + back.join(", ") + ".");
    if (data.not_recorded.length > 6) {
      notes.push("The first run's tools were not all recorded. Those are as Operon's settings have them now.");
    } else if (data.not_recorded.length) {
      notes.push("Not recorded for the first run, so as Operon's settings have it now: " + data.not_recorded.join(", ") + ".");
    }
    return notes.join(" ");
  }

  function renderRedo() {
    var data = redo.data;
    if (!data) return; // still being read, or it could not be: a switch is kept and painted with the answer
    $("redo-form").hidden = false;
    $("redo-model-field").hidden = !data.models;
    if (data.models) fillSelect($("redo-model"), data.models.options.map(function (o) {
      var item = modelItem(o); // the name alone: what it costs is said at the foot
      item.text = o.name;
      return item;
    }), redo.model);
    $("redo-mode").value = redo.mode;
    buildTools($("redo-tools-rows"), data.rows, "redo-", setRedoTool);
    paintTools(data.rows, redo.tools, "redo-");
    var changed = redoChanges();
    setText($("redo-tools-words"), changed ? changed + " changed" : "Same as the first run");
    showNote("redo-notes", redoNotes());
    setText($("redo-warn"), REDO_ASKS[redo.mode]);
    showNote("redo-why", data.why_not || "");
    showNote("redo-model-why", data.model_why || "");
    setText($("redo-cost"), redoCost());
    // Nothing to start until something differs from the first run.
    var differs = changed || !!data.model_note || redo.model !== redo.first.model || redo.mode !== redo.first.permission_mode;
    $("redo-start").disabled = redo.starting || !!data.why_not || !!data.model_why || !differs;
  }

  function startRedo() {
    var box = redo;
    if (!box || !box.data || box.starting) return;
    box.starting = true;
    $("redo-start").disabled = true;
    $("redo-cancel").disabled = true;
    showNote("redo-error", "");
    var body = { permission_mode: box.mode, abilities: redoTools() };
    if (box.data.models && box.model) body.model = box.model;
    api("/app/api/runs/" + encodeURIComponent(box.id) + "/again", { method: "POST", body: body }).then(function (run) {
      refreshRuns();
      if (redo !== box) return; // the person left; the task is in the list
      openWhenOver = run.run_id;
      closeRedo();
      navigate("/app/runs/" + encodeURIComponent(run.run_id));
    }).catch(function (e) {
      refreshRuns();
      if (redo !== box || (e && e.status === 401)) return;
      box.starting = false;
      $("redo-cancel").disabled = false;
      renderRedo();
      showNote("redo-error", noGoodAnswer(e)
        ? "Operon didn't answer, and the task may have started. Look in your tasks before you press Start again."
        : e.detail || "Could not start the task.");
      linkRefusal($("redo-error"), e);
    });
  }

  function initRedo() {
    $("cmp-again").addEventListener("click", function () {
      var data = compared && compared.data;
      // The older run; with two different tasks, the task the person came from.
      if (data) openRedo(data.different_tasks ? compared.id : data.first.run_id);
    });
    $("redo-model").addEventListener("change", function () {
      if (!redo) return;
      redo.model = $("redo-model").value;
      loadRedo();
    });
    $("redo-mode").addEventListener("change", function () {
      if (!redo) return;
      redo.mode = $("redo-mode").value;
      loadRedo();
    });
    $("redo-tools-btn").addEventListener("click", function () {
      var open = $("redo-tools-rows").hidden;
      $("redo-tools-rows").hidden = !open;
      $("redo-tools-btn").setAttribute("aria-expanded", open ? "true" : "false");
    });
    $("redo-start").addEventListener("click", startRedo);
    $("redo-cancel").addEventListener("click", closeRedo);
    // Escape does not drop a start that is on its way.
    $("redo-box").addEventListener("cancel", function (ev) { if (redo && redo.starting) ev.preventDefault(); });
    $("redo-box").addEventListener("close", function () { if (!$("redo-box").open) redo = null; });
  }

  function init() {
    readFragmentKey();
    setSidebar(false);

    SAMPLES.forEach(function (sample, i) {
      var text = sample[1];
      var b = el("button", "sample");
      var icon = $("sample-icon-" + i).content;
      if (icon) b.appendChild(icon.cloneNode(true));
      b.appendChild(el("span", "", sample[0]));
      b.title = text;
      b.type = "button";
      b.addEventListener("click", function () {
        $("task-input").value = text;
        dropAgain();
        renderOptions();
        $("task-input").focus();
      });
      $("samples").appendChild(b);
    });

    $("set-max").value = String(settings.maxSteps);
    renderMode();

    $("task-form").addEventListener("submit", submitTask);
    $("task-input").addEventListener("input", growTask);
    // Shown again, or another width: the same words take another height. A frame later, so that setting the
    // height is not answered inside the observer's own call.
    if (window.ResizeObserver) {
      new window.ResizeObserver(function () { window.requestAnimationFrame(growTask); }).observe($("task-input"));
    }
    initTaskFiles();
    initTools();
    initSchedule();
    initReplay();
    initLarge();
    initEnded();
    initCompare();
    initRedo();
    $("task-input").addEventListener("keydown", function (ev) {
      if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); $("task-form").requestSubmit(); }
    });
    ["new-run", "rail-new"].forEach(function (id) {
      $(id).addEventListener("click", function () {
        if (currentRunId !== null || compared) { navigate("/app"); return; }
        toggleSettings(false);
        setSidebar(false);
        $("task-input").focus();
      });
    });
    $("history-btn").addEventListener("click", function () {
      setSidebar(true);
      $("side-close").focus();
    });
    $("side-close").addEventListener("click", closeHistory);
    $("scrim").addEventListener("click", closeHistory);
    $("sidebar").addEventListener("keydown", function (ev) {
      if ($("app").classList.contains("history")) wrapTab(ev);
    });
    $("sidebar-toggle").addEventListener("click", function () {
      var open = $("sidebar").hidden;
      setSidebar(open);
      if (open) $("new-run").focus();
    });
    window.matchMedia(WIDE).addEventListener("change", function () { setSidebar(false); });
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

    $("stop-run").addEventListener("click", askStop);
    $("stop-keep").addEventListener("click", keepGoing);
    $("stop-yes").addEventListener("click", function () { keepGoing(); stopRun(); });
    $("steps-fold").addEventListener("click", function () {
      if (!stepLog) return;
      stepLog.folded = !stepLog.folded;
      renderFold(lastRun);
    });
    $("shots").addEventListener("keydown", arrowShots);
    $("message-input").addEventListener("input", function () {
      if (!$("message-input").value.trim()) {
        draftFor = null;
        if (heldFor !== null) { $("message-note").hidden = true; heldFor = null; }
      }
      else if (draftFor === null) draftFor = boxPurpose(lastRun);
    });
    $("composer").addEventListener("submit", sendMessage);

    $("live-toggle").addEventListener("click", togglePictures);
    initControl();
    $("live-back").addEventListener("click", function () {
      var row = stepLog && stepLog.rows[view.picked];
      view.picked = null;
      showPicture();
      // Its own button is gone: the keyboard goes back to the step.
      // In the larger picture the step is behind the dialog: Close takes it.
      if ($("large").open) $("large-close").focus();
      else if (row) (stepLog.folded ? row.thumb : row.button).focus({ preventScroll: true });
      toNewest();
    });
    // Only drawn: the click itself is sent by initControl, from the same fractions.
    $("live-img").addEventListener("click", function (ev) {
      var at = drivesLive() && imageRatio(ev);
      if (!at) return;
      view.you = at;
      placePointer();
    });
    ["live-img", "step-img"].forEach(function (id) {
      $(id).addEventListener("load", function () { fitStage(); placePointer(); });
    });
    if (window.ResizeObserver) new window.ResizeObserver(function () { placePointer(true); }).observe($("stage"));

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
      // A key the live view sent to the run is the run's; the larger picture closes itself.
      if (ev.defaultPrevented || $("large").open) return;
      if (ev.key === "Escape" && $("folder-panel").open) { closePicker(); return; }
      if (ev.key !== "Escape" || !$("connect").hidden) return;
      if (!$("tools-list").hidden) { showTools(false); $("tools-btn").focus(); return; }
      if (!$("home").hidden && !$("add-menu").hidden) { closeAddMenu(); return; }
      // The topmost thing goes first: the list over the page, Settings, and only then what is on the task.
      if ($("app").classList.contains("history")) { closeHistory(); return; }
      if (!isWide() && !$("sidebar").hidden) { setSidebar(false); $("sidebar-toggle").focus(); return; }
      if (!$("settings-panel").hidden) { toggleSettings(false, true); return; }
      if (stopAsked) { keepGoing(); return; }
      if (replay.key) quitReplay(true);
    });

    // What the person does, seen before anything acts on it (see LATE FOCUS).
    ["keydown", "pointerdown", "input"].forEach(function (name) {
      document.addEventListener(name, function () { acts += 1; }, true);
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
      if (currentRunId !== null || compared) return;
      refreshInterrupted(); // a restart with the page open shows up
      refreshSchedules();
      loadDefaults(); // the server may have been restarted
    }, 5000);
  }

  init();
})();
