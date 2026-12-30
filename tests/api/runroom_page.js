// A stand-in page for the Run room's own script, for tests/api/test_runroom_chat.py: the elements of
// index.html, a scripted server, clicks, keys and timers. No browser and no layout: a test sets the sizes it needs.
"use strict";
const fs = require("fs");
const vm = require("vm");

const VOID = new Set(["meta", "link", "img", "input", "br", "path", "circle"]);

function page(room, options) {
  const opts = options || {};
  const doc = { activeElement: null, title: "", on: {}, first: {} };
  const watchers = [];

  function element(tag) {
    const attrs = {}, on = {}, classes = new Set();
    const node = {
      tagName: tag.toUpperCase(), tag, attrs, on, childNodes: [], parentNode: null, own: "",
      value: "", checked: false, disabled: false, open: false, tabIndex: 0, dataset: {},
      scrollTop: 0, scrollLeft: 0, scrollHeight: 0, scrollWidth: 0, clientHeight: 0, clientWidth: 0,
      offsetLeft: 0, offsetTop: 0, offsetWidth: 0, naturalWidth: 0, naturalHeight: 0, inert: false,
      style: { setProperty(k, v) { this[k] = v; } },
      get id() { return attrs.id || ""; }, set id(v) { attrs.id = String(v); },
      get className() { return [...classes].join(" "); },
      set className(v) { classes.clear(); String(v).split(/\s+/).filter(Boolean).forEach((c) => classes.add(c)); },
      classList: {
        add: (...c) => c.forEach((x) => classes.add(x)), remove: (...c) => c.forEach((x) => classes.delete(x)),
        contains: (c) => classes.has(c),
        toggle(c, force) {
          const want = force === undefined ? !classes.has(c) : !!force;
          if (want) classes.add(c); else classes.delete(c);
          return want;
        },
      },
      get hidden() { return "hidden" in attrs; },
      set hidden(v) { if (v) attrs.hidden = ""; else delete attrs.hidden; },
      get src() { return attrs.src || ""; }, set src(v) { attrs.src = String(v); },
      get href() { return attrs.href || ""; }, set href(v) { attrs.href = String(v); },
      setAttribute(k, v) { if (k === "class") node.className = v; else attrs[k] = String(v); },
      getAttribute(k) { return k in attrs ? attrs[k] : null; },
      removeAttribute(k) { delete attrs[k]; },
      get children() { return node.childNodes; },
      get firstChild() { return node.childNodes[0] || null; },
      get firstElementChild() { return node.childNodes[0] || null; },
      cloneNode(deep) {
        const copy = element(tag);
        Object.assign(copy.attrs, attrs);
        if (deep) node.childNodes.forEach((c) => copy.appendChild(c.cloneNode(true)));
        return copy;
      },
      appendChild(c) { return node.insertBefore(c, null); },
      insertBefore(c, before) {
        if (c.parentNode) c.remove();
        const at = before ? node.childNodes.indexOf(before) : node.childNodes.length;
        node.childNodes.splice(at, 0, c);
        c.parentNode = node;
        return c;
      },
      remove() {
        if (!node.parentNode) return;
        node.parentNode.childNodes.splice(node.parentNode.childNodes.indexOf(node), 1);
        node.parentNode = null;
      },
      get textContent() { return node.own + node.childNodes.map((c) => c.textContent).join(""); },
      set textContent(v) {
        node.childNodes.forEach((c) => { c.parentNode = null; });
        node.childNodes = [];
        node.own = String(v);
      },
      get isConnected() { return !!up(node, (n) => n === doc.body); },
      contains(other) { return !!up(other, (n) => n === node); },
      closest(sel) { return up(node, (n) => matches(n, sel)); },
      querySelector(sel) { return all(node).find((n) => matches(n, sel)) || null; },
      querySelectorAll(sel) { return all(node).filter((n) => matches(n, sel)); },
      addEventListener(name, fn) { (on[name] = on[name] || []).push(fn); },
      focus() { if (!node.disabled && !up(node, (n) => n.hidden || n.inert)) doc.activeElement = node; },
      blur() { if (doc.activeElement === node) doc.activeElement = doc.body; },
      click() { if (!node.disabled) fire(node, "click"); },
      showModal() { node.open = true; },
      close() { node.open = false; fire(node, "close"); },
      getBoundingClientRect() { return node.rect || { top: 0, left: 0, right: 0, bottom: 0, width: 0, height: 0 }; },
      getClientRects() { return up(node, (n) => n.hidden || (n.tag === "dialog" && !n.open)) ? [] : [1]; },
    };
    return node;
  }

  function up(node, test) {
    for (let n = node; n; n = n.parentNode) if (test(n)) return n;
    return null;
  }
  const all = (node) => node.childNodes.flatMap((c) => [c, ...all(c)]);
  function matches(node, sel) {
    return sel.split(",").some((one) => {
      const parts = one.trim().split(/\s+/);
      const simple = (n, s) => {
        const m = /^([a-z0-9]*)((?:[#.][\w-]+|\[[^\]]+\]|:[\w-]+(?:\([^)]*\))?)*)$/i.exec(s);
        if (!m || (m[1] && n.tag !== m[1])) return false;
        return (m[2].match(/[#.][\w-]+|\[[^\]]+\]|:[\w-]+(?:\([^)]*\))?/g) || []).every((bit) => {
          if (bit[0] === "#") return n.id === bit.slice(1);
          if (bit[0] === ".") return n.classList.contains(bit.slice(1));
          if (bit === ":checked") return n.checked;
          if (bit === ":not(:disabled)") return !n.disabled;
          const attr = /^\[([\w-]+)(?:="([^"]*)")?\]$/.exec(bit);
          const got = attr[1] === "value" ? n.value : n.attrs[attr[1]];
          return attr[2] === undefined ? got !== undefined : got === attr[2];
        });
      };
      if (!simple(node, parts.pop())) return false;
      let at = node.parentNode;
      while (parts.length) {
        const want = parts.pop();
        at = up(at, (n) => simple(n, want));
        if (!at) return false;
        at = at.parentNode;
      }
      return true;
    });
  }

  function parse(html) {
    const root = element("#root");
    let at = root;
    const token = /<!--[\s\S]*?-->|<!DOCTYPE[^>]*>|<\/([a-z0-9]+)\s*>|<([a-z0-9]+)((?:\s+[\w:-]+(?:="[^"]*")?)*)\s*\/?>|([^<]+)/gi;
    for (const [whole, close, tag, attrs, text] of html.matchAll(token)) {
      if (close) {
        const open = up(at, (n) => n.tag === close);
        if (open && open.parentNode) at = open.parentNode;
      } else if (tag) {
        const node = element(tag);
        for (const [, name, value] of (attrs || "").matchAll(/([\w:-]+)(?:="([^"]*)")?/g)) {
          node.setAttribute(name, value || "");
          if (name === "value") node.value = value;
          if (name === "checked") node.checked = true;
          if (name === "disabled") node.disabled = true;
          if (name === "tabindex") node.tabIndex = Number(value);
        }
        at.appendChild(node);
        if (!VOID.has(tag) && !whole.endsWith("/>")) at = node;
      } else if (text && text.trim() && !at.childNodes.length) {
        at.own = text.replace(/\s+/g, " ").trim();
      }
    }
    return root;
  }

  const root = parse(fs.readFileSync(room + "/index.html", "utf8"));
  doc.body = root.querySelector("body");
  doc.activeElement = doc.body;
  doc.getElementById = (id) => all(root).find((n) => n.id === id) || null;
  doc.createElement = element;
  doc.querySelector = (sel) => root.querySelector(sel);
  doc.querySelectorAll = (sel) => root.querySelectorAll(sel);
  // A capture listener on the document hears an event before anything on the way down to it.
  doc.addEventListener = (name, fn, capture) => { const at = capture ? doc.first : doc.on; (at[name] = at[name] || []).push(fn); };
  const $ = (id) => doc.getElementById(id);

  // Runs the listeners on the node and above it, as a browser bubbles an event.
  function fire(node, type, extra) {
    const ev = Object.assign({ type, target: node, button: 0, defaultPrevented: false,
      preventDefault() { this.defaultPrevented = true; } }, extra);
    (doc.first[type] || []).forEach((fn) => fn(ev));
    for (let n = node; n; n = n.parentNode) { ev.currentTarget = n; (n.on[type] || []).forEach((fn) => fn(ev)); }
    (doc.on[type] || []).forEach((fn) => fn(ev));
    return ev;
  }

  const server = { run: null, posts: [], fetched: [], others: [], fail: null, alerts: [] };
  const timers = [];
  const intervals = [];
  const held = [];
  let made = 0;
  function reply(path, method, body) {
    // A test's own answers, by path (the compare page's).
    if (method === "GET" && server.replies && path in server.replies) return server.replies[path];
    if (method !== "GET") {
      server.posts.push([path.replace("/app/api/runs/", ""), body]);
      return server.fail || [200, {}];
    }
    if (path === "/app/api/runs/r1") return [200, server.run];
    if (path === "/app/api/runs/r2" && server.second) return [200, server.second];
    if (path === "/app/api/runs/gone") return [404, { detail: "no such task" }];
    if (path === "/app/api/runs/r1/report") return [200, { run_id: "r1", state: server.run.state, cost_usd: 0.04,
      summary_card: { done: [], values: [], checked: [], could_not: [], final_answer: "" } }];
    if (path.startsWith("/app/api/runs?")) return [200, { runs: server.others }];
    if (path === "/app/api/interrupted") return [200, { runs: server.interrupted || [] }];
    if (path === "/app/api/defaults") {
      return [200, Object.assign({ permission_mode: "risky", max_steps: 25, models: {} }, server.defaults)];
    }
    if (path === "/app/api/task-files") return [200, server.taskFiles || { on: false }];
    return [200, { runs: [], schedules: [] }];
  }
  function fetch(path, init) {
    const method = (init && init.method) || "GET";
    if (path.startsWith("/shot/")) {
      server.fetched.push(path);
      if (server.holdShots) return new Promise(() => {}); // still on its way
      return Promise.resolve({ ok: true, status: 200, blob: () => Promise.resolve({}) });
    }
    // The open task's first answer can be made to hang.
    if (method === "GET" && server.slowRun && path === "/app/api/runs/r1") return new Promise(() => {});
    // A test may answer a read itself, at once or later: ``server.get(path)`` returns a promise, or nothing.
    const own = method === "GET" && server.get && server.get(path);
    if (own) return own;
    const [status, body] = reply(path, method, init && init.body ? JSON.parse(init.body) : undefined);
    const answer = { ok: status < 400, status, json: () => Promise.resolve(body) };
    // A test may hold what was sent: it stays on its way until the test calls release().
    if (method === "GET" && (server.holdPaths || []).includes(path)) return new Promise((r) => held.push(() => r(answer)));
    if (method !== "GET" && server.hold) return new Promise((r) => held.push(() => r(answer)));
    return Promise.resolve(answer);
  }

  const window = {
    matchMedia: (q) => ({ matches: q.includes("min-width") ? !opts.narrow : false, addEventListener() {} }),
    addEventListener() {}, alert: (words) => server.alerts.push(words), confirm: () => false,
    location: { pathname: opts.path || "/app/runs/r1", search: "", hash: "" },
  };
  if (opts.observer) {
    window.IntersectionObserver = class {
      constructor(fn) { this.fn = fn; this.nodes = []; watchers.push(this); }
      observe(node) { this.nodes.push(node); }
      disconnect() { this.nodes = []; }
    };
  }
  const context = {
    document: doc, window, fetch, console, JSON, Object, String, Number, Math, Array, Promise, RegExp, Date, Error,
    encodeURIComponent, decodeURIComponent, parseInt, parseFloat, isNaN,
    location: window.location,
    history: { pushState(a, b, to) { window.location.pathname = to; }, replaceState(a, b, to) { window.location.pathname = to; } },
    localStorage: { getItem: (k) => (k === "operon.apiKey" ? "key" : (opts.stored || {})[k] || null),
      setItem() {}, removeItem() {} },
    URL: { createObjectURL: () => "blob:" + (++made), revokeObjectURL() {} },
    URLSearchParams,
    setTimeout(fn, ms) { timers.push({ fn, ms: ms || 0, done: false }); return timers.length; },
    clearTimeout(id) { if (timers[id - 1]) timers[id - 1].done = true; },
    setInterval: (fn) => { intervals.push(fn); return intervals.length; }, clearInterval() {},
  };
  window.document = doc;
  // A test may set the clock: ``opts.clock.now`` (milliseconds) is what the page reads as the time.
  if (opts.clock) {
    context.Date = class extends Date {
      constructor(...args) { if (args.length) super(...args); else super(opts.clock.now); }
      static now() { return opts.clock.now; }
    };
  }
  // A test that wants the live view's socket takes it from ``sockets`` and speaks for the server.
  const sockets = [];
  if (opts.socket) context.WebSocket = class { constructor() { sockets.push(this); } close() {} };
  vm.createContext(context);

  const settle = async () => {
    for (let round = 0; round < 6; round++) {
      await new Promise((r) => setImmediate(r));
      timers.filter((t) => !t.done && t.ms === 0).forEach((t) => { t.done = true; t.fn(); });
    }
  };

  const api = {
    $, doc, server, watchers, fire, settle, all,
    sockets,
    // What the page does every few seconds, once.
    async tick() { intervals.forEach((fn) => fn()); await settle(); },
    // The delays of the timers still to run.
    timers: () => timers.filter((t) => !t.done).map((t) => t.ms),
    async release(lastFirst) {
      const waiting = held.splice(0);
      if (lastFirst) waiting.reverse();
      for (const go of waiting) { go(); await settle(); }
    },
    async open(run) {
      server.run = run;
      vm.runInContext(fs.readFileSync(room + "/runroom.js", "utf8"), context);
      await settle();
    },
    // The next poll brings this run.
    async poll(run) {
      server.run = run;
      const next = timers.filter((t) => !t.done && t.ms >= 500).pop();
      if (!next) throw new Error("the page is not polling");
      next.done = true;
      next.fn();
      await settle();
    },
    async click(node) {
      const target = typeof node === "string" ? $(node) : node;
      if (!target || up(target, (n) => n.hidden)) throw new Error("nothing to click: " + node);
      if (target.disabled) throw new Error("disabled: " + node);
      target.focus();
      fire(target, "click");
      if (target.tag === "button" && target.attrs.type === "submit") fire(up(target, (n) => n.tag === "form"), "submit");
      await settle();
    },
    async key(name, extra) {
      const ev = fire(doc.activeElement || doc.body, "keydown", Object.assign({ key: name }, extra));
      await settle();
      return ev;
    },
    async type(words) {
      $("message-input").value = words;
      fire($("message-input"), "input");
      await settle();
    },
    async send() {
      fire($("composer"), "submit");
      await settle();
    },
    button: (words) => all(root).find((n) => n.tag === "button" && n.textContent === words && !up(n, (m) => m.hidden)),
    shown: (id) => (up($(id), (n) => n.hidden) ? "" : $(id).textContent),
    focused: () => {
      const n = doc.activeElement;
      return !n || n === doc.body ? "" : n.id || n.className || n.tag;
    },
  };
  return api;
}

module.exports = page;
