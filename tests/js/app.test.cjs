/* Execute the production app and real handlers in a small DOM test double.
   This does not replace the pending browser/WebView acceptance checks. */
const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const flows = require("../../src/seekr/web_assets/flows.js");
const assets = path.resolve(__dirname, "../../src/seekr/web_assets");

class Element {
  constructor(tag, doc) {
    this.tagName = tag.toUpperCase(); this.doc = doc; this.attrs = {};
    this.children = []; this.listeners = {}; this.hidden = false;
    this.value = ""; this.checked = false; this.disabled = false; this._text = "";
    this.classList = {
      contains: name => (this.attrs.class || "").split(/\s+/).includes(name),
      add: name => { if (!this.classList.contains(name)) this.attrs.class = ((this.attrs.class || "") + " " + name).trim(); },
      remove: name => { this.attrs.class = (this.attrs.class || "").split(/\s+/).filter(x => x !== name).join(" "); },
      toggle: (name, yes) => { if (yes) this.classList.add(name); else this.classList.remove(name); },
    };
  }
  get id() { return this.attrs.id; }
  set id(value) { this.setAttribute("id", value); }
  set className(value) { this.attrs.class = value; }
  get className() { return this.attrs.class || ""; }
  set textContent(value) { this._text = String(value ?? ""); this.children = []; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(""); }
  get firstChild() { return this.children[0] || null; }
  setAttribute(name, value) {
    this.attrs[name] = String(value);
    if (name === "id") this.doc.ids[value] = this;
    if (name === "value") this.value = String(value);
  }
  getAttribute(name) { return this.attrs[name] ?? null; }
  removeAttribute(name) { delete this.attrs[name]; }
  appendChild(child) { child.parentElement = this; this.children.push(child); return child; }
  insertBefore(child, before) {
    child.parentElement = this;
    const index = before ? this.children.indexOf(before) : this.children.length;
    this.children.splice(index < 0 ? this.children.length : index, 0, child);
  }
  removeChild(child) { this.children.splice(this.children.indexOf(child), 1); }
  addEventListener(name, callback) { (this.listeners[name] ||= []).push(callback); }
  async fire(name, extra = {}) {
    const event = {target: this, preventDefault() { this.prevented = true; }, stopPropagation() {}, ...extra};
    for (const callback of this.listeners[name] || []) await callback(event);
    return event;
  }
  focus() { this.doc.activeElement = this; }
  blur() { this.doc.activeElement = null; }
  select() { this.selected = true; }
  scrollIntoView() {}
  querySelectorAll(selector) {
    const match = node => {
      if (selector.startsWith('input[name="mode"]')) {
        return node.tagName === "INPUT" && node.attrs.name === "mode" &&
          (!selector.endsWith(":checked") || node.checked);
      }
      if (selector.startsWith(".")) {
        const name = /^\.([\w-]+)/.exec(selector)[1];
        const attr = /\[([^=]+)="([^"]+)"\]/.exec(selector);
        return node.classList.contains(name) && (!attr || node.attrs[attr[1]] === attr[2]);
      }
      return selector.split(",").some(tag => tag.trim().toUpperCase() === node.tagName);
    };
    const all = [];
    const walk = parent => parent.children.forEach(child => { if (match(child)) all.push(child); walk(child); });
    walk(this);
    return all;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  closest(selector) {
    for (let element = this; element; element = element.parentElement) {
      if (selector.split(",").some(tag => tag.trim().toUpperCase() === element.tagName)) return element;
    }
    return null;
  }
}

function document() {
  const doc = {ids: {}, readyState: "complete", visibilityState: "visible", activeElement: null};
  const root = new Element("document", doc);
  for (const method of ["addEventListener", "fire", "querySelector", "querySelectorAll"]) doc[method] = root[method].bind(root);
  doc.createElement = tag => new Element(tag, doc);
  doc.createTextNode = text => { const node = new Element("#text", doc); node.textContent = text; return node; };
  doc.getElementById = id => doc.ids[id] || null;
  const stack = [root];
  const html = fs.readFileSync(path.join(assets, "index.html"), "utf8");
  for (const token of html.matchAll(/<\/?([a-z][a-z0-9-]*)\b([^>]*)>/gi)) {
    const tag = token[1].toLowerCase();
    if (token[0].startsWith("</")) {
      while (stack.length > 1 && stack.pop().tagName !== tag.toUpperCase()) {}
      continue;
    }
    const node = doc.createElement(tag);
    for (const attr of token[2].matchAll(/([\w-]+)(?:="([^"]*)")?/g)) {
      node.setAttribute(attr[1], attr[2] ?? "");
      if (["hidden", "checked", "disabled"].includes(attr[1])) node[attr[1]] = true;
    }
    stack.at(-1).appendChild(node);
    if (tag === "body") doc.body = node;
    if (!["meta", "link", "input", "img", "br", "hr"].includes(tag)) stack.push(node);
  }
  return doc;
}

async function boot({roots = {roots:["/synthetic"]}, pins = [], quick = false, native = false, rejectSettings = false, search = null, narrow = false, openFails = false, topics = []} = {}) {
  const doc = document(), calls = [], invokes = [], timers = new Map(), listeners = {};
  let nextTimer = 0;
  const status = {
    index: {state:"ready", documents:3, chunks:6, size_bytes:1000, last_error_count:0},
    model: {state:"ready", model:"test", dim:8}, daemon:{present:false},
    config:{state:"ok", roots:1, path:"/synthetic/config.toml"},
    activity:{lane:"idle", job_id:null, watch_paused:false},
    service:{running:true, pid:123, version:"0.3.1"},
  };
  const settings = {revision:"r", week_pattern:"week(\\d+)", poll_interval_seconds:15, course_structure:true};
  const hit = {chunk_id:7, path:"/synthetic/notes.md", kind:"markdown", locator:"L1",
    snippet:"alpha notes", module:"logic", week:1, score:1, highlights:[[0,5]]};
  const win = {
    location:{pathname:quick ? "/quick" : "/", search:"", hash:""},
    SeekrFlows:flows, requestAnimationFrame: callback => callback(),
    setTimeout: callback => { timers.set(++nextTimer, callback); return nextTimer; },
    clearTimeout: id => timers.delete(id),
    addEventListener: (name, callback) => (listeners[name] ||= []).push(callback),
    confirm: () => true,
    matchMedia: query => ({matches: narrow && /max-width/.test(query)}),
  };
  win.historyCalls = [];
  win.history = {replaceState: (_state, _title, url) => {
    win.historyCalls.push(url);
    const hash = String(url).indexOf("#");
    win.location.hash = hash < 0 ? "" : String(url).slice(hash);
  }};
  if (native) win.__TAURI__ = {core:{invoke: async (name, args) => {
    invokes.push({name, args});
    if (name === "get_service_session") return {token:"synthetic-session-token"};
    if (name === "get_desktop_settings") return {settings:{
      update_check:false, update_prompted:false, shortcut:"Ctrl+Shift+Space",
      start_at_login:false, last_update_check:null,
    }};
    return null;
  }}};
  const fetch = async (url, init) => {
    calls.push({url, init});
    let data, code = 200;
    if (url === "/api/session") data = {token:"synthetic-session-token", limits:{}};
    else if (url === "/api/status") data = status;
    else if (url === "/api/roots") data = {...roots, config_path:"/synthetic/config.toml", revision:"r"};
    else if (url === "/api/pins") {
      if (init.method === "GET") data = {pins};
      else if (init.method === "POST") {
        const pin = {query:JSON.parse(init.body).query, created_at:"now", spread:[{module:"math", week:2}]};
        pins.push(pin);
        data = {pin, created:true}; code = 201;
      } else {
        pins = pins.filter(pin => pin.query !== JSON.parse(init.body).query);
        data = {removed:true};
      }
    }
    else if (url === "/api/course") data = {modules:[{name:"logic", display:"logic", weeks:[1], files:3}]};
    else if (url === "/api/topics" || url.startsWith("/api/topics?")) data = {topics};
    else if (url === "/api/search") data = search ? await search(JSON.parse(init.body)) : {hits:[hit], took_ms:2, spread:[]};
    else if (url.startsWith("/api/preview?")) data = {chunk:7, ...hit, text:"alpha full passage", page_image:false};
    else if (url === "/api/config") {
      if (init.method === "POST" && rejectSettings) {
        code = 409; data = {error:{code:"stale_config", message:"config changed"}};
      } else data = settings;
    } else if (url === "/api/open") {
      if (openFails) throw new TypeError("Failed to fetch");
      data = {opened:true};
    }
    else throw Error("Unexpected request " + url);
    return {ok:code >= 200 && code < 300, status:code, headers:{get:() => "application/json"},
      text:async () => JSON.stringify(data), json:async () => data};
  };
  vm.runInNewContext(fs.readFileSync(path.join(assets, "app.js"), "utf8"), {
    window:win, document:doc, fetch, navigator:{clipboard:{writeText:async text => {win.clipboard = text;}}},
    URL, AbortController, setTimeout, clearTimeout, console,
  });
  const settle = async () => { for (let i = 0; i < 20; i++) await new Promise(resolve => setImmediate(resolve)); };
  await settle();
  return {doc, win, calls, invokes, timers, settle, listeners, hit};
}

test("quick search debounces, renders highlighted results and routes Enter through native IPC", async () => {
  const app = await boot({quick:true, native:true});
  const query = app.doc.getElementById("query");
  query.value = "alpha";
  await query.fire("input");
  query.value = "alpha notes";
  await query.fire("input");
  assert.equal(app.timers.size, 1);
  for (const callback of [...app.timers.values()]) callback();
  await app.settle();
  const search = app.calls.filter(call => call.url === "/api/search");
  assert.equal(search.length, 1);
  assert.equal(JSON.parse(search[0].init.body).k, 8);
  assert.equal(app.doc.getElementById("hit-list").hidden, false);
  assert.ok(app.doc.getElementById("hit-list").querySelectorAll("mark")
    .some(node => node.textContent === "alpha"));
  await app.doc.fire("keydown", {target:query, key:"Enter"});
  assert.ok(app.invokes.some(call => call.name === "show_in_main" && call.args.chunkId === 7));
  await app.doc.fire("keydown", {target:query, key:"Enter", ctrlKey:true});
  await app.settle();
  assert.ok(app.calls.some(call => call.url === "/api/open"));
  await app.doc.fire("keydown", {target:query, key:"Escape"});
  assert.ok(app.invokes.some(call => call.name === "hide_quick"));
  assert.ok(!app.calls.some(call => call.url === "/api/session"), "native bootstrap must use scoped IPC");
  const selections = app.invokes.filter(call => call.name === "show_in_main").length;
  query.value = "";
  await query.fire("input");
  await app.doc.fire("keydown", {target:query, key:"Enter"});
  assert.equal(app.invokes.filter(call => call.name === "show_in_main").length, selections,
    "editing the query must immediately invalidate old keyboard selections");
  for (const callback of [...app.timers.values()]) callback();
  await app.settle();
  assert.equal(app.doc.getElementById("hit-list").hidden, true);
});

test("browser settings show stale-config error without losing edits; diagnostics omit the session", async () => {
  const app = await boot({rejectSettings:true});
  await app.doc.getElementById("tab-settings").fire("click");
  await app.settle();
  assert.equal(app.doc.getElementById("view-settings").hidden, false);
  const pattern = app.doc.getElementById("settings-week-pattern");
  pattern.value = "edited(\\d+)";
  await app.doc.getElementById("settings-form").fire("submit");
  await app.settle();
  assert.equal(pattern.value, "edited(\\d+)");
  assert.match(app.doc.getElementById("settings-error").textContent, /Reload settings/);
  await app.doc.getElementById("copy-diagnostics").fire("click");
  assert.ok(!app.win.clipboard.includes("synthetic-session-token"));
  assert.equal(app.doc.getElementById("desktop-settings-form").hidden, true);
});

test("a main-window hash opens a server-indexed preview without a search", async () => {
  const app = await boot();
  app.win.location.hash = "#preview=7";
  for (const callback of app.listeners.hashchange) await callback();
  await app.settle();
  assert.equal(app.doc.getElementById("preview-panel").hidden, false);
  assert.equal(app.doc.getElementById("preview-text").textContent, "alpha full passage");
  assert.ok(!app.calls.some(call => call.url === "/api/search"));
  assert.equal(app.win.historyCalls.at(-1), "/");
});

function searchBodies(app) {
  return app.calls.filter(call => call.url === "/api/search").map(call => JSON.parse(call.init.body));
}

function buttonsIn(node) {
  return node.querySelectorAll("button");
}

async function searchFor(app, text) {
  app.doc.getElementById("query").value = text;
  await app.doc.getElementById("search-form").fire("submit");
  await app.settle();
}

test("changing the match mode or clearing filters reruns the shown search", async () => {
  const app = await boot();
  await searchFor(app, "alpha");
  assert.equal(searchBodies(app).length, 1);
  const keyword = app.doc.querySelectorAll('input[name="mode"]').find(radio => radio.value === "keyword");
  app.doc.querySelectorAll('input[name="mode"]').forEach(radio => { radio.checked = radio === keyword; });
  await keyword.fire("change");
  await app.settle();
  assert.equal(searchBodies(app).length, 2);
  assert.equal(searchBodies(app).at(-1).mode, "keyword");
  await app.doc.getElementById("filters-clear").fire("click");
  await app.settle();
  assert.equal(searchBodies(app).length, 3);
});

test("the Filters badge counts only controls inside the disclosure", async () => {
  const app = await boot();
  const count = app.doc.getElementById("filters-count");
  app.doc.getElementById("module-filter").value = "logic";
  await app.doc.getElementById("module-filter").fire("change");
  assert.equal(count.textContent, "");
  app.doc.getElementById("filter-kind").value = "pdf";
  await app.doc.getElementById("filter-kind").fire("change");
  assert.equal(count.textContent, "(1 active)");
});

test("the main page focuses the query on load and offers module shortcuts", async () => {
  const app = await boot();
  const query = app.doc.getElementById("query");
  assert.ok(app.doc.activeElement === query, "unexpected focus target");
  const pill = buttonsIn(app.doc.getElementById("results-state")).find(node => node.textContent === "logic");
  assert.ok(pill, "ready state should list course modules");
  await pill.fire("click");
  assert.equal(app.doc.getElementById("module-filter").value, "logic");
  assert.ok(app.doc.activeElement === query, "unexpected focus target");
});

test("the masthead badge summarises the index and toggles the status popover", async () => {
  const app = await boot();
  const badge = app.doc.getElementById("status-badge");
  const panel = app.doc.getElementById("status-panel");
  assert.equal(badge.textContent, "Ready · 3 docs");
  assert.equal(panel.hidden, true);
  await badge.fire("click");
  assert.equal(panel.hidden, false);
  assert.equal(badge.getAttribute("aria-expanded"), "true");
  await app.doc.fire("keydown", {target:panel, key:"Escape"});
  assert.equal(panel.hidden, true);
  assert.equal(badge.getAttribute("aria-expanded"), "false");
  assert.ok(app.doc.activeElement === badge, "unexpected focus target");
});

test("result cards stack metadata pills, a file name and a root-relative path", async () => {
  const app = await boot();
  await searchFor(app, "alpha");
  const card = app.doc.getElementById("hit-list").querySelector(".hit");
  const pills = card.querySelectorAll(".hit-pill").map(node => node.textContent);
  assert.deepEqual(pills, ["logic", "Week 1", "Markdown", "line 1"]);
  assert.equal(card.querySelector(".hit-name").textContent, "notes.md");
  const where = card.querySelector(".hit-path");
  assert.equal(where.textContent, "notes.md");
  assert.equal(where.getAttribute("title"), "/synthetic/notes.md");
  assert.ok(card.querySelector(".hit-open"), "each card has a direct Open action");
  await card.querySelector(".hit-open").fire("click");
  await app.settle();
  const open = app.calls.find(call => call.url === "/api/open");
  assert.equal(JSON.parse(open.init.body).chunk, 7);
});

test("opening a preview focuses its title and closing returns focus to the hit", async () => {
  const app = await boot();
  await searchFor(app, "alpha");
  const card = app.doc.getElementById("hit-list").querySelector(".hit");
  await card.querySelector(".hit-preview").fire("click");
  await app.settle();
  assert.equal(app.doc.getElementById("preview-panel").hidden, false);
  assert.equal(app.doc.getElementById("preview-backdrop").hidden, false);
  assert.ok(app.doc.activeElement === app.doc.getElementById("preview-title"), "unexpected focus target");
  await app.doc.getElementById("preview-backdrop").fire("click");
  assert.equal(app.doc.getElementById("preview-panel").hidden, true);
  assert.equal(app.doc.getElementById("preview-backdrop").hidden, true);
  assert.ok(app.doc.activeElement === card, "unexpected focus target");
});

test("hybrid results without any highlighted word offer an exact-words retry", async () => {
  const app = await boot({search: body => ({took_ms:1, spread:[], hits:[{
    chunk_id:9, path:"/synthetic/other.md", kind:"markdown", locator:"L4", snippet:"closest meaning",
    module:"logic", week:1, score:0.4, highlights:[], mode:body.mode,
  }]})});
  await searchFor(app, "zebra");
  const state = app.doc.getElementById("results-state");
  assert.match(state.textContent, /No exact word matches — showing closest semantic passages/);
  const retry = buttonsIn(state).find(node => node.textContent === "Try Exact words");
  await retry.fire("click");
  await app.settle();
  assert.equal(searchBodies(app).at(-1).mode, "keyword");
  assert.doesNotMatch(state.textContent, /No exact word matches/);
});

test("spread chips are labelled and an empty chip runs a scoped search", async () => {
  const app = await boot({search: body => ({took_ms:1, hits:[app.hit],
    spread:body.module ? [] : [{module:"logic", week:2, first:true, chunk_ids:[41, 42]}]})});
  await searchFor(app, "alpha");
  const chip = app.doc.getElementById("spread-strip").querySelector(".spread-chip");
  assert.equal(chip.getAttribute("aria-label"), "logic, Week 2, first appearance, 2 passages");
  await chip.fire("click");
  await app.settle();
  const scoped = searchBodies(app).at(-1);
  assert.equal(scoped.module, "logic");
  assert.equal(scoped.week, "2");
});

test("quick search keeps old rows dimmed while typing and drives a combobox", async () => {
  const two = [
    {chunk_id:7, path:"/synthetic/notes.md", kind:"markdown", locator:"L1", snippet:"alpha notes",
      module:"logic", week:1, score:1, highlights:[[0, 5]]},
    {chunk_id:8, path:"/synthetic/more.md", kind:"markdown", locator:"L2", snippet:"alpha more",
      module:"logic", week:1, score:0.9, highlights:[[0, 5]]},
  ];
  const app = await boot({quick:true, search: () => ({hits:two, took_ms:1})});
  const query = app.doc.getElementById("query");
  const list = app.doc.getElementById("hit-list");
  assert.equal(query.getAttribute("role"), "combobox");
  assert.equal(list.getAttribute("role"), "listbox");
  query.value = "alpha";
  await query.fire("input");
  for (const callback of [...app.timers.values()]) callback();
  await app.settle();
  const rows = list.querySelectorAll(".hit");
  assert.equal(rows.length, 2);
  assert.equal(rows[0].getAttribute("role"), "option");
  assert.equal(list.querySelectorAll(".hit-preview").length, 0, "quick rows omit the Preview button");
  assert.equal(query.getAttribute("aria-activedescendant"), rows[0].id);
  assert.equal(rows[0].getAttribute("aria-selected"), "true");
  await app.doc.fire("keydown", {target:query, key:"ArrowDown"});
  assert.equal(query.getAttribute("aria-activedescendant"), rows[1].id);
  assert.ok(app.doc.activeElement === query, "focus stays in the query while moving");
  query.value = "alpha m";
  await query.fire("input");
  assert.equal(list.hidden, false, "previous rows stay visible during the debounce");
  assert.equal(app.doc.getElementById("results").getAttribute("aria-busy"), "true");
  assert.equal(query.getAttribute("aria-activedescendant"), null);
  for (const callback of [...app.timers.values()]) callback();
  await app.settle();
  assert.equal(app.doc.getElementById("results").getAttribute("aria-busy"), "false");
  await app.doc.fire("keydown", {target:query, key:"Enter"});
  assert.equal(app.win.location.href, "/#q=alpha%20m&preview=7");
});

test("a main-window hash with a query restores the search beside the preview", async () => {
  const app = await boot();
  app.win.location.hash = "#q=alpha%20notes&preview=7";
  for (const callback of app.listeners.hashchange) await callback();
  await app.settle();
  assert.equal(app.doc.getElementById("query").value, "alpha notes");
  assert.equal(searchBodies(app).at(-1).query, "alpha notes");
  assert.equal(app.doc.getElementById("hit-list").hidden, false);
  assert.equal(app.doc.getElementById("preview-panel").hidden, false);
  assert.equal(app.doc.getElementById("preview-text").textContent, "alpha full passage");
});

function deferred() {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return {promise, resolve};
}

function hitNamed(name, extra = {}) {
  return {chunk_id:extra.chunk_id || 11, path:"/synthetic/" + name, kind:"markdown", locator:"L1",
    snippet:"alpha passage", module:"logic", week:1, score:1, highlights:[[0, 5]], ...extra};
}

function shownNames(app) {
  return app.doc.getElementById("hit-list").querySelectorAll(".hit-name").map(node => node.textContent);
}

test("changing the match mode supersedes a search that is still pending", async () => {
  const replies = [];
  const app = await boot({search: body => { const d = deferred(); replies.push({body, d}); return d.promise; }});
  app.doc.getElementById("query").value = "alpha";
  app.doc.getElementById("search-form").fire("submit");
  await app.settle();
  assert.equal(replies.length, 1);
  const keyword = app.doc.querySelectorAll('input[name="mode"]').find(radio => radio.value === "keyword");
  app.doc.querySelectorAll('input[name="mode"]').forEach(radio => { radio.checked = radio === keyword; });
  keyword.fire("change");
  await app.settle();
  assert.equal(replies.length, 2, "the mode change must start a new search at once");
  assert.equal(replies[1].body.mode, "keyword");
  const first = app.calls.filter(call => call.url === "/api/search")[0];
  assert.equal(first.init.signal.aborted, true, "the superseded request is aborted");
  replies[1].d.resolve({hits:[hitNamed("keyword.md")], took_ms:1, spread:[]});
  await app.settle();
  replies[0].d.resolve({hits:[hitNamed("hybrid.md")], took_ms:1, spread:[]});
  await app.settle();
  assert.deepEqual(shownNames(app), ["keyword.md"]);
  assert.equal(app.doc.getElementById("results").getAttribute("aria-busy"), "false");
  assert.equal(app.doc.getElementById("search-submit").textContent, "Search");
});

test("arrow keys inside an open preview never move focus behind it", async () => {
  const two = [hitNamed("one.md", {chunk_id:7}), hitNamed("two.md", {chunk_id:8})];
  const app = await boot({search: () => ({hits:two, took_ms:1, spread:[]})});
  await searchFor(app, "alpha");
  const cards = app.doc.getElementById("hit-list").querySelectorAll(".hit");
  await cards[0].querySelector(".hit-preview").fire("click");
  await app.settle();
  const title = app.doc.getElementById("preview-title");
  assert.ok(app.doc.activeElement === title, "preview took focus");
  const event = await app.doc.fire("keydown", {target:title, key:"ArrowDown"});
  assert.ok(app.doc.activeElement === title, "focus stays in the preview");
  assert.ok(!event.prevented, "the preview body may scroll natively");
  await app.doc.fire("keydown", {target:title, key:"Escape"});
  assert.ok(app.doc.activeElement === cards[0], "focus returns to the hit that opened the preview");
});

test("arrow keys are ignored behind the narrow-screen preview drawer", async () => {
  const two = [hitNamed("one.md", {chunk_id:7}), hitNamed("two.md", {chunk_id:8})];
  const app = await boot({narrow:true, search: () => ({hits:two, took_ms:1, spread:[]})});
  await searchFor(app, "alpha");
  const cards = app.doc.getElementById("hit-list").querySelectorAll(".hit");
  await cards[0].querySelector(".hit-preview").fire("click");
  await app.settle();
  await app.doc.fire("keydown", {target:app.doc.body, key:"ArrowDown"});
  assert.ok(app.doc.activeElement === app.doc.getElementById("preview-title"));
  assert.ok(!cards[1].classList.contains("is-active"));
  await app.doc.getElementById("preview-close").fire("click");
  assert.ok(app.doc.activeElement === cards[0]);
});

test("an empty quick reply collapses the combobox", async () => {
  let hits = [hitNamed("one.md", {chunk_id:7})];
  const app = await boot({quick:true, search: () => ({hits, took_ms:1})});
  const query = app.doc.getElementById("query");
  query.value = "alpha";
  await query.fire("input");
  for (const callback of [...app.timers.values()]) callback();
  await app.settle();
  assert.equal(query.getAttribute("aria-expanded"), "true");
  hits = [];
  query.value = "alphaz";
  await query.fire("input");
  for (const callback of [...app.timers.values()]) callback();
  await app.settle();
  assert.equal(app.doc.getElementById("hit-list").hidden, true);
  assert.equal(query.getAttribute("aria-expanded"), "false");
  assert.equal(query.getAttribute("aria-activedescendant"), null);
});

test("the exact-words cue reflects the whole reply, not a spread slice, and shows in quick search", async () => {
  const marked = hitNamed("marked.md", {chunk_id:7, week:1});
  const plain = hitNamed("plain.md", {chunk_id:8, week:2, highlights:[]});
  const app = await boot({search: () => ({hits:[marked, plain], took_ms:1, spread:[
    {module:"logic", week:1, first:true, chunk_ids:[7]},
    {module:"logic", week:2, first:false, chunk_ids:[8]},
  ]})});
  await searchFor(app, "alpha");
  const state = app.doc.getElementById("results-state");
  assert.doesNotMatch(state.textContent, /No exact word matches/);
  const weekTwo = app.doc.getElementById("spread-strip").querySelectorAll(".spread-chip")[1];
  await weekTwo.fire("click");
  await app.settle();
  assert.deepEqual(shownNames(app), ["plain.md"]);
  assert.doesNotMatch(state.textContent, /No exact word matches/, "a slice must not fabricate the cue");

  const quick = await boot({quick:true, search: () => ({hits:[plain], took_ms:1})});
  const query = quick.doc.getElementById("query");
  query.value = "zebra";
  await query.fire("input");
  for (const callback of [...quick.timers.values()]) callback();
  await quick.settle();
  assert.match(quick.doc.getElementById("results-state").textContent, /No exact word matches/);
});

test("an unlabelled spread group runs a wider bounded search instead of a dead end", async () => {
  const orphan = hitNamed("orphan.md", {chunk_id:50, module:null, week:null});
  const app = await boot({search: body => ({took_ms:1,
    hits: body.k > 10 ? [app.hit, orphan] : [app.hit],
    spread: [{module:"logic", week:1, first:true, chunk_ids:[7]}, {module:null, week:null, first:false, chunk_ids:[50]}]})});
  await searchFor(app, "alpha");
  const chips = app.doc.getElementById("spread-strip").querySelectorAll(".spread-chip");
  assert.equal(chips[1].getAttribute("aria-label"), "other, no week label, 1 passage");
  await chips[1].fire("click");
  await app.settle();
  const wider = searchBodies(app).at(-1);
  assert.equal(wider.k, 50);
  assert.equal(wider.module, undefined);
  assert.equal(wider.week, undefined);
  assert.deepEqual(shownNames(app), ["orphan.md"]);
  assert.equal(app.doc.getElementById("filter-k").value, "10", "the visible filter is untouched");
});

test("a failed direct Open restores the card and explains the failure", async () => {
  const app = await boot({openFails:true});
  await searchFor(app, "alpha");
  const card = app.doc.getElementById("hit-list").querySelector(".hit");
  const openBtn = card.querySelector(".hit-open");
  await openBtn.fire("click");
  await app.settle();
  const status = card.querySelector(".copy-status");
  assert.notEqual(status.textContent, "Opening…");
  assert.match(status.textContent, /responding/);
  assert.equal(openBtn.disabled, false);
  assert.equal(openBtn.textContent, "Open");
});

function pickMode(app, value) {
  const radios = app.doc.querySelectorAll('input[name="mode"]');
  radios.forEach(radio => { radio.checked = radio.value === value; });
  return radios.find(radio => radio.value === value);
}

async function quickType(app, text) {
  const query = app.doc.getElementById("query");
  query.value = text;
  await query.fire("input");
  for (const callback of [...app.timers.values()]) callback();
  await app.settle();
  return query;
}

test("quick Enter on a button activates the button, not the selected result", async () => {
  const plain = hitNamed("plain.md", {chunk_id:8, highlights:[]});
  const app = await boot({quick:true, native:true, search: () => ({hits:[plain], took_ms:1})});
  await quickType(app, "zebra");
  const retry = buttonsIn(app.doc.getElementById("results-state")).find(node => node.textContent === "Try Exact words");
  assert.ok(retry, "the quick reply shows the exact-words cue");
  const event = await app.doc.fire("keydown", {target:retry, key:"Enter"});
  assert.ok(!event.prevented, "the browser must activate the focused button");
  assert.ok(!app.invokes.some(call => call.name === "show_in_main"));
  const arrow = await app.doc.fire("keydown", {target:retry, key:"ArrowDown"});
  assert.ok(!arrow.prevented);
});

test("a superseded widened search never pins its spread group on a newer reply", async () => {
  const orphan = hitNamed("orphan.md", {chunk_id:50, module:null, week:null});
  const replies = [];
  const spread = [{module:"logic", week:1, first:true, chunk_ids:[7]}, {module:null, week:null, first:false, chunk_ids:[50]}];
  const app = await boot({search: body => {
    if (!replies.length) { replies.push(null); return {hits:[app.hit], took_ms:1, spread}; }
    const d = deferred(); replies.push({body, d}); return d.promise;
  }});
  await searchFor(app, "alpha");
  await app.doc.getElementById("spread-strip").querySelectorAll(".spread-chip")[1].fire("click");
  await app.settle();
  assert.equal(replies[1].body.k, 50, "the widened search is pending");
  pickMode(app, "keyword").fire("change");
  await app.settle();
  replies[2].d.resolve({hits:[app.hit, orphan], took_ms:1, spread});
  await app.settle();
  replies[1].d.resolve({hits:[app.hit, orphan], took_ms:1, spread});
  await app.settle();
  assert.deepEqual(shownNames(app), ["notes.md", "orphan.md"], "the newer reply shows every hit");
});

test("the widened spread lookup uses the server's spread candidate cap per file", async () => {
  const app = await boot({search: () => ({hits:[app.hit], took_ms:1,
    spread:[{module:null, week:null, first:false, chunk_ids:[50]}]})});
  app.doc.getElementById("filter-per-file").value = "1";
  await searchFor(app, "alpha");
  await app.doc.getElementById("spread-strip").querySelector(".spread-chip").fire("click");
  await app.settle();
  const wider = searchBodies(app).at(-1);
  assert.equal(wider.k, 50);
  assert.equal(wider.per_file, 2);
  assert.equal(app.doc.getElementById("filter-per-file").value, "1");
});

test("slash does not focus the query behind the narrow-screen preview drawer", async () => {
  const app = await boot({narrow:true});
  await searchFor(app, "alpha");
  await app.doc.getElementById("hit-list").querySelector(".hit-preview").fire("click");
  await app.settle();
  const event = await app.doc.fire("keydown", {target:app.doc.body, key:"/"});
  assert.ok(app.doc.activeElement === app.doc.getElementById("preview-title"));
  assert.ok(!event.prevented);
});

test("closing a preview after filtering returns focus to the same passage, or the query", async () => {
  const hits = [hitNamed("a.md", {chunk_id:7}), hitNamed("b.md", {chunk_id:8, week:2}), hitNamed("c.md", {chunk_id:9, week:3})];
  const app = await boot({search: () => ({hits, took_ms:1, spread:[
    {module:"logic", week:2, first:false, chunk_ids:[8, 9]},
    {module:"logic", week:3, first:false, chunk_ids:[9]},
  ]})});
  await searchFor(app, "alpha");
  let cards = app.doc.getElementById("hit-list").querySelectorAll(".hit");
  await cards[1].querySelector(".hit-preview").fire("click");
  await app.settle();
  const chips = () => app.doc.getElementById("spread-strip").querySelectorAll(".spread-chip");
  await chips()[0].fire("click");
  cards = app.doc.getElementById("hit-list").querySelectorAll(".hit");
  assert.deepEqual(shownNames(app), ["b.md", "c.md"]);
  await app.doc.getElementById("preview-close").fire("click");
  assert.ok(app.doc.activeElement === cards[0], "focus returns to b.md, now first in the list");

  await cards[0].querySelector(".hit-preview").fire("click");
  await app.settle();
  await chips()[1].fire("click");
  assert.deepEqual(shownNames(app), ["c.md"]);
  await app.doc.getElementById("preview-close").fire("click");
  assert.ok(app.doc.activeElement === app.doc.getElementById("query"), "a filtered-out passage falls back to the query");
});

test("changing a control after clearing the query drops the obsolete pending search", async () => {
  const replies = [];
  const app = await boot({search: () => { const d = deferred(); replies.push(d); return d.promise; }});
  app.doc.getElementById("query").value = "alpha";
  app.doc.getElementById("search-form").fire("submit");
  await app.settle();
  app.doc.getElementById("query").value = "";
  pickMode(app, "keyword").fire("change");
  await app.settle();
  assert.equal(app.calls.filter(call => call.url === "/api/search")[0].init.signal.aborted, true);
  replies[0].resolve({hits:[app.hit], took_ms:1, spread:[]});
  await app.settle();
  assert.equal(app.doc.getElementById("hit-list").hidden, true, "the obsolete reply must not render");
  assert.equal(app.doc.getElementById("results").getAttribute("aria-busy"), "false");
  assert.equal(app.doc.getElementById("search-submit").textContent, "Search");
});

test("pin topic, search it and remove it", async () => {
  const app = await boot(), query = app.doc.getElementById("query");
  query.value = "<b>entropy</b>";
  await app.doc.getElementById("pin-topic").fire("click");
  await app.settle();
  const list = app.doc.getElementById("pin-list");
  assert.match(list.textContent, /Appears in/i);
  assert.match(list.textContent, /math.*Week 2/);
  const topic = buttonsIn(list).find(node => node.textContent === query.value);
  query.value = "";
  await topic.fire("click");
  await app.settle();
  assert.equal(searchBodies(app).at(-1).query, "<b>entropy</b>");
  await buttonsIn(list).find(node => /remove.*entropy/i.test(node.getAttribute("aria-label"))).fire("click");
  await app.settle();
  assert.doesNotMatch(list.textContent, /entropy/);
  assert.ok(app.calls.some(call => call.url === "/api/pins" && call.init.method === "DELETE"));
  const quick = await boot({quick:true});
  assert.ok(!quick.calls.some(call => call.url === "/api/pins"));
});

test("canonical roots shorten symlink and home paths", async () => {
  for (const [root, actual] of [["/tmp/notes","/private/tmp/notes"], ["~/notes","/Users/test/notes"]]) {
    const app = await boot({roots:{roots:[root], resolved_roots:[actual]},
      search:() => ({hits:[{...app.hit, path:actual + "/week1/a.md"}]})});
    await searchFor(app, "alpha");
    assert.equal(app.doc.querySelector(".hit-path").textContent, "week1/a.md");
  }
});

test("quick exact retry recovers on zero hits and on editing", async () => {
  const app = await boot({quick:true, search:body => ({hits:body.mode === "keyword" ? [] :
    [hitNamed("plain.md", {highlights:[]})]})});
  const holder = app.doc.getElementById("results-state");
  await quickType(app, "zebra");
  for (const recovery of ["button","input"]) {
    await holder.querySelector(".low-confidence-retry").fire("click");
    await app.settle();
    assert.doesNotMatch(holder.textContent, /Clear filters/);
    if (recovery === "button") await buttonsIn(holder).find(b => b.textContent === "Back to smart search").fire("click");
    else await quickType(app, "tiger");
    await app.settle();
    const body = searchBodies(app).at(-1);
    assert.deepEqual([body.mode, body.k, body.per_file], ["hybrid",8,1]);
  }
});

test("spread chip announces the matching displayed slice", async () => {
  const app = await boot({search:() => ({hits:[app.hit],
    spread:[{module:"logic", week:1, chunk_ids:[7,42,43]}]})});
  await searchFor(app, "alpha");
  assert.match(app.doc.querySelector(".spread-chip").getAttribute("aria-label"), /1 passage$/);
});

test("expanded pinned topics refresh as indexed weeks change and stop after the last removal", async () => {
  const pins = [];
  const app = await boot({pins});
  app.doc.getElementById("query").value = "entropy";
  await app.doc.getElementById("pin-topic").fire("click");
  pins[0].spread.push({module:"math",week:3});
  for (const callback of [...app.timers.values()]) await callback();
  const list = app.doc.getElementById("pin-list");
  assert.match(list.textContent, /Week 3/);
  await buttonsIn(list).find(node => node.textContent === "Remove").fire("click");
  assert.equal(app.timers.size, 0);
});

test("removing a focused pin moves focus to the next topic or the pin control", async () => {
  const pins = ["alpha", "beta", "gamma"].map(query => ({query, spread:[]}));
  const app = await boot({pins});
  const list = app.doc.getElementById("pin-list");
  app.doc.getElementById("pinned-topics").open = true;
  for (const [query, next] of [["beta", "gamma"], ["gamma", "alpha"], ["alpha", null]]) {
    const remove = buttonsIn(list).find(b => b.getAttribute("aria-label") === "Remove " + query);
    remove.focus();
    await remove.fire("click");
    const target = next ? buttonsIn(list).find(b => b.textContent === next) : app.doc.getElementById("pin-topic");
    assert.ok(app.doc.activeElement === target, "focus after removing " + query);
  }
});

for (const action of ["editing the query", "submitting a search"]) {
  test(action + " clears an earlier pin error", async () => {
    const app = await boot(), query = app.doc.getElementById("query");
    const feedback = app.doc.getElementById("pin-feedback");
    await app.doc.getElementById("pin-topic").fire("click");
    assert.ok(!feedback.hidden && feedback.textContent);
    query.value = "valid topic";
    if (action === "editing the query") await query.fire("input");
    else await searchFor(app, query.value);
    assert.equal(feedback.textContent, "");
    assert.ok(feedback.hidden);
  });
}

const TOPICS = [
  {module:"logic", week:1, doc_count:2, terms:["entailment", "validity"]},
  {module:"logic", week:null, doc_count:1, terms:["<b>proof</b>"]},
  {module:"math", week:2, doc_count:1, terms:["entropy"]},
];

function topicsCalls(app) {
  return app.calls.filter(call => call.url === "/api/topics" || call.url.startsWith("/api/topics?"));
}

test("topics by week load on first open and group term chips by module and week", async () => {
  const app = await boot({topics:TOPICS});
  const panel = app.doc.getElementById("topics-panel");
  assert.equal(panel.hidden, false);
  assert.equal(topicsCalls(app).length, 0, "topics load lazily");
  panel.open = true;
  await panel.fire("toggle");
  await app.settle();
  assert.equal(topicsCalls(app).length, 1);
  const body = app.doc.getElementById("topics-body");
  const modules = body.querySelectorAll(".topics-module-name").map(node => node.textContent);
  assert.deepEqual(modules, ["logic", "math"]);
  const weeks = body.querySelectorAll(".topics-week-label").map(node => node.textContent);
  assert.deepEqual(weeks, ["Week 1", "No week", "Week 2"]);
  const chips = body.querySelectorAll(".topic-chip").map(node => node.textContent);
  assert.deepEqual(chips, ["entailment", "validity", "<b>proof</b>", "entropy"]);
  assert.equal(body.querySelector(".topic-chip").getAttribute("aria-label"),
    "Search entailment in logic, Week 1");
  panel.open = false;
  await panel.fire("toggle");
  panel.open = true;
  await panel.fire("toggle");
  await app.settle();
  assert.equal(topicsCalls(app).length, 1, "reopening reuses the loaded topics");
});

test("clicking a topic chip searches that term scoped to its module and week", async () => {
  const app = await boot({topics:TOPICS});
  const panel = app.doc.getElementById("topics-panel");
  panel.open = true;
  await panel.fire("toggle");
  await app.settle();
  const chip = text => buttonsIn(app.doc.getElementById("topics-body")).find(node => node.textContent === text);
  chip("validity").focus();
  await chip("validity").fire("click");
  await app.settle();
  assert.equal(panel.open, false, "clicking a topic chip collapses Topics by week");
  assert.equal(app.doc.activeElement, app.doc.getElementById("query"),
    "clicking a topic chip moves focus from the collapsed panel to the search input");
  assert.equal(app.doc.getElementById("query").value, "validity");
  let body = searchBodies(app).at(-1);
  assert.deepEqual([body.query, body.module, body.week], ["validity", "logic", "1"]);
  assert.equal(app.doc.getElementById("module-filter").value, "logic");

  panel.open = true;
  await chip("<b>proof</b>").fire("click");
  await app.settle();
  assert.equal(panel.open, false);
  body = searchBodies(app).at(-1);
  assert.deepEqual([body.query, body.module, body.week], ["<b>proof</b>", "logic", undefined]);
  assert.equal(app.doc.getElementById("week-from").value, "");
  assert.equal(app.doc.getElementById("week-to").value, "");

  await chip("entropy").fire("click");
  await app.settle();
  body = searchBodies(app).at(-1);
  assert.deepEqual([body.query, body.module, body.week], ["entropy", "math", "2"],
    "a module the course filter does not list yet keeps its scope");
  const moduleSelect = app.doc.getElementById("module-filter");
  assert.equal(moduleSelect.value, "math");
  assert.ok(moduleSelect.querySelectorAll("option").some(opt => opt.value === "math"),
    "the topic module is added to the module filter");
});

test("a week 0 topic chip shows week 0 passages instead of clamping to week 1", async () => {
  const app = await boot({
    topics:[{module:"logic", week:0, doc_count:2, terms:["syllabus"]}],
    search:(body) => ({hits:[
      hitNamed("intro.md", {chunk_id:1, week:0, material_type:"notes"}),
      hitNamed("exam0.md", {chunk_id:4, week:0, material_type:"past_paper"}),
      hitNamed("later.md", {chunk_id:2, week:1, material_type:"notes"}),
      hitNamed("other.md", {chunk_id:3, week:0, module:"math", material_type:"notes"}),
    ].filter(hit => !body.material || hit.material_type === body.material), took_ms:1, spread:[]}),
  });
  const panel = app.doc.getElementById("topics-panel");
  panel.open = true;
  await panel.fire("toggle");
  await app.settle();
  const chip = buttonsIn(app.doc.getElementById("topics-body")).find(node => node.textContent === "syllabus");
  assert.equal(chip.getAttribute("aria-label"), "Search syllabus in logic, Week 0");
  await chip.fire("click");
  await app.settle();
  const body = searchBodies(app).at(-1);
  assert.equal(body.query, "syllabus");
  assert.equal(body.module, "logic");
  assert.equal(body.week, undefined, "the server week filter starts at 1, so week 0 is never sent as 1");
  assert.equal(body.k, 50, "week 0 passages are picked from the widest allowed slice");
  assert.equal(app.doc.getElementById("week-from").value, "");
  assert.equal(app.doc.getElementById("week-to").value, "");
  assert.deepEqual(shownNames(app), ["intro.md", "exam0.md"]);
  assert.match(app.doc.getElementById("results-meta").textContent, /in logic · Week 0/);

  const material = app.doc.getElementById("filter-material");
  material.value = "notes";
  await material.fire("change");
  await app.settle();
  const rerun = searchBodies(app).at(-1);
  assert.equal(rerun.material, "notes");
  assert.equal(rerun.module, "logic");
  assert.equal(rerun.week, undefined);
  assert.equal(rerun.k, 50, "material rerun keeps the widest slice for week 0");
  assert.deepEqual(shownNames(app), ["intro.md"], "material rerun preserves Week 0 scope and excludes Week 1");
  assert.match(app.doc.getElementById("results-meta").textContent, /in logic · Week 0/);
});

test("changing material while switching from week 0 to week 1 lets the pending search own scope", async () => {
  let holdNext = false;
  let releasePending = null;
  const app = await boot({
    topics:[
      {module:"logic", week:0, doc_count:1, terms:["syllabus"]},
      {module:"logic", week:1, doc_count:1, terms:["entailment"]},
    ],
    search:(body) => {
      if (holdNext) {
        holdNext = false;
        return new Promise((resolve) => {
          releasePending = () => resolve({
            hits:[hitNamed("week1_notes.md", {chunk_id:10, week:1, material_type:"notes"})],
            took_ms:1,
            spread:[],
          });
        });
      }
      return {
        hits:[
          hitNamed("intro.md", {chunk_id:1, week:0, material_type:"notes"}),
          hitNamed("week1_notes.md", {chunk_id:10, week:1, material_type:"notes"}),
        ].filter(hit => !body.week || String(hit.week) === String(body.week)),
        took_ms:1,
        spread:[],
      };
    },
  });
  const panel = app.doc.getElementById("topics-panel");
  panel.open = true;
  await panel.fire("toggle");
  await app.settle();
  const chip = text => buttonsIn(app.doc.getElementById("topics-body")).find(node => node.textContent === text);
  await chip("syllabus").fire("click");
  await app.settle();
  assert.deepEqual(shownNames(app), ["intro.md"]);

  panel.open = true;
  holdNext = true;
  await chip("entailment").fire("click");
  const material = app.doc.getElementById("filter-material");
  material.value = "notes";
  await material.fire("change");
  if (releasePending) {
    releasePending();
  }
  await app.settle();

  const finalBody = searchBodies(app).at(-1);
  assert.equal(finalBody.query, "entailment");
  assert.equal(finalBody.week, "1");
  assert.equal(finalBody.material, "notes");
  assert.equal(finalBody.k, 10, "pending week 1 search must not inherit stale week 0 widened slice");
  assert.deepEqual(shownNames(app), ["week1_notes.md"], "week 1 passage stays visible instead of being hidden by stale week 0 scope");
});

test("topics by week explains an empty map and never loads in quick search", async () => {
  const app = await boot();
  const panel = app.doc.getElementById("topics-panel");
  panel.open = true;
  await panel.fire("toggle");
  await app.settle();
  assert.match(app.doc.getElementById("topics-body").textContent, /No topics yet/);

  const quick = await boot({quick:true, topics:TOPICS});
  const quickPanel = quick.doc.getElementById("topics-panel");
  assert.equal(quickPanel.hidden, true);
  quickPanel.open = true;
  await quickPanel.fire("toggle");
  await quick.settle();
  assert.equal(topicsCalls(quick).length, 0);
});

test("did-you-mean suggestions rerun the search with the chosen spelling", async () => {
  const app = await boot({search:body => body.query === "backpropogation"
    ? {hits:[], took_ms:1, did_you_mean:["backpropagation", "<i>backprop</i>"]}
    : {hits:[app.hit], took_ms:1, did_you_mean:[]}});
  const bar = app.doc.getElementById("did-you-mean");
  assert.equal(bar.hidden, true);
  await searchFor(app, "backpropogation");
  assert.equal(bar.hidden, false);
  assert.match(bar.textContent, /^Did you mean/);
  const options = buttonsIn(bar);
  assert.deepEqual(options.map(node => node.textContent), ["backpropagation", "<i>backprop</i>"]);
  await options[0].fire("click");
  await app.settle();
  assert.equal(app.doc.getElementById("query").value, "backpropagation");
  assert.equal(searchBodies(app).at(-1).query, "backpropagation");
  assert.equal(bar.hidden, true);
  assert.equal(buttonsIn(bar).length, 0);
});

test("did-you-mean is ignored when missing or malformed and shows in quick search", async () => {
  const app = await boot({search:() => ({hits:[app.hit], took_ms:1, did_you_mean:"oops"})});
  await searchFor(app, "alpha");
  assert.equal(app.doc.getElementById("did-you-mean").hidden, true);

  const quick = await boot({quick:true, search:() => ({hits:[], took_ms:1, did_you_mean:["zebra", 3]})});
  await quickType(quick, "zebar");
  const bar = quick.doc.getElementById("did-you-mean");
  assert.equal(bar.hidden, false);
  assert.deepEqual(buttonsIn(bar).map(node => node.textContent), ["zebra"]);
});

test("the material filter is counted, sent, cleared and skipped in quick search", async () => {
  const app = await boot();
  const material = app.doc.getElementById("filter-material");
  const count = app.doc.getElementById("filters-count");
  material.value = "past_paper";
  await material.fire("change");
  assert.equal(count.textContent, "(1 active)");
  assert.equal(searchBodies(app).length, 0, "changing material with an empty query does not search");
  await searchFor(app, "alpha");
  assert.equal(searchBodies(app).at(-1).material, "past_paper");
  const beforeSwitch = searchBodies(app).length;
  material.value = "lecture";
  await material.fire("change");
  await app.settle();
  assert.equal(searchBodies(app).length, beforeSwitch + 1, "changing material reruns an active search");
  assert.equal(searchBodies(app).at(-1).material, "lecture");
  await app.doc.getElementById("filters-clear").fire("click");
  await app.settle();
  assert.equal(material.value, "");
  assert.equal(count.textContent, "");
  assert.equal("material" in searchBodies(app).at(-1), false);

  const quick = await boot({quick:true});
  quick.doc.getElementById("filter-material").value = "lab";
  await quickType(quick, "alpha");
  assert.equal("material" in searchBodies(quick).at(-1), false);
});

test("result cards show a material badge only when the hit has a type", async () => {
  const app = await boot({search:() => ({hits:[
    hitNamed("exam.md", {chunk_id:1, material_type:"past_paper"}),
    hitNamed("plain.md", {chunk_id:2, material_type:null}),
    hitNamed("odd.md", {chunk_id:3, material_type:"textbook"}),
  ]})});
  await searchFor(app, "alpha");
  const cards = app.doc.getElementById("hit-list").querySelectorAll(".hit");
  const badges = cards.map(card => card.querySelectorAll(".hit-material").map(node => node.textContent));
  assert.deepEqual(badges, [["Past paper"], [], ["textbook"]]);

  const quick = await boot({quick:true, search:() => ({hits:[hitNamed("lab1.md", {material_type:"lab"})]})});
  await quickType(quick, "alpha");
  assert.equal(quick.doc.getElementById("hit-list").querySelector(".hit-material").textContent, "Lab");
});

test("quick search never stacks the spelling bar and the exact-words cue", async () => {
  const reply = () => ({hits:[hitNamed("plain.md", {highlights:[]})], took_ms:1,
    did_you_mean:["parsing", "parking"]});
  const quick = await boot({quick:true, search:reply});
  await quickType(quick, "parxing");
  assert.equal(quick.doc.getElementById("did-you-mean").hidden, false);
  const holder = quick.doc.getElementById("results-state");
  assert.ok(!holder.querySelector(".low-confidence-retry"), "the exact-words retry is not stacked");
  assert.equal(holder.querySelectorAll(".notice").length, 0);

  const lone = await boot({quick:true, search:() => ({...reply(), did_you_mean:[]})});
  await quickType(lone, "parxing");
  const cue = lone.doc.getElementById("results-state").querySelector(".low-confidence-notice");
  assert.ok(cue, "without suggestions the exact-words cue still shows");
  assert.ok(cue.querySelector(".low-confidence-retry"));

  const main = await boot({search:reply});
  await searchFor(main, "parxing");
  assert.equal(main.doc.getElementById("did-you-mean").hidden, false);
  assert.ok(main.doc.getElementById("results-state").querySelector(".low-confidence-retry"),
    "the main page has room for both");
});
