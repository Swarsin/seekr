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

async function boot({quick = false, native = false, rejectSettings = false} = {}) {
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
    else if (url === "/api/roots") data = {roots:["/synthetic"], config_path:"/synthetic/config.toml", revision:"r"};
    else if (url === "/api/course") data = {modules:[{name:"logic", display:"logic", weeks:[1], files:3}]};
    else if (url === "/api/search") data = {hits:[hit], took_ms:2, spread:[]};
    else if (url.startsWith("/api/preview?")) data = {chunk:7, ...hit, text:"alpha full passage", page_image:false};
    else if (url === "/api/config") {
      if (init.method === "POST" && rejectSettings) {
        code = 409; data = {error:{code:"stale_config", message:"config changed"}};
      } else data = settings;
    } else if (url === "/api/open") data = {opened:true};
    else throw Error("Unexpected request " + url);
    return {ok:code === 200, status:code, headers:{get:() => "application/json"},
      text:async () => JSON.stringify(data), json:async () => data};
  };
  vm.runInNewContext(fs.readFileSync(path.join(assets, "app.js"), "utf8"), {
    window:win, document:doc, fetch, navigator:{clipboard:{writeText:async text => {win.clipboard = text;}}},
    URL, AbortController, setTimeout, clearTimeout, console,
  });
  const settle = async () => { for (let i = 0; i < 20; i++) await new Promise(resolve => setImmediate(resolve)); };
  await settle();
  return {doc, win, calls, invokes, timers, settle, listeners};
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
