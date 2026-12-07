#!/usr/bin/env node
/* End-to-end acceptance driver for the seekr local web UI.
 *
 * Usage: node drive.mjs <base-url> <course-path> <screenshot-dir>
 *
 * This deliberately uses only Node built-ins and the Chrome DevTools
 * Protocol (via the global WebSocket). It never reads or prints the service
 * token: the page obtains its own session token, exactly as the real UI does.
 */
"use strict";

import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function debug(message) {
  if (process.env.SEEKR_BROWSER_DEBUG === "1") {
    process.stderr.write("[browser] " + message + "\n");
  }
}

const consoleErrors = [];
let cdp = null;
let browser = null;
let profileDir = null;
let emitted = false;

function emit(payload, code) {
  if (emitted) {
    return;
  }
  emitted = true;
  const line = "RESULT " + JSON.stringify(payload) + "\n";
  process.stdout.write(line, () => process.exit(code));
  // process.exit is required because the DevTools WebSocket otherwise keeps
  // the Node event loop alive. Flush first, then force an exit even if the
  // stdout callback never fires.
  setTimeout(() => process.exit(code), 2000).unref();
}

function consoleArgumentText(argument) {
  if (!argument || typeof argument !== "object") {
    return String(argument);
  }
  if (typeof argument.value === "string") {
    return argument.value;
  }
  if (argument.value !== undefined) {
    try {
      return JSON.stringify(argument.value);
    } catch {
      return String(argument.value);
    }
  }
  return argument.description || argument.unserializableValue || argument.type || "";
}

class CDP {
  constructor(url) {
    this.ws = new WebSocket(url);
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Set();
    this.closedError = null;
    this.opened = new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        reject(new Error("timed out connecting to Chrome DevTools"));
      }, 15000);
      this.ws.addEventListener("open", () => {
        clearTimeout(timer);
        resolve();
      }, { once: true });
      this.ws.addEventListener("error", () => {
        clearTimeout(timer);
        reject(new Error("Chrome DevTools WebSocket failed to open"));
      }, { once: true });
    });
    this.ws.addEventListener("message", (event) => this._message(event));
    this.ws.addEventListener("close", () => this._fail(new Error("Chrome DevTools WebSocket closed")));
    this.ws.addEventListener("error", () => this._fail(new Error("Chrome DevTools WebSocket errored")));
  }

  _fail(error) {
    if (this.closedError === null) {
      this.closedError = error;
    }
    for (const entry of this.pending.values()) {
      entry.reject(error);
    }
    this.pending.clear();
  }

  _message(event) {
    let text;
    if (typeof event.data === "string") {
      text = event.data;
    } else if (event.data instanceof ArrayBuffer) {
      text = Buffer.from(event.data).toString("utf8");
    } else {
      text = String(event.data);
    }
    let message;
    try {
      message = JSON.parse(text);
    } catch {
      return;
    }
    if (message.id !== undefined) {
      const entry = this.pending.get(message.id);
      if (!entry) {
        return;
      }
      this.pending.delete(message.id);
      if (message.error) {
        entry.reject(new Error(entry.method + ": " + (message.error.message || "CDP error")));
      } else {
        entry.resolve(message.result || {});
      }
      return;
    }
    for (const listener of this.listeners) {
      try {
        listener(message);
      } catch {
        // A diagnostics listener must never take down the run.
      }
    }
  }

  onEvent(listener) {
    this.listeners.add(listener);
  }

  send(method, params = {}, sessionId, timeoutMs = 30000) {
    const id = this.nextId++;
    const message = { id, method, params };
    if (sessionId) {
      message.sessionId = sessionId;
    }
    return new Promise((resolve, reject) => {
      if (this.closedError !== null) {
        reject(this.closedError);
        return;
      }
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(method + ": timed out after " + timeoutMs + " ms"));
      }, timeoutMs);
      this.pending.set(id, {
        resolve: (result) => {
          clearTimeout(timer);
          resolve(result);
        },
        reject: (error) => {
          clearTimeout(timer);
          reject(error);
        },
        method,
      });
      try {
        this.ws.send(JSON.stringify(message));
      } catch (error) {
        this.pending.delete(id);
        clearTimeout(timer);
        reject(error);
      }
    });
  }
}

function waitForExit(child, timeoutMs) {
  return new Promise((resolve) => {
    if (child.exitCode !== null || child.signalCode !== null) {
      resolve(true);
      return;
    }
    const timer = setTimeout(() => {
      child.off("exit", onExit);
      resolve(false);
    }, timeoutMs);
    const onExit = () => {
      clearTimeout(timer);
      resolve(true);
    };
    child.once("exit", onExit);
  });
}

async function stopBrowser() {
  const child = browser;
  const directory = profileDir;
  browser = null;
  profileDir = null;
  if (child && child.exitCode === null && child.signalCode === null) {
    try {
      child.kill("SIGTERM");
    } catch {
      // The process may already be gone.
    }
    if (!(await waitForExit(child, 3000))) {
      try {
        child.kill("SIGKILL");
      } catch {
        // Ignore a racing exit.
      }
      await waitForExit(child, 3000);
    }
  }
  if (directory) {
    try {
      fs.rmSync(directory, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
    } catch {
      // A profile left behind by a crashed Chrome must not hide the real result.
    }
  }
}

function waitForDevToolsWebSocket(child) {
  return new Promise((resolve, reject) => {
    let stderr = "";
    let settled = false;
    const timer = setTimeout(() => {
      finish(new Error("Chrome did not expose DevTools within 20 s"));
    }, 20000);
    function cleanup() {
      clearTimeout(timer);
      child.off("exit", onExit);
      child.off("error", onError);
    }
    function finish(error, url) {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      if (error) {
        let detail = "";
        if (stderr.trim()) {
          const clipped = stderr.length > 4000
            ? stderr.slice(0, 2000) + "\n[...]\n" + stderr.slice(-2000)
            : stderr;
          detail = "\nChrome stderr:\n" + clipped;
        }
        reject(new Error(error.message + detail));
      } else {
        resolve(url);
      }
    }
    function onExit(code, signal) {
      finish(new Error(
        "Chrome exited before DevTools was ready (" + (code === null ? signal : code) + ")",
      ));
    }
    function onError(error) {
      finish(new Error("Could not start Chrome: " + error.message));
    }
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk) => {
      if (settled) {
        return;
      }
      stderr += chunk;
      const match = /DevTools listening on (ws:\/\/[^\s]+)/.exec(stderr);
      if (match) {
        finish(null, match[1]);
      } else if (stderr.length > 200000) {
        stderr = stderr.slice(-100000);
      }
    });
    child.once("exit", onExit);
    child.once("error", onError);
  });
}

async function evaluate(sessionId, expression, awaitPromise = true) {
  const reply = await cdp.send("Runtime.evaluate", {
    expression,
    returnByValue: true,
    awaitPromise,
    userGesture: true,
  }, sessionId);
  if (reply.exceptionDetails) {
    const details = reply.exceptionDetails.exception || {};
    throw new Error(details.description || reply.exceptionDetails.text || "page evaluation failed");
  }
  return reply.result ? reply.result.value : undefined;
}

async function waitFor(sessionId, expression, label, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  let lastError = null;
  while (Date.now() < deadline) {
    try {
      const value = await evaluate(sessionId, expression, true);
      if (value) {
        return value;
      }
    } catch (error) {
      lastError = error;
    }
    await sleep(100);
  }
  const suffix = lastError ? " (last evaluation error: " + lastError.message + ")" : "";
  throw new Error("Timed out after " + timeoutMs + " ms waiting for " + label + suffix);
}

function visibleExpression(id) {
  return "(() => { const node = document.getElementById(" + JSON.stringify(id) +
    "); return Boolean(node) && !node.hidden && node.getClientRects().length > 0; })()";
}

function fillExpression(id, value, dispatchInput = true) {
  return "(() => { const node = document.getElementById(" + JSON.stringify(id) +
    "); node.value = " + JSON.stringify(value) + ";" +
    (dispatchInput ? " node.dispatchEvent(new Event('input', { bubbles: true }));" : "") +
    " return node.value; })()";
}

function clickExpression(id) {
  return "(() => { const node = document.getElementById(" + JSON.stringify(id) +
    "); if (!node) { return false; } node.click(); return true; })()";
}

async function attachPage(url) {
  const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
  await cdp.send("Page.enable", {}, sessionId);
  await cdp.send("Runtime.enable", {}, sessionId);
  await cdp.send("Log.enable", {}, sessionId);
  const navigation = await cdp.send("Page.navigate", { url }, sessionId);
  if (navigation.errorText) {
    throw new Error("Could not navigate to " + url + ": " + navigation.errorText);
  }
  return sessionId;
}

async function screenshot(sessionId, directory, name) {
  const { data } = await cdp.send("Page.captureScreenshot", {
    format: "png",
    fromSurface: true,
    captureBeyondViewport: false,
  }, sessionId);
  const file = path.join(directory, name + ".png");
  fs.writeFileSync(file, Buffer.from(data, "base64"));
  return file;
}

async function settleLayout(sessionId) {
  await evaluate(sessionId, "new Promise((resolve) => requestAnimationFrame(() => " +
    "requestAnimationFrame(() => resolve(true))))", true);
}

async function layoutMetrics(sessionId) {
  return evaluate(sessionId, "(() => { const doc = document.documentElement;" +
    " const body = document.body; const scrollWidth = Math.max(" +
    "doc ? doc.scrollWidth : 0, body ? body.scrollWidth : 0);" +
    " return { innerWidth: window.innerWidth, clientWidth: doc ? doc.clientWidth : 0," +
    " scrollWidth, overflow: scrollWidth > window.innerWidth + 1 }; })()", true);
}

function parseCssColour(value) {
  const match = /rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i.exec(String(value));
  if (!match) {
    throw new Error("Could not parse computed CSS colour: " + value);
  }
  return [Number(match[1]), Number(match[2]), Number(match[3])];
}

function channelLuminance(value) {
  const channel = value / 255;
  return channel <= 0.03928
    ? channel / 12.92
    : Math.pow((channel + 0.055) / 1.055, 2.4);
}

function contrastRatio(foreground, background) {
  const luminance = (colour) => {
    const [red, green, blue] = parseCssColour(colour);
    return 0.2126 * channelLuminance(red) +
      0.7152 * channelLuminance(green) +
      0.0722 * channelLuminance(blue);
  };
  const first = luminance(foreground);
  const second = luminance(background);
  return (Math.max(first, second) + 0.05) / (Math.min(first, second) + 0.05);
}

async function failureContext(sessionId) {
  if (!sessionId || !cdp) {
    return "";
  }
  try {
    return await evaluate(sessionId, "(() => {" +
      " const text = (id) => { const node = document.getElementById(id);" +
      " return node ? String(node.textContent || '').trim().slice(0, 240) : ''; };" +
      " return JSON.stringify({ url: location.href, title: document.title," +
      " wizardError: text('wizard-error'), wizardProgress: text('wizard-progress-text')," +
      " settingsError: text('settings-error'), feedback: text('settings-feedback') });" +
      " })()", true);
  } catch {
    return "";
  }
}

async function main() {
  const [baseUrlArg, coursePath, screenshotDir] = process.argv.slice(2);
  if (!baseUrlArg || !coursePath || !screenshotDir) {
    throw new Error("usage: node drive.mjs <base-url> <course-path> <screenshot-dir>");
  }
  const baseUrl = baseUrlArg.replace(/\/+$/, "");
  const chromePath = process.env.CHROME_PATH;
  if (!chromePath) {
    throw new Error("CHROME_PATH is not set");
  }
  fs.mkdirSync(screenshotDir, { recursive: true });

  profileDir = fs.mkdtempSync(path.join(os.tmpdir(), "seekr-browser-profile-"));
  const chromeEnv = { ...process.env };
  const chromeTmp = process.env.SEEKR_CHROME_TMPDIR;
  if (chromeTmp) {
    // Chrome's Unix singleton socket has a short path limit. The test points
    // this at a short alias of its pytest-owned temp directory.
    chromeEnv.TMPDIR = chromeTmp;
    chromeEnv.TEMP = chromeTmp;
    chromeEnv.TMP = chromeTmp;
  }
  browser = spawn(chromePath, [
    "--headless=new",
    "--remote-debugging-port=0",
    "--user-data-dir=" + profileDir,
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-gpu",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
    "--disable-background-timer-throttling",
    "--window-size=1440,900",
    "about:blank",
  ], { stdio: ["ignore", "ignore", "pipe"], env: chromeEnv });
  // The DevTools wait below handles early spawn failures; this listener keeps
  // a late platform error from becoming an uncaught event after startup.
  browser.on("error", () => {});
  const wsUrl = await waitForDevToolsWebSocket(browser);
  cdp = new CDP(wsUrl);
  await cdp.opened;
  cdp.onEvent((message) => {
    if (message.method === "Runtime.consoleAPICalled" && message.params &&
        message.params.type === "error") {
      const args = Array.isArray(message.params.args) ? message.params.args : [];
      consoleErrors.push(args.map(consoleArgumentText).join(" ").trim() || "console.error");
    } else if (message.method === "Runtime.exceptionThrown" && message.params) {
      const details = message.params.exceptionDetails || {};
      const exception = details.exception || {};
      consoleErrors.push(
        exception.description || details.text || "uncaught page exception",
      );
    } else if (message.method === "Log.entryAdded" && message.params) {
      const entry = message.params.entry || {};
      if (entry.level === "error") {
        const text = entry.text || "browser log error";
        consoleErrors.push(entry.url ? text + " (" + entry.url + ")" : text);
      }
    }
  });

  let mainSession = null;
  let quickSession = null;
  try {
    // --- empty-profile first run and indexing -----------------------------
    debug("opening main page");
    mainSession = await attachPage(baseUrl + "/");
    await waitFor(mainSession, visibleExpression("wizard"), "the setup wizard", 30000);
    await waitFor(mainSession, visibleExpression("wizard-step-1"),
      "wizard step 1", 30000);
    debug("wizard visible");

    await evaluate(mainSession, fillExpression("wizard-path", coursePath), true);
    await evaluate(mainSession, clickExpression("wizard-scan"), true);
    await waitFor(mainSession, visibleExpression("wizard-index"),
      "the wizard scan result", 60000);
    debug("scan complete");
    const summary = String(await evaluate(mainSession,
      "document.getElementById('wizard-summary').textContent.trim()", true));
    if (!/\d+\s+files/.test(summary)) {
      throw new Error("wizard summary does not report a file count: " + summary);
    }
    if (/^Found 0 modules · 0 week/.test(summary)) {
      throw new Error("wizard scan found no modules or week labels: " + summary);
    }

    await evaluate(mainSession, clickExpression("wizard-index"), true);
    await waitFor(mainSession, visibleExpression("wizard-step-3"),
      "wizard step 3 after indexing", 180000);
    debug("indexing complete");
    const ready = String(await evaluate(mainSession,
      "document.getElementById('wizard-ready').textContent.trim()", true));
    if (!/ready/i.test(ready)) {
      throw new Error("wizard did not report readiness: " + ready);
    }
    await screenshot(mainSession, screenshotDir, "wizard-ready");
    await evaluate(mainSession, clickExpression("wizard-finish"), true);
    await waitFor(mainSession, "document.getElementById('wizard').hidden === true",
      "the wizard to close", 30000);
    debug("wizard closed");

    // --- search, highlights and preview ----------------------------------
    await evaluate(mainSession, fillExpression("query", "bias variance", true), true);
    await evaluate(mainSession,
      "(() => { const form = document.getElementById('search-form'); form.requestSubmit(); return true; })()",
      true);
    await waitFor(mainSession,
      "document.querySelectorAll('#hit-list .hit').length > 0", "search hits", 60000);
    debug("search hits visible");
    const highlightedTerms = Number(await evaluate(mainSession,
      "document.querySelectorAll('#hit-list .hit mark').length", true));
    if (!(highlightedTerms >= 1)) {
      throw new Error("search results contain no highlighted terms");
    }
    const firstHit = String(await evaluate(mainSession,
      "(() => { const hit = document.querySelector('#hit-list .hit');" +
      " const pathNode = hit && hit.querySelector('.hit-path');" +
      " return pathNode ? pathNode.textContent.trim() : (hit ? hit.textContent.trim() : '');" +
      " })()", true));
    // The .hit element itself is the click target (its nested buttons are ignored).
    await evaluate(mainSession,
      "(() => { const hit = document.querySelector('#hit-list .hit'); hit.click(); return true; })()",
      true);
    await waitFor(mainSession, "(() => {" +
      " const panel = document.getElementById('preview-panel');" +
      " const text = document.getElementById('preview-text');" +
      " if (!panel || panel.hidden || !text) { return false; }" +
      " const body = String(text.textContent || '').trim();" +
      " return body.length > 0 && body !== 'Loading preview…';" +
      " })()", "the passage preview", 30000);
    const previewChars = Number(await evaluate(mainSession,
      "String(document.getElementById('preview-text').textContent || '').trim().length", true));
    debug("preview visible with " + previewChars + " chars");
    await screenshot(mainSession, screenshotDir, "search-preview");
    const desktopLayout = await layoutMetrics(mainSession);
    if (desktopLayout.overflow) {
      throw new Error("horizontal overflow at 1440 px: " + JSON.stringify(desktopLayout));
    }
    debug("1440 layout is clean");

    // --- settings persistence and accessibility --------------------------
    await evaluate(mainSession, clickExpression("tab-settings"), true);
    await waitFor(mainSession, visibleExpression("view-settings"),
      "the settings view", 30000);
    await waitFor(mainSession,
      "(() => { const node = document.getElementById('settings-week-pattern');" +
      " return Boolean(node) && node.value.trim().length > 0; })()",
      "loaded settings", 30000);
    debug("settings loaded");
    const originalPattern = String(await evaluate(mainSession,
      "document.getElementById('settings-week-pattern').value", true));
    const newPattern = String.raw`(?:week|wk)0*(\d{1,2})`;
    await evaluate(mainSession, fillExpression("settings-week-pattern", newPattern, true), true);
    await evaluate(mainSession,
      "(() => { document.getElementById('settings-feedback').textContent = '';" +
      " document.getElementById('settings-form').requestSubmit(); return true; })()",
      true);
    await waitFor(mainSession,
      "String(document.getElementById('settings-feedback').textContent || '').toLowerCase().includes('saved')",
      "settings save feedback", 30000);
    // Replace the input with a marker first so a successful reload proves the
    // value came back from disk rather than merely still being on screen.
    await evaluate(mainSession,
      fillExpression("settings-week-pattern", "__seekr_reload_marker__", false), true);
    await evaluate(mainSession, clickExpression("settings-reload"), true);
    await waitFor(mainSession,
      "document.getElementById('settings-week-pattern').value === " + JSON.stringify(newPattern),
      "the saved week pattern after reload", 30000);
    await screenshot(mainSession, screenshotDir, "settings");
    await evaluate(mainSession, fillExpression("settings-week-pattern", originalPattern, true), true);
    await evaluate(mainSession,
      "(() => { document.getElementById('settings-feedback').textContent = '';" +
      " document.getElementById('settings-form').requestSubmit(); return true; })()",
      true);
    await waitFor(mainSession,
      "String(document.getElementById('settings-feedback').textContent || '').toLowerCase().includes('saved')",
      "restoring the original week pattern", 30000);
    await evaluate(mainSession,
      fillExpression("settings-week-pattern", "__seekr_reload_marker__", false), true);
    await evaluate(mainSession, clickExpression("settings-reload"), true);
    await waitFor(mainSession,
      "document.getElementById('settings-week-pattern').value === " + JSON.stringify(originalPattern),
      "the restored week pattern after reload", 30000);
    debug("settings persisted and restored");

    // --- quick search in a second target ---------------------------------
    debug("opening quick target");
    quickSession = await attachPage(baseUrl + "/quick");
    await waitFor(quickSession, visibleExpression("query"), "the quick-search input", 30000);
    await evaluate(quickSession, fillExpression("query", "bias variance", true), true);
    await waitFor(quickSession,
      "document.querySelectorAll('#hit-list .hit').length > 0", "quick-search hits", 60000);
    const quickCount = Number(await evaluate(quickSession,
      "document.querySelectorAll('#hit-list .hit').length", true));
    debug("quick hits visible: " + quickCount);
    if (!(quickCount >= 1 && quickCount <= 8)) {
      throw new Error("quick search returned " + quickCount + " hits; expected 1..8");
    }
    await screenshot(quickSession, screenshotDir, "quick-search");
    await evaluate(quickSession,
      "(() => { document.dispatchEvent(new KeyboardEvent('keydown'," +
      " { key: 'Enter', bubbles: true, cancelable: true })); return true; })()", true);
    debug("quick Enter dispatched");
    await waitFor(quickSession, "(() => {" +
      " if (window.location.pathname !== '/') { return false; }" +
      " const panel = document.getElementById('preview-panel');" +
      " const text = document.getElementById('preview-text');" +
      " if (!panel || panel.hidden || !text) { return false; }" +
      " const body = String(text.textContent || '').trim();" +
      " return body.length > 0 && body !== 'Loading preview…';" +
      " })()", "the quick-search preview in the main view", 60000);
    debug("quick preview opened");
    const quickPreviewTitle = String(await evaluate(quickSession,
      "document.getElementById('preview-title').textContent.trim()", true));
    if (!quickPreviewTitle) {
      throw new Error("the quick-search preview has an empty title");
    }

    // --- 390 px layouts ---------------------------------------------------
    debug("switching main target to 390 px");
    // The quick target is foreground after its navigation. Bring the main
    // target back before emulating it, or Chrome can leave the next
    // Runtime.evaluate for this background target unanswered.
    await cdp.send("Page.bringToFront", {}, mainSession);
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: 390,
      height: 844,
      deviceScaleFactor: 1,
      mobile: true,
    }, mainSession);
    await waitFor(mainSession, "window.innerWidth === 390", "a 390 px viewport", 10000);
    await evaluate(mainSession, clickExpression("tab-search"), true);
    await waitFor(mainSession, visibleExpression("view-search"),
      "the search view at 390 px", 10000);
    await settleLayout(mainSession);
    const searchLayout = await layoutMetrics(mainSession);
    if (searchLayout.overflow) {
      throw new Error("horizontal overflow at 390 px (search): " + JSON.stringify(searchLayout));
    }
    await screenshot(mainSession, screenshotDir, "main-390");
    debug("390 search layout is clean");
    await evaluate(mainSession, clickExpression("tab-settings"), true);
    await waitFor(mainSession, visibleExpression("view-settings"),
      "the settings view at 390 px", 10000);
    await settleLayout(mainSession);
    const settingsLayout = await layoutMetrics(mainSession);
    if (settingsLayout.overflow) {
      throw new Error("horizontal overflow at 390 px (settings): " + JSON.stringify(settingsLayout));
    }
    await screenshot(mainSession, screenshotDir, "settings-390");
    debug("390 settings layout is clean");

    // --- dark-mode 390 px contrast ---------------------------------------
    await cdp.send("Emulation.setEmulatedMedia", {
      features: [{ name: "prefers-color-scheme", value: "dark" }],
    }, mainSession);
    await waitFor(mainSession,
      "window.matchMedia('(prefers-color-scheme: dark)').matches",
      "the dark color scheme", 10000);
    await evaluate(mainSession, clickExpression("tab-search"), true);
    await waitFor(mainSession, visibleExpression("view-search"),
      "the search view in dark mode", 10000);
    await settleLayout(mainSession);
    const buttonColours = await evaluate(mainSession,
      "(() => { const style = getComputedStyle(document.getElementById('search-submit'));" +
      " return { color: style.color, backgroundColor: style.backgroundColor }; })()", true);
    const buttonContrast = contrastRatio(buttonColours.color, buttonColours.backgroundColor);
    if (!(buttonContrast >= 4.5)) {
      throw new Error("dark-mode search button contrast " + buttonContrast.toFixed(2) +
        ":1 is below 4.5:1 (" + JSON.stringify(buttonColours) + ")");
    }
    await screenshot(mainSession, screenshotDir, "dark-390");
    debug("dark 390 layout is clean");

    return {
      ok: true,
      summary,
      ready,
      firstHit,
      highlightedTerms,
      previewChars,
      quickCount,
      quickPreviewTitle,
      consoleErrors: consoleErrors.slice(),
    };
  } catch (error) {
    const context = await failureContext(mainSession);
    let message = error && error.message ? error.message : String(error);
    if (context) {
      message += " | page: " + context;
    }
    const failure = new Error(message);
    failure.consoleErrors = consoleErrors.slice();
    throw failure;
  }
}

let payload;
let exitCode;
try {
  payload = await main();
  exitCode = 0;
} catch (error) {
  payload = {
    ok: false,
    error: error && error.message ? error.message : String(error),
    consoleErrors: Array.isArray(error && error.consoleErrors)
      ? error.consoleErrors
      : consoleErrors.slice(),
  };
  exitCode = 1;
}
try {
  await stopBrowser();
} catch {
  // Cleanup must never replace the real result.
}
emit(payload, exitCode);
