const test = require("node:test");
const assert = require("node:assert/strict");
const flows = require("../../src/seekr/web_assets/flows.js");

test("wizard scans real API data, skips model check when ready, and waits for terminal state", async () => {
  const calls = [];
  const frames = [];
  let polls = 0;
  const flow = flows.create({
    sleep: async () => {},
    changed: state => frames.push({ step: state.step, ready: state.ready, job: state.job }),
    api: async (method, path, body) => {
      calls.push({method, path, body});
      if (path === "/api/roots" && method === "GET") return {revision: "one", roots: []};
      if (path === "/api/roots") { assert.equal(body.revision, "one"); return {}; }
      if (path === "/api/setup/scan") return {files: 7, modules: {logic: [1, 2]}};
      if (path === "/api/status") return {activity: {lane: "idle"}, model: {state: "ready"}};
      if (path === "/api/index") return {job_id: "index-job"};
      if (path === "/api/jobs/index-job") return ++polls === 1 ?
        {state: "running", progress: {phase: "preparing", files_processed: 7}} :
        {state: "succeeded", report: {added: 7}};
      throw Error("Unexpected API call: " + path);
    },
  });
  assert.equal(await flow.chooseFolder("/course"), true);
  assert.equal(flow.state.scan.files, 7);
  assert.equal(flow.state.step, 1);
  assert.equal(await flow.index(), true);
  assert.equal(flow.state.step, 3);
  assert.equal(flow.state.ready, true);
  const running = frames.filter(frame => frame.job?.state === "running");
  assert.ok(running.length);
  assert.ok(running.every(frame => !frame.ready), "preparation must not imply completed indexing");
  assert.ok(!calls.some(call => call.path.includes("download") || call.path.includes("model/check")));
});

test("index waits for a startup model check before reading model readiness", async () => {
  const calls = [];
  let statusCalls = 0;
  const flow = flows.create({
    sleep: async () => {},
    api: async (method, path) => {
      calls.push({method, path});
      if (path === "/api/status") {
        statusCalls += 1;
        return statusCalls === 1
          ? {activity: {lane: "model_check"}, model: {state: "loading"}}
          : {activity: {lane: "idle"}, model: {state: "ready"}};
      }
      if (path === "/api/index") return {job_id: "index-job"};
      if (path === "/api/jobs/index-job") return {state: "succeeded"};
      throw Error("Unexpected API call: " + path);
    },
  });
  flow.state.scan = {files: 1, modules: {}};
  assert.equal(await flow.index(), true);
  assert.equal(statusCalls, 2);
  assert.ok(calls.some(call => call.path === "/api/index"));
  assert.ok(!calls.some(call => call.path === "/api/model/check"));
});

test("folder selection waits for a startup model check before saving", async () => {
  const calls = [];
  let statusCalls = 0;
  const flow = flows.create({
    sleep: async () => {},
    api: async (method, path) => {
      calls.push({method, path});
      if (path === "/api/status") {
        statusCalls += 1;
        return statusCalls === 1
          ? {activity: {lane: "model_check"}, model: {state: "loading"}}
          : {activity: {lane: "idle"}, model: {state: "ready"}};
      }
      if (path === "/api/roots" && method === "GET") return {revision: "r", roots: []};
      if (path === "/api/roots") return {roots: ["/course"]};
      if (path === "/api/setup/scan") return {files: 1, modules: {}};
      throw Error("Unexpected API call: " + path);
    },
  });
  assert.equal(await flow.chooseFolder("/course"), true);
  assert.equal(statusCalls, 2);
  const addedAt = calls.findIndex(call => call.path === "/api/roots" && call.method === "POST");
  const lastStatusAt = calls.reduce(
    (last, call, index) => call.path === "/api/status" ? index : last, -1,
  );
  assert.ok(addedAt > lastStatusAt, "the root must be saved after the model check becomes idle");
});

test("an unavailable model never downloads implicitly or advances to ready", async () => {
  const calls = [];
  const flow = flows.create({api: async (method, path) => {
    calls.push(path);
    if (path === "/api/roots") return {revision: "r"};
    if (path === "/api/setup/scan") return {files: 1, modules: {}};
    if (path === "/api/status") return {activity: {lane: "idle"}, model: {state: "unchecked"}};
    if (path === "/api/model/check") return {job_id: "check"};
    if (path === "/api/jobs/check") return {state: "failed"};
    throw Error("unexpected");
  }});
  await flow.chooseFolder("/course");
  assert.equal(await flow.index(), false);
  assert.equal(flow.state.ready, false);
  assert.equal(flow.state.step, 2);
  assert.match(flow.state.error, /no download was started/);
  assert.ok(!calls.some(path => path.includes("download")));
});

test("scan retry does not add the root twice after a saved folder", async () => {
  let adds = 0;
  let scans = 0;
  const flow = flows.create({api: async (method, path) => {
    if (path === "/api/roots") {
      if (method === "POST") adds++;
      return {revision: "r"};
    }
    if (path === "/api/setup/scan" && ++scans === 1) throw Error("service is busy");
    if (path === "/api/status") return {activity: {lane: "idle"}, model: {state: "ready"}};
    return {files: 2, modules: {}};
  }});
  assert.equal(await flow.chooseFolder("/course"), false);
  assert.equal(flow.state.folderSaved, true);
  assert.equal(await flow.chooseFolder("/course"), true);
  assert.equal(adds, 1);
});

test("stale settings preserve edits and never silently retry a mutation", async () => {
  let writes = 0;
  const flow = flows.create({api: async (method, path, body) => {
    assert.equal(path, "/api/config");
    if (method === "GET") return {revision: "old", course_structure: true};
    writes++;
    assert.equal(body.revision, "old");
    throw Object.assign(Error("changed"), {code: "stale_config"});
  }});
  await flow.loadSettings();
  assert.equal(await flow.saveSettings({course_structure: false}), false);
  assert.equal(writes, 1);
  assert.equal(flow.state.settings.revision, "old");
  assert.match(flow.state.settingsError, /Reload settings/);
});

test("partial indexing is explicit; failed indexing cannot reach step three", async () => {
  for (const terminal of ["partial", "failed"]) {
    const flow = flows.create({api: async (method, path) => {
      if (path === "/api/roots") return {revision: "r"};
      if (path === "/api/setup/scan") return {files: 4, modules: {}};
      if (path === "/api/status") return {activity: {lane: "idle"}, model: {state: "ready"}};
      if (path === "/api/index") return {job_id: "job"};
      return {state: terminal, error: terminal === "failed" ? "disk full" : null};
    }});
    await flow.chooseFolder("/course");
    await flow.index();
    assert.equal(flow.state.ready, terminal === "partial");
    if (terminal === "failed") assert.match(flow.state.error, /disk full/);
    else assert.match(flows.progressText(flow.state.job), /Some files/);
  }
});

test("progress text never invents a percentage or claims batches are committed", () => {
  const text = flows.progressText({state: "running", progress: {
    phase: "preparing", files_processed: 12, current_file: "<notes>.md", total: null,
  }});
  assert.match(text, /12 files checked/);
  assert.match(text, /may still be running/);
  assert.ok(!text.includes("%"));
});

test("a pre-existing root is never removed by a folder reset", async () => {
  const calls = [];
  const flow = flows.create({api: async (method, path) => {
    calls.push({method, path});
    if (path === "/api/roots" && method === "GET") {
      return {revision: "r", roots: ["/canonical/existing"]};
    }
    if (path === "/api/roots") return {roots: ["/canonical/existing"]};
    if (path === "/api/setup/scan") return {files: 2, modules: {}};
    if (path === "/api/status") return {activity: {lane: "idle"}, model: {state: "ready"}};
    throw Error("Unexpected API call: " + path);
  }});
  assert.equal(await flow.chooseFolder("/canonical/existing"), true);
  assert.equal(flow.state.savedPath, null);
  assert.equal(await flow.resetFolder(), false);
  assert.ok(!calls.some(call => call.path === "/api/roots/remove"));
});

test("an empty folder can be replaced without changing another client's root", async () => {
  const removed = [];
  let configured = [];
  const flow = flows.create({api: async (method, path, body) => {
    if (path === "/api/roots" && method === "GET") return {roots:configured, revision:"current"};
    if (path === "/api/roots") {
      configured = ["/canonical/empty"];
      return {roots:configured};
    }
    if (path === "/api/setup/scan") return {files:0, modules:{}};
    if (path === "/api/status") return {activity: {lane: "idle"}, model: {state: "ready"}};
    if (path === "/api/roots/remove") {
      assert.equal(body.revision, "current");
      removed.push(body.path);
      configured = configured.filter(root => root !== body.path);
      return {roots:configured};
    }
    throw Error("unexpected request");
  }});
  await flow.chooseFolder("~/empty");
  assert.equal(await flow.index(), false, "empty scans must not claim readiness");
  configured.push("/other-client");
  assert.equal(await flow.resetFolder(), true);
  assert.deepEqual(removed, ["/canonical/empty"]);
  assert.deepEqual(configured, ["/other-client"]);
  assert.equal(flow.state.folderSaved, false);
  assert.equal(flow.state.scan, null);
});
