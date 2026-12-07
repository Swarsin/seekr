/* Small, dependency-injected flow controller shared by the real UI and tests.
   No session tokens, DOM, storage, downloads or external URLs live here. */
(function (root, factory) {
  "use strict";
  if (typeof module === "object" && module.exports) { module.exports = factory(); }
  else { root.SeekrFlows = factory(); }
})(typeof window === "undefined" ? globalThis : window, function () {
  "use strict";
  function create(options) {
    var api = options.api;
    var changed = options.changed || function () {};
    var sleep = options.sleep || function (ms) {
      return new Promise(function (resolve) { setTimeout(resolve, ms); });
    };
    var state = {
      step: 1, busy: false, error: "", scan: null, job: null,
      folderSaved: false, savedPath: null, ready: false, settings: null, settingsError: "",
    };
    function publish() { changed(state); }
    function message(error) {
      if (error && error.code === "stale_config") {
        return "Settings changed elsewhere. Reload settings and try again.";
      }
      return (error && error.message) || "The operation failed. Try again.";
    }
    async function waitJob(id) {
      for (;;) {
        state.job = await api("GET", "/api/jobs/" + encodeURIComponent(id));
        publish();
        if (state.job.state !== "running") { return state.job; }
        await sleep(500);
      }
    }
    async function waitIdle() {
      var deadline = Date.now() + 120000;
      for (;;) {
        var status = await api("GET", "/api/status");
        var lane = status && status.activity ? status.activity.lane : null;
        if (lane === "idle") { return status; }
        if (Date.now() >= deadline) {
          throw new Error("Seekr is still busy with " + (lane || "another task") +
            ". Wait for indexing or the local model to finish, then try again.");
        }
        await sleep(200);
      }
    }
    async function chooseFolder(path) {
      if (state.busy) { return false; }
      state.busy = true; state.error = ""; publish();
      try {
        if (!path.trim()) { throw new Error("Choose a course folder first."); }
        await waitIdle();
        var roots = await api("GET", "/api/roots");
        if (!state.folderSaved) {
          var result = await api("POST", "/api/roots", { path: path, revision: roots.revision });
          var added = (result.roots || []).filter(function (root) {
            return (roots.roots || []).indexOf(root) < 0;
          });
          state.savedPath = added.length === 1 ? added[0] : null;
          state.folderSaved = true;
        }
        state.scan = await api("POST", "/api/setup/scan", {});
        return true;
      } catch (error) { state.error = message(error); return false; }
      finally { state.busy = false; publish(); }
    }
    async function index() {
      if (state.busy || !state.scan || !state.scan.files) { return false; }
      state.step = 2; state.busy = true; state.error = ""; state.job = null; publish();
      try {
        var status = await waitIdle();
        if (status.model.state !== "ready") {
          var check = await api("POST", "/api/model/check", {});
          var checked = await waitJob(check.job_id);
          if (checked.state !== "succeeded") {
            throw new Error("The local search model is unavailable. Check the setup panel; no download was started.");
          }
        }
        var started = await api("POST", "/api/index", {});
        var result = await waitJob(started.job_id);
        if (result.state !== "succeeded" && result.state !== "partial") {
          throw new Error(result.error || "Indexing failed. Retry after checking your folder.");
        }
        state.step = 3; state.ready = true;
        return true;
      } catch (error) { state.error = message(error); return false; }
      finally { state.busy = false; publish(); }
    }
    async function resetFolder() {
      if (state.busy || !state.folderSaved || !state.savedPath) { return false; }
      state.busy = true; state.error = ""; publish();
      try {
        var roots = await api("GET", "/api/roots");
        if ((roots.roots || []).indexOf(state.savedPath) >= 0) {
          await api("POST", "/api/roots/remove", { path: state.savedPath, revision: roots.revision });
        }
        state.folderSaved = false; state.savedPath = null; state.scan = null;
        state.step = 1; state.ready = false; state.job = null;
        return true;
      } catch (error) { state.error = message(error); return false; }
      finally { state.busy = false; publish(); }
    }
    async function loadSettings() {
      state.settingsError = "";
      try { state.settings = await api("GET", "/api/config"); return true; }
      catch (error) { state.settingsError = message(error); return false; }
      finally { publish(); }
    }
    async function saveSettings(values) {
      if (!state.settings) { return false; }
      state.settingsError = "";
      try {
        state.settings = await api("POST", "/api/config",
          Object.assign({}, values, { revision: state.settings.revision }));
        return true;
      } catch (error) { state.settingsError = message(error); return false; }
      finally { publish(); }
    }
    return { state: state, chooseFolder: chooseFolder, resetFolder: resetFolder, index: index,
      loadSettings: loadSettings, saveSettings: saveSettings };
  }
  function progressText(job) {
    if (!job) { return "Preparing the local search model…"; }
    if (job.state !== "running") {
      return job.state === "partial" ? "Some files could not be indexed. See Index status." :
        job.state === "succeeded" ? "Indexing finished." : "Indexing did not finish.";
    }
    var progress = job.progress;
    if (!progress || progress.phase === "loading") { return "Loading the local model…"; }
    return String(progress.files_processed) + " files checked" +
      (progress.current_file ? " · " + progress.current_file : "") +
      ". Embedding and saving may still be running.";
  }
  return { create: create, progressText: progressText };
});
