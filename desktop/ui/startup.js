(function () {
  "use strict";
  var field = document.getElementById("diagnostics");
  document.getElementById("copy").addEventListener("click", async function () {
    try { await navigator.clipboard.writeText(field.value); }
    catch (_) { field.focus(); field.select(); }
  });
  async function poll() {
    try {
      var status = await window.__TAURI__.core.invoke("startup_state");
      field.value = status.diagnostics;
      if (status.error) {
        document.getElementById("heading").textContent = "seekr could not start";
        document.getElementById("message").textContent = status.error;
        document.getElementById("help").hidden = false;
      }
    } catch (_) {
      document.getElementById("message").textContent = "Startup status is unavailable. Reopen seekr to try again.";
    }
    window.setTimeout(poll, 500);
  }
  poll();
})();
