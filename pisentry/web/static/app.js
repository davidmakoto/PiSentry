/* Shared helpers. Loaded on every page.
 *
 * Everything here is an enhancement: the server already rendered the content,
 * so a failure in this file must degrade to "the page is static", never to a
 * blank screen. That is why each entry point checks for its elements and
 * returns quietly when they are absent. */

(function (global) {
  "use strict";

  /** GET JSON, rejecting on non-2xx so callers can show a real error. */
  async function getJSON(url) {
    const response = await fetch(url, { headers: { Accept: "application/json" } });
    if (!response.ok) {
      throw new Error("HTTP " + response.status + " for " + url);
    }
    return response.json();
  }

  /** Human byte count, mirroring the server-side Jinja filter. */
  function formatBytes(count) {
    if (count === null || count === undefined) return "-";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let size = Number(count);
    let unit = 0;
    while (Math.abs(size) >= 1024 && unit < units.length - 1) {
      size /= 1024;
      unit += 1;
    }
    return unit === 0 ? size.toFixed(0) + " B" : size.toFixed(1) + " " + units[unit];
  }

  /** Seconds -> "1h 04m" / "5m 12s" / "9s". */
  function formatDuration(seconds) {
    if (seconds === null || seconds === undefined) return "-";
    const total = Math.max(0, Math.floor(seconds));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h) return h + "h " + String(m).padStart(2, "0") + "m";
    if (m) return m + "m " + String(s).padStart(2, "0") + "s";
    return s + "s";
  }

  /** Unix seconds -> local wall clock, in the *viewer's* timezone. */
  function formatClock(timestamp) {
    if (!timestamp) return "--:--:--";
    return new Date(timestamp * 1000).toLocaleTimeString();
  }

  function setText(id, text) {
    const node = document.getElementById(id);
    if (node && text !== null && text !== undefined) node.textContent = text;
  }

  /* Re-run a task on an interval, but only while the tab is visible: a phone
   * left on the recordings page should not keep the Pi busy answering status
   * polls it will never paint. */
  function pollWhileVisible(fn, intervalMs) {
    let timer = null;
    const tick = async function () {
      try {
        await fn();
      } catch (err) {
        /* Transient; the next tick retries. */
      }
    };
    const start = function () {
      if (timer !== null) return;
      tick();
      timer = global.setInterval(tick, intervalMs);
    };
    const stop = function () {
      if (timer === null) return;
      global.clearInterval(timer);
      timer = null;
    };
    document.addEventListener("visibilitychange", function () {
      if (document.hidden) stop();
      else start();
    });
    if (!document.hidden) start();
    return { start: start, stop: stop };
  }

  global.PiSentry = {
    getJSON: getJSON,
    formatBytes: formatBytes,
    formatDuration: formatDuration,
    formatClock: formatClock,
    setText: setText,
    pollWhileVisible: pollWhileVisible,
  };
})(window);
