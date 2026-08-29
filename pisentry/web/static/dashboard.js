/* Dashboard: keep the status panel fresh and the live image alive.
 *
 * MJPEG in an <img> has no error event you can rely on for a *stalled* stream
 * (the connection stays open, frames just stop), so liveness is inferred two
 * ways: the img's error event for a hard failure, and a watchdog that compares
 * the server-reported viewer count and our own load timestamps. */

(function () {
  "use strict";
  const P = window.PiSentry;
  if (!P) return;

  const image = document.getElementById("live-image");
  const overlay = document.getElementById("live-overlay");
  const overlayText = document.getElementById("live-overlay-text");

  /* Back off on repeated failures so a camera that is down does not turn into
   * a reconnect storm against the Pi. */
  const RETRY_BASE_MS = 1500;
  const RETRY_MAX_MS = 20000;
  let retryDelay = RETRY_BASE_MS;
  let retryTimer = null;

  function showOverlay(message) {
    if (!overlay) return;
    if (overlayText) overlayText.textContent = message;
    overlay.hidden = false;
  }

  function hideOverlay() {
    if (overlay) overlay.hidden = true;
    retryDelay = RETRY_BASE_MS;
  }

  function reconnect() {
    if (!image || retryTimer !== null) return;
    showOverlay("Preview disconnected — retrying in " + Math.round(retryDelay / 1000) + "s…");
    retryTimer = window.setTimeout(function () {
      retryTimer = null;
      /* The cache-buster forces a new request; without it Safari happily
       * re-attaches to the dead stream. */
      image.src = "/stream.mjpg?r=" + Date.now();
      retryDelay = Math.min(retryDelay * 2, RETRY_MAX_MS);
    }, retryDelay);
  }

  if (image) {
    image.addEventListener("load", hideOverlay);
    image.addEventListener("error", reconnect);
    /* An MJPEG response that never sends a first frame leaves the img blank
     * with no event at all, so assume trouble until something decodes. */
    window.setTimeout(function () {
      if (!image.naturalWidth) showOverlay("Waiting for the first frame…");
    }, 4000);
  }

  function cameraSummary(camera) {
    if (!camera) return "not attached";
    const parts = [camera.backend, camera.running ? "capturing" : "idle"];
    if (camera.fps) parts.push(camera.fps.toFixed(1) + " fps");
    if (camera.dropped_frames) parts.push(camera.dropped_frames + " dropped");
    return parts.join(" · ");
  }

  function applyStatus(status) {
    const pill = document.getElementById("running-pill");
    if (pill) {
      pill.textContent = status.running ? "running" : "stopped";
      pill.className = "pill " + (status.running ? "ok" : "bad");
    }
    P.setText("viewer-pill", status.viewers + " viewing");
    P.setText("s-camera", cameraSummary(status.camera));
    P.setText("s-viewers", status.viewers);
    P.setText("s-started", status.started_at ? new Date(status.started_at * 1000).toLocaleString() : "never");

    if (status.camera && status.camera.main_size) {
      P.setText("s-size", status.camera.main_size[0] + "×" + status.camera.main_size[1]);
    }
    if (status.recorder) {
      const id = status.recorder.current_segment_id;
      P.setText("s-recorder", id ? "segment #" + id : "idle");
    }
    if (status.index) {
      P.setText("s-footage", status.index.segments + " segments · " + P.formatBytes(status.index.bytes));
      P.setText("s-events", status.index.events + " recorded");
    }
    if (status.disk) {
      P.setText("s-disk", P.formatBytes(status.disk.free) + " free of " + P.formatBytes(status.disk.total));
      const fill = document.getElementById("disk-fill");
      if (fill && status.disk.total) {
        fill.style.width = (status.disk.used / status.disk.total * 100).toFixed(1) + "%";
      }
    }

    const degraded = document.getElementById("degraded-list");
    if (degraded) {
      const warnings = status.degraded || [];
      degraded.textContent = "";
      warnings.forEach(function (item) {
        const li = document.createElement("li");
        li.textContent = item;
        degraded.appendChild(li);
      });
      degraded.hidden = warnings.length === 0;
    }

    /* The camera reporting no recent frame is the one stall the img element
     * cannot tell us about. */
    if (status.camera && status.camera.last_frame_at) {
      const age = Date.now() / 1000 - status.camera.last_frame_at;
      if (age > 10) showOverlay("Camera has not produced a frame for " + Math.round(age) + "s");
    }
    if (status.camera && status.camera.last_error) {
      showOverlay("Camera error: " + status.camera.last_error);
    }
  }

  P.pollWhileVisible(async function () {
    applyStatus(await P.getJSON("/api/status"));
  }, 3000);
})();
