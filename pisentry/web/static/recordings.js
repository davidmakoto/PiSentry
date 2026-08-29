/* Recordings: play a clip and make its event marks useful.
 *
 * The marks and the clip list are already in the HTML (see recordings.html), so
 * this file adds three things and nothing else:
 *   1. clicking a mark seeks the video to that offset;
 *   2. clicking a clip swaps the player in place instead of reloading;
 *   3. the progress bar under the video tracks playback.
 * Every anchor it hijacks still has a working href, so a JS failure just means
 * a page load happens. */

(function () {
  "use strict";
  const P = window.PiSentry;
  if (!P) return;

  const player = document.getElementById("player");
  const timeline = document.getElementById("timeline");
  const progress = document.getElementById("timeline-progress");

  /** The clip's playable length: metadata if the browser has it, else the
   *  index's recorded duration (which is absent while a clip is still open). */
  function span() {
    if (!player) return 0;
    if (isFinite(player.duration) && player.duration > 0) return player.duration;
    return Number(player.dataset.duration) || 0;
  }

  function seekTo(offset) {
    if (!player) return;
    const target = Math.max(0, Number(offset) || 0);
    const apply = function () {
      try {
        player.currentTime = target;
      } catch (err) {
        /* Seeking before metadata is loaded throws in some browsers. */
      }
    };
    if (player.readyState >= 1) apply();
    else player.addEventListener("loadedmetadata", apply, { once: true });
  }

  if (timeline) {
    /* Delegated so marks rebuilt after an in-place clip swap keep working. */
    timeline.addEventListener("click", function (event) {
      const mark = event.target.closest(".mark");
      if (!mark) {
        /* A click on empty track scrubs proportionally. */
        const total = span();
        if (!total) return;
        const box = timeline.getBoundingClientRect();
        seekTo((event.clientX - box.left) / box.width * total);
        return;
      }
      event.preventDefault();
      seekTo(mark.dataset.offset);
      if (player) player.play().catch(function () { /* autoplay may be blocked */ });
    });
  }

  const markList = document.getElementById("mark-list");
  if (markList) {
    markList.addEventListener("click", function (event) {
      const link = event.target.closest(".mark-link");
      if (!link || !player) return;
      event.preventDefault();
      seekTo(link.dataset.offset);
      player.play().catch(function () {});
    });
  }

  if (player && progress) {
    player.addEventListener("timeupdate", function () {
      const total = span();
      progress.style.width = total ? (player.currentTime / total * 100).toFixed(2) + "%" : "0";
    });
  }

  /* Honour ?t= from an "jump to this event" link out of the events page. */
  if (player) {
    const seek = Number(player.dataset.seek || 0);
    if (seek > 0) seekTo(seek);
  }

  /* -- swap clips without a page reload ------------------------------- */
  function renderMarks(segment) {
    if (!timeline) return;
    timeline.querySelectorAll(".mark").forEach(function (node) { node.remove(); });
    const total = segment.duration || 0;
    (segment.events || []).forEach(function (event) {
      const offset = event.offset || 0;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "mark " + event.type;
      button.style.left = (total > 0 ? Math.min(100, offset / total * 100) : 0) + "%";
      button.dataset.offset = offset;
      button.title = event.type + " at " + P.formatClock(event.started_at);
      timeline.appendChild(button);
    });

    if (markList) {
      markList.textContent = "";
      (segment.events || []).forEach(function (event) {
        const li = document.createElement("li");
        const link = document.createElement("a");
        link.className = "mark-link";
        link.href = "/recordings?segment=" + segment.id + "&t=" + (event.offset || 0);
        link.dataset.offset = event.offset || 0;
        link.innerHTML =
          '<span class="badge ' + event.type + '">' + event.type + "</span>" +
          '<span class="mono">+' + P.formatDuration(event.offset || 0) + "</span>" +
          '<span class="muted">' + P.formatClock(event.started_at) + "</span>";
        li.appendChild(link);
        markList.appendChild(li);
      });
    }
  }

  const clipList = document.getElementById("clip-list");
  if (clipList && player) {
    clipList.addEventListener("click", async function (event) {
      const clip = event.target.closest(".clip");
      if (!clip || event.metaKey || event.ctrlKey || event.shiftKey) return;
      event.preventDefault();
      const id = clip.dataset.segmentId;
      clipList.querySelectorAll(".clip").forEach(function (node) {
        node.classList.toggle("active", node === clip);
      });
      try {
        const segment = await P.getJSON("/api/segments/" + id);
        player.src = segment.video_url;
        player.dataset.segmentId = segment.id;
        player.dataset.duration = segment.duration || 0;
        renderMarks(segment);
        P.setText("player-title", new Date(segment.started_at * 1000).toLocaleString());
        P.setText(
          "player-meta",
          P.formatDuration(segment.duration) + " · " + P.formatBytes(segment.size_bytes)
        );
        player.load();
        /* Keep the URL shareable and the back button meaningful. */
        history.replaceState(null, "", "/recordings?segment=" + segment.id);
      } catch (err) {
        window.location.href = clip.getAttribute("href");
      }
    });
  }
})();
