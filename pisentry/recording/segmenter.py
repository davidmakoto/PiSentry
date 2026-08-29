"""Continuous recording: encoded H.264 in, playable MP4 segments out.

The camera hands us an H.264 *elementary stream* one access unit at a time.
Turning that into files is done by handing the bytes to ``ffmpeg -c copy``: the
Pi's hardware encoder has already done the expensive work, and re-encoding on
the CPU is not affordable, so we only ever re-*mux*.

Three rules shape everything in this module:

**The capture thread must never block.** ``write_chunk`` is called from the
camera's capture loop; a stall there stalls the sensor and drops frames for the
preview and the detectors too. So ``write_chunk`` only pushes onto a bounded
queue and returns. A dedicated writer thread is the only thing that ever
touches ffmpeg's stdin. When the queue is full we throw video away rather than
wait -- see :meth:`SegmentRecorder.write_chunk` for which chunk we sacrifice.

**Segments rotate on a keyframe.** A new file is started at the first IDR at or
after ``recording.segment_seconds``, never in the middle of a GOP. H.264
inter-frames reference earlier frames, so a file that begins mid-GOP is
undecodable until its first IDR: the browser shows nothing, or garbage, for the
first second or two. Rotating on an IDR makes every segment play standalone,
which is the whole point of segmenting.

This assumes the encoder repeats SPS/PPS inline before every IDR (picamera2 is
configured to; see ``docs/ARCHITECTURE.md``). Without inline headers only the
first segment of a run carries the parameter sets and every later file is
undecodable. We deliberately do not parse NAL units here to compensate: the
capture path stays byte-agnostic and cheap.

**ffmpeg's stderr must be drained.** A subprocess whose stderr pipe fills up
blocks in ``write()`` forever, and since the same process is the one reading our
stdin, that deadlocks the writer thread and thereby all recording. Every ffmpeg
we spawn therefore gets a small reader thread that consumes stderr into a
bounded deque, which doubles as the error message we log if it dies.
"""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pisentry.camera.base import EncodedChunk
from pisentry.config import Config
from pisentry.recording.index import Index

log = logging.getLogger(__name__)

#: Roughly how many seconds of encoded video the hand-off queue may buffer. The
#: queue exists to absorb a slow disk or an ffmpeg restart, not to be a
#: reservoir: a long queue only delays the moment we start dropping while
#: growing latency and memory.
QUEUE_SECONDS = 3.0
MIN_QUEUE_CHUNKS = 30

#: How long to wait for ffmpeg to finish writing the moov atom after we close
#: its stdin, before escalating to SIGTERM and then SIGKILL. Finalising a
#: ``+faststart`` file means rewriting it, so allow generously more than a
#: normal exit needs -- but never wait unbounded, shutdown has to complete.
FFMPEG_EXIT_TIMEOUT = 10.0
FFMPEG_SIGNAL_TIMEOUT = 2.0
#: Cap on how long the writer thread keeps draining the queue during stop().
DRAIN_TIMEOUT = 5.0
#: Upper bound on how long stop() waits for the writer thread overall.
WRITER_JOIN_TIMEOUT = FFMPEG_EXIT_TIMEOUT + FFMPEG_SIGNAL_TIMEOUT * 2 + DRAIN_TIMEOUT + 2.0
#: Lines of ffmpeg stderr kept for diagnostics.
STDERR_TAIL_LINES = 20

#: If the encoder never flags a keyframe (misconfigured backend, exotic
#: hardware) waiting for one forever would silently record nothing at all.
#: After this many chunks we start a segment anyway and log about it; the file
#: is undecodable up to its first real IDR, which still beats no recording.
MAX_CHUNKS_WITHOUT_KEYFRAME = 300

#: How many queued chunks a keyframe may evict to make room for itself.
KEYFRAME_EVICTION_LIMIT = 8


@dataclass(slots=True)
class _OpenSegment:
    """Bookkeeping for the segment currently being written."""

    id: int
    path: Path
    started_at: float
    process: subprocess.Popen[bytes]
    stderr_lines: deque[str]
    stderr_thread: threading.Thread
    bytes_written: int = 0
    chunks_written: int = 0
    #: Capture timestamp of the last chunk actually muxed. Used as the
    #: segment's end time so ``ended_at``/``duration`` describe the *media*
    #: rather than however long our shutdown took.
    last_timestamp: float = 0.0
    failed: bool = False


@dataclass(slots=True)
class _Counters:
    """Run-lifetime statistics, surfaced by :meth:`SegmentRecorder.status`."""

    segments_written: int = 0
    chunks_written: int = 0
    bytes_written: int = 0
    dropped_chunks: int = 0
    dropped_keyframes: int = 0
    skipped_awaiting_keyframe: int = 0
    ffmpeg_failures: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class SegmentRecorder:
    """Writes the encoded stream to rotating MP4 files and indexes them.

    Implements :class:`~pisentry.camera.base.RecordingSink`. Lifecycle is
    ``start()`` -> many ``write_chunk()`` -> ``stop()``; both lifecycle calls
    are idempotent and bounded in time.
    """

    def __init__(self, config: Config, index: Index) -> None:
        self.config = config
        self.index = index
        self._camera_id = config.camera_id
        self._directory = Path(config.recording.directory)
        self._segment_seconds = float(config.recording.segment_seconds)
        self._width, self._height = config.camera.main_size
        # The queue is sized in *frames* from the configured frame rate so the
        # buffered latency is roughly QUEUE_SECONDS regardless of fps.
        maxsize = max(MIN_QUEUE_CHUNKS, int(config.camera.fps * QUEUE_SECONDS))
        self._queue: queue.Queue[EncodedChunk] = queue.Queue(maxsize=maxsize)
        self._counters = _Counters()
        self._lifecycle = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stopped = False
        self._started_at: float | None = None
        self._last_error: str | None = None
        # Owned by the writer thread; other threads only ever *read* the
        # reference (a single attribute load is atomic), never its internals'
        # consistency, so status() and current_segment_id need no lock and can
        # never be blocked by a rotation.
        self._segment: _OpenSegment | None = None
        self._chunks_without_keyframe = 0
        self._ffmpeg = shutil.which("ffmpeg") or "ffmpeg"

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        """Spawn the writer thread. The first segment opens on the first chunk."""
        with self._lifecycle:
            if self._thread is not None:
                return
            self._directory.mkdir(parents=True, exist_ok=True)
            self._stop_event.clear()
            self._stopped = False
            self._started_at = time.time()
            self._thread = threading.Thread(
                target=self._writer_loop, name="pisentry-segment-writer", daemon=True
            )
            self._thread.start()
            log.info(
                "segment recorder started: dir=%s segment_seconds=%.0f queue=%d",
                self._directory,
                self._segment_seconds,
                self._queue.maxsize,
            )

    def stop(self) -> None:
        """Drain, close the open segment and index it. Never hangs forever."""
        with self._lifecycle:
            thread = self._thread
            self._thread = None
            self._stopped = True
            self._stop_event.set()
        if thread is None:
            return
        thread.join(timeout=WRITER_JOIN_TIMEOUT)
        if thread.is_alive():
            # Should not happen: every wait inside the writer is bounded. Kill
            # ffmpeg anyway so we do not leak a process holding the file open.
            log.error("segment writer thread did not stop; killing ffmpeg")
            self._kill_orphan()
        log.info("segment recorder stopped: %d segment(s) written", self._counters.segments_written)

    # -- capture-thread entry point ---------------------------------------
    def write_chunk(self, chunk: EncodedChunk) -> None:
        """Queue one access unit. Called on the capture thread; never blocks.

        On a full queue we drop rather than wait. *Which* chunk we drop matters:

        * dropping a non-keyframe leaves every later frame in that GOP with a
          missing reference, so the picture smears or blocks until the next IDR
          -- ugly, self-healing, survivable;
        * dropping a keyframe costs the entire following GOP (nothing decodes
          until the next IDR) and, if it is the first chunk of a segment, the
          parameter sets that ride with it -- which can make the whole file
          unplayable.

        So an arriving keyframe is allowed to evict already-queued chunks to buy
        itself a slot, and only a non-keyframe is dropped outright. Either way
        the file stays *muxable*: ffmpeg copies whatever NAL units reach it.
        """
        if self._stopped:
            self._note_drop(chunk)
            return
        try:
            self._queue.put_nowait(chunk)
            return
        except queue.Full:
            pass
        if chunk.keyframe:
            for _ in range(KEYFRAME_EVICTION_LIMIT):
                try:
                    victim = self._queue.get_nowait()
                except queue.Empty:
                    break
                self._note_drop(victim)
                try:
                    self._queue.put_nowait(chunk)
                    return
                except queue.Full:
                    continue
        self._note_drop(chunk)

    @property
    def current_segment_id(self) -> int | None:
        """Index id of the segment being written, so events can point at it.

        ``None`` before the first keyframe, after ``stop()``, and for the brief
        window in the middle of a rotation while the old ffmpeg finalises.
        """
        segment = self._segment
        return segment.id if segment is not None else None

    def status(self) -> dict[str, Any]:
        """Operational snapshot for ``GET /api/status``. Never raises."""
        segment = self._segment
        counters = self._counters
        thread = self._thread
        now = time.time()
        return {
            "running": thread is not None and thread.is_alive(),
            "directory": str(self._directory),
            "segment_seconds": self._segment_seconds,
            "started_at": self._started_at,
            "current_segment_id": segment.id if segment else None,
            "current_path": str(segment.path) if segment else None,
            "current_segment_age": round(now - segment.started_at, 3) if segment else None,
            "current_segment_bytes": segment.bytes_written if segment else 0,
            "ffmpeg_pid": segment.process.pid if segment else None,
            "segments_written": counters.segments_written,
            "chunks_written": counters.chunks_written,
            "bytes_written": counters.bytes_written,
            "dropped_chunks": counters.dropped_chunks,
            "dropped_keyframes": counters.dropped_keyframes,
            "skipped_awaiting_keyframe": counters.skipped_awaiting_keyframe,
            "ffmpeg_failures": counters.ffmpeg_failures,
            "queue_depth": self._queue.qsize(),
            "queue_capacity": self._queue.maxsize,
            "last_error": self._last_error,
        }

    # -- writer thread ----------------------------------------------------
    def _writer_loop(self) -> None:
        """Drain the queue into ffmpeg until stopped, then close cleanly."""
        drain_deadline: float | None = None
        while True:
            try:
                chunk = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue
            if self._stop_event.is_set():
                # Finish what is already queued so the last file is complete,
                # but do not let a producer that keeps pushing hold up shutdown.
                if drain_deadline is None:
                    drain_deadline = time.monotonic() + DRAIN_TIMEOUT
                elif time.monotonic() > drain_deadline:
                    log.warning("drain timeout; discarding %d queued chunks", self._queue.qsize())
                    break
            try:
                self._handle_chunk(chunk)
            except Exception as exc:  # noqa: BLE001 - the writer must survive
                log.exception("error handling encoded chunk")
                self._record_error(exc)
        try:
            self._close_segment(reason="stop")
        except Exception as exc:  # noqa: BLE001 - shutdown must not raise
            log.exception("failed to close the final segment")
            self._record_error(exc)

    def _handle_chunk(self, chunk: EncodedChunk) -> None:
        """Route one chunk: open, rotate or just write."""
        timestamp = chunk.timestamp or time.time()
        segment = self._segment
        if segment is None:
            segment = self._start_if_ready(chunk, timestamp)
            if segment is None:
                return
        elif chunk.keyframe and timestamp - segment.started_at >= self._segment_seconds:
            # The rotation point. This keyframe belongs to the *new* file: it is
            # the IDR that makes the new segment decodable from its first byte,
            # so the old ffmpeg is closed out before the chunk is written.
            self._close_segment(reason="rotate", ended_at=timestamp)
            segment = self._open_segment(timestamp)
            if segment is None:
                return
        if self._write_to(segment, chunk):
            return
        # ffmpeg died under us. A keyframe can safely open a fresh file right
        # now; anything else has to wait for the next IDR (at most one keyframe
        # interval) rather than start a segment nothing can decode.
        if chunk.keyframe:
            segment = self._open_segment(timestamp)
            if segment is not None:
                self._write_to(segment, chunk)

    def _start_if_ready(self, chunk: EncodedChunk, timestamp: float) -> _OpenSegment | None:
        """Open the first segment of a run, or after an ffmpeg failure.

        Held back until a keyframe arrives so the file starts with an IDR (and
        the parameter sets that ride with it).
        """
        if not chunk.keyframe:
            self._chunks_without_keyframe += 1
            if self._chunks_without_keyframe < MAX_CHUNKS_WITHOUT_KEYFRAME:
                with self._counters.lock:
                    self._counters.skipped_awaiting_keyframe += 1
                return None
            log.warning(
                "no keyframe after %d chunks; starting a segment mid-GOP",
                self._chunks_without_keyframe,
            )
        self._chunks_without_keyframe = 0
        return self._open_segment(timestamp)

    def _write_to(self, segment: _OpenSegment, chunk: EncodedChunk) -> bool:
        """Feed one access unit to ffmpeg. False means the process is gone."""
        process = segment.process
        stdin = process.stdin
        if stdin is None or process.poll() is not None:
            self._on_ffmpeg_failure(segment, f"ffmpeg exited with {process.returncode}")
            return False
        try:
            stdin.write(chunk.data)
            # Flushing per access unit keeps at most one frame of video sitting
            # in our own buffer, so a crash loses a frame rather than a second.
            stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            self._on_ffmpeg_failure(segment, f"write failed: {exc}")
            return False
        segment.bytes_written += len(chunk.data)
        segment.chunks_written += 1
        segment.last_timestamp = chunk.timestamp or time.time()
        with self._counters.lock:
            self._counters.chunks_written += 1
            self._counters.bytes_written += len(chunk.data)
        return True

    # -- segment plumbing -------------------------------------------------
    def _open_segment(self, started_at: float) -> _OpenSegment | None:
        """Spawn ffmpeg for a new file and register it in the index."""
        path = self._segment_path(started_at)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._record_error(exc)
            log.error("cannot create recording directory %s: %s", path.parent, exc)
            return None
        command = [
            self._ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "h264",
            # The elementary stream carries no timestamps of its own; stamp
            # packets with arrival time so the MP4 has a sane timeline.
            "-use_wallclock_as_timestamps",
            "1",
            "-i",
            "pipe:0",
            # Never re-encode: the Pi cannot spare the CPU, and the hardware
            # encoder already produced exactly the bitstream we want to store.
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            "-y",
            str(path),
        ]
        try:
            process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                close_fds=True,
            )
        except OSError as exc:
            self._record_error(exc)
            log.error("cannot start ffmpeg: %s", exc)
            return None
        lines: deque[str] = deque(maxlen=STDERR_TAIL_LINES)
        reader = threading.Thread(
            target=self._drain_stderr,
            args=(process, lines),
            name="pisentry-ffmpeg-stderr",
            daemon=True,
        )
        reader.start()
        try:
            segment_id = self.index.open_segment(
                self._camera_id,
                path,
                started_at=started_at,
                width=self._width,
                height=self._height,
            )
        except Exception as exc:  # noqa: BLE001 - a broken index must not kill capture
            self._record_error(exc)
            log.exception("failed to index new segment %s", path)
            self._terminate(process)
            return None
        segment = _OpenSegment(
            id=segment_id,
            path=path,
            started_at=started_at,
            process=process,
            stderr_lines=lines,
            stderr_thread=reader,
        )
        self._segment = segment
        log.info("segment %d opened: %s", segment_id, path)
        return segment

    def _close_segment(
        self, *, reason: str, ended_at: float | None = None
    ) -> None:
        """Close ffmpeg's stdin, wait for the file, then index size and end time."""
        segment = self._segment
        if segment is None:
            return
        self._segment = None
        if ended_at is None:
            ended_at = segment.last_timestamp or time.time()
        ended = ended_at
        process = segment.process
        if not segment.failed:
            # Closing stdin is what tells ffmpeg to flush and write the moov
            # atom. Until it exits the file on disk is not playable.
            stdin = process.stdin
            if stdin is not None and not stdin.closed:
                try:
                    stdin.flush()
                    stdin.close()
                except OSError:
                    pass
            returncode = self._terminate(process)
            if returncode not in (0, None):
                detail = " | ".join(segment.stderr_lines) or f"exit {returncode}"
                log.error("ffmpeg for segment %d exited %s: %s", segment.id, returncode, detail)
                self._record_error(RuntimeError(f"ffmpeg exit {returncode}: {detail}"))
        segment.stderr_thread.join(timeout=1.0)
        try:
            size = segment.path.stat().st_size
        except OSError:
            size = 0
        try:
            self.index.close_segment(segment.id, ended_at=ended, size_bytes=size)
        except Exception as exc:  # noqa: BLE001 - never lose the writer thread
            self._record_error(exc)
            log.exception("failed to close segment %d in the index", segment.id)
        with self._counters.lock:
            self._counters.segments_written += 1
        log.info(
            "segment %d closed (%s): %d bytes, %.1fs",
            segment.id,
            reason,
            size,
            ended - segment.started_at,
        )

    def _on_ffmpeg_failure(self, segment: _OpenSegment, detail: str) -> None:
        """Record a mid-segment ffmpeg death and close the partial file out.

        The bytes already muxed stay on disk and stay indexed: the file is very
        likely missing its moov atom and therefore unplayable, but retention
        needs to know about it to ever reclaim the space.
        """
        segment.failed = True
        tail = " | ".join(segment.stderr_lines)
        message = f"{detail}{': ' + tail if tail else ''}"
        log.error("ffmpeg died while writing segment %d: %s", segment.id, message)
        self._record_error(RuntimeError(message))
        with self._counters.lock:
            self._counters.ffmpeg_failures += 1
        process = segment.process
        stdin = process.stdin
        if stdin is not None and not stdin.closed:
            try:
                stdin.close()
            except OSError:
                pass
        self._terminate(process)
        self._close_segment(reason="ffmpeg-failure")

    def _terminate(self, process: subprocess.Popen[bytes]) -> int | None:
        """Wait for exit, escalating to TERM then KILL. Always bounded."""
        try:
            return process.wait(timeout=FFMPEG_EXIT_TIMEOUT)
        except subprocess.TimeoutExpired:
            log.warning("ffmpeg pid %d did not exit; terminating", process.pid)
        process.terminate()
        try:
            return process.wait(timeout=FFMPEG_SIGNAL_TIMEOUT)
        except subprocess.TimeoutExpired:
            log.warning("ffmpeg pid %d ignored SIGTERM; killing", process.pid)
        process.kill()
        try:
            return process.wait(timeout=FFMPEG_SIGNAL_TIMEOUT)
        except subprocess.TimeoutExpired:  # pragma: no cover - defensive
            return None

    @staticmethod
    def _drain_stderr(process: subprocess.Popen[bytes], sink: deque[str]) -> None:
        """Keep ffmpeg's stderr pipe empty.

        Without this the pipe's buffer fills, ffmpeg blocks writing to it, stops
        reading our stdin, and the writer thread blocks on its next write --
        both processes stuck on each other. The reader thread makes that
        impossible and gives us the error text for free.
        """
        stream = process.stderr
        if stream is None:  # pragma: no cover - stderr is always a pipe here
            return
        try:
            for raw in stream:
                line = raw.decode("utf-8", "replace").strip()
                if line:
                    sink.append(line)
                    log.debug("ffmpeg: %s", line)
        except (OSError, ValueError):  # pragma: no cover - closed under us
            pass
        finally:
            try:
                stream.close()
            except OSError:  # pragma: no cover - defensive
                pass

    def _segment_path(self, started_at: float) -> Path:
        """``<dir>/YYYY-MM-DD/<camera>_YYYYmmdd-HHMMSS.mp4``.

        Date-sharded so a day's footage is easy to find, browse and delete, and
        lexically sortable so ``ls`` is chronological. A suffix is appended in
        the (test-only, realistically) case of two segments in the same second,
        because the index requires a unique path.
        """
        moment = datetime.fromtimestamp(started_at)
        day_dir = self._directory / moment.strftime("%Y-%m-%d")
        stem = f"{self._camera_id}_{moment.strftime('%Y%m%d-%H%M%S')}"
        path = day_dir / f"{stem}.mp4"
        counter = 1
        while path.exists():
            path = day_dir / f"{stem}-{counter}.mp4"
            counter += 1
        return path

    def _kill_orphan(self) -> None:
        """Last resort when the writer thread is wedged: kill its ffmpeg."""
        segment = self._segment
        if segment is None:
            return
        try:
            segment.process.kill()
        except OSError:  # pragma: no cover - already gone
            pass

    def _note_drop(self, chunk: EncodedChunk) -> None:
        with self._counters.lock:
            self._counters.dropped_chunks += 1
            if chunk.keyframe:
                self._counters.dropped_keyframes += 1

    def _record_error(self, exc: BaseException | str) -> None:
        self._last_error = str(exc)
