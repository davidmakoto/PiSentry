"""Alert channels and the dispatcher that feeds them.

Alerting is the last thing in the chain and the least important: a missed SMS
costs the user a notification, a blocked capture thread costs them the footage.
So the dispatcher owns a thread of its own, accepts events through a bounded
queue, and swallows every channel failure into the ``alerts`` table.

Why record suppressed attempts at all? Because "why didn't I get a text?" is the
question this feature generates, and an ``alerts`` row saying ``suppressed:
outside active hours`` answers it without a log dive.
"""

from __future__ import annotations

import abc
import logging
import queue
import socket
import threading
import time
from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.config import Config
    from pisentry.recording.index import Event, Index

log = logging.getLogger(__name__)

#: Alert statuses written to ``alerts.status``. Anything the UI shows comes from
#: this set, so keep it small and stable.
STATUS_SENT = "sent"
STATUS_FAILED = "failed"
STATUS_SUPPRESSED = "suppressed"

#: Pending alerts held before new ones are dropped. Alerts are rate limited to
#: one every few minutes anyway; a deep queue would only deliver stale news.
DEFAULT_QUEUE_SIZE = 32

_JOIN_TIMEOUT_SECONDS = 10.0


class AlertChannel(abc.ABC):
    """One way of telling a human that something happened.

    Subclasses carry their own filtering policy because the policy lives in each
    channel's config block (``alerts.twilio.alert_on`` and friends) -- a future
    e-mail or webhook channel gets its own independent window and rate limit.
    """

    #: Stable identifier; used as the ``alerts.channel`` value and in the rate
    #: limit lookup, so changing it resets that channel's history.
    name: str = "channel"

    def __init__(
        self,
        *,
        alert_on: Sequence[str] | None = None,
        min_interval_seconds: float = 0.0,
        active_hours: tuple[int, int] | None = None,
    ) -> None:
        self.alert_on = tuple(alert_on) if alert_on is not None else None
        self.min_interval_seconds = float(min_interval_seconds)
        self.active_hours = active_hours

    @property
    @abc.abstractmethod
    def available(self) -> bool:
        """False when the channel cannot possibly deliver (missing deps/creds)."""

    @abc.abstractmethod
    def send(self, event: Event, message: str) -> str | None:
        """Deliver ``message``. Return a short detail string for the audit row.

        May raise: the dispatcher turns an exception into a ``failed`` row.
        """

    def close(self) -> None:
        """Release any resources. Default is a no-op for stateless channels."""
        return None

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "available": self.available,
            "alert_on": list(self.alert_on) if self.alert_on is not None else None,
            "min_interval_seconds": self.min_interval_seconds,
            "active_hours": list(self.active_hours) if self.active_hours else None,
        }


def within_active_hours(window: tuple[int, int] | None, when: float) -> bool:
    """Is ``when`` (epoch seconds) inside the local-time hour window?

    ``None`` means "always". A window whose start is greater than its end wraps
    midnight -- ``(22, 7)`` is 22:00 through 06:59, which is the whole point of
    the setting for an overnight camera. A window with start == end is treated
    as "always" rather than "never", because an empty window is far more likely
    to be a typo than an intent to disable alerts.
    """
    if window is None:
        return True
    start, end = int(window[0]) % 24, int(window[1]) % 24
    if start == end:
        return True
    hour = datetime.fromtimestamp(when).hour
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def format_message(event: Event, *, site_name: str, base_url: str | None) -> str:
    """One SMS-sized line: what, when, and where to look.

    Kept under 160 characters so a single SMS segment covers it.
    """
    what = "Person" if event.type == "human" else "Motion"
    if event.label and event.type == "human":
        what = event.label.capitalize()
    when = time.strftime("%H:%M:%S %a %d %b", time.localtime(event.started_at))
    text = f"{site_name}: {what} detected at {when}."
    if base_url:
        text += f" {base_url}/events/{event.id}"
    return text


class AlertDispatcher:
    """Filters events, then delivers them on a worker thread.

    A dispatcher with no usable channels is deliberately inert: ``dispatch``
    returns immediately and nothing is written. That is the default build --
    Twilio is off unless the user turns it on.
    """

    def __init__(
        self,
        index: Index,
        channels: Sequence[AlertChannel] = (),
        *,
        base_url: str | None = None,
        site_name: str = "PiSentry",
        queue_size: int = DEFAULT_QUEUE_SIZE,
    ) -> None:
        self.index = index
        self.channels: list[AlertChannel] = [c for c in channels if c.available]
        self.base_url = base_url
        self.site_name = site_name
        self._queue: queue.Queue[Event] = queue.Queue(maxsize=max(1, queue_size))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._busy = False
        self._sent = 0
        self._failed = 0
        self._suppressed = 0
        self._dropped = 0

        skipped = [c.name for c in channels if not c.available]
        if skipped:
            log.warning("alert channels unavailable, ignoring: %s", ", ".join(skipped))

    # -- construction -----------------------------------------------------
    @classmethod
    def from_config(cls, config: Config, index: Index) -> AlertDispatcher:
        """Build the dispatcher described by ``config``.

        Constructing a channel never raises -- an unusable one reports
        ``available = False`` and is dropped here -- so the app always gets a
        dispatcher, even a do-nothing one.
        """
        channels: list[AlertChannel] = []
        twilio_config = config.alerts.twilio
        if twilio_config.enabled:
            from pisentry.alerts.twilio_alerts import TwilioChannel

            channels.append(TwilioChannel(twilio_config))
        return cls(
            index,
            channels,
            base_url=lan_base_url(config),
            site_name=config.web.site_name,
        )

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        """Start the delivery thread. Idempotent; a no-op with no channels."""
        if not self.channels:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        thread = threading.Thread(target=self._run, name="pisentry-alerts", daemon=True)
        self._thread = thread
        thread.start()

    def stop(self) -> None:
        """Stop the delivery thread and close channels. Idempotent."""
        thread = self._thread
        self._stop.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=_JOIN_TIMEOUT_SECONDS)
        self._thread = None
        for channel in self.channels:
            try:
                channel.close()
            except Exception:  # noqa: BLE001 - shutdown must not raise
                log.exception("error closing alert channel %s", channel.name)

    # -- producer side ----------------------------------------------------
    def dispatch(self, event: Event) -> None:
        """Queue an event for delivery. Never blocks, never raises.

        Called from the analysis thread, which has frames waiting behind it.
        """
        if not self.channels:
            return
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            self._dropped += 1
            log.warning("alert queue full, dropping event %s", event.id)
            return
        if self._thread is None or not self._thread.is_alive():
            # Started lazily so a dispatcher that is never used costs no thread.
            self.start()

    # -- consumer side ----------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                event = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            self._busy = True
            try:
                self.deliver(event)
            except Exception:  # noqa: BLE001 - one bad event never kills the loop
                log.exception("alert delivery failed for event %s", getattr(event, "id", None))
            finally:
                self._busy = False
                self._queue.task_done()

    def deliver(self, event: Event) -> None:
        """Evaluate every channel for ``event`` and record what happened.

        Synchronous and public so tests (and a future "send test alert" button)
        can exercise the filtering without going through the thread.
        """
        now = time.time()
        for channel in self.channels:
            reason = self._suppression_reason(channel, event, now)
            if reason is not None:
                self._suppressed += 1
                self._record(event, channel.name, STATUS_SUPPRESSED, reason)
                continue
            message = format_message(event, site_name=self.site_name, base_url=self.base_url)
            try:
                detail = channel.send(event, message)
            except Exception as exc:  # noqa: BLE001 - channels are third-party code
                self._failed += 1
                log.warning("alert channel %s failed: %s", channel.name, exc)
                self._record(event, channel.name, STATUS_FAILED, f"{type(exc).__name__}: {exc}")
                continue
            self._sent += 1
            self._record(event, channel.name, STATUS_SENT, detail)

    def _suppression_reason(
        self, channel: AlertChannel, event: Event, now: float
    ) -> str | None:
        """Return why this event must not be sent, or ``None`` to send it."""
        if channel.alert_on is not None and event.type not in channel.alert_on:
            return f"event type {event.type!r} not in alert_on"
        if not within_active_hours(channel.active_hours, now):
            start, end = channel.active_hours  # type: ignore[misc] - not None here
            return f"outside active hours {start:02d}:00-{end:02d}:00"
        if channel.min_interval_seconds > 0:
            last = self._last_alert_time(channel.name)
            if last is not None and now - last < channel.min_interval_seconds:
                wait = channel.min_interval_seconds - (now - last)
                return f"rate limited, {wait:.0f}s until next alert"
        return None

    def _last_alert_time(self, channel_name: str) -> float | None:
        try:
            return self.index.last_alert_time(channel_name)
        except Exception:  # noqa: BLE001 - a DB error must not block alerting
            log.exception("could not read last alert time for %s", channel_name)
            return None

    def _record(self, event: Event, channel: str, status: str, detail: str | None) -> None:
        """Append the audit row. Failing to audit must not fail the alert."""
        try:
            self.index.record_alert(event.id, channel, status, detail)
        except Exception:  # noqa: BLE001
            log.exception("could not record %s alert for event %s", status, event.id)

    # -- introspection ----------------------------------------------------
    def flush(self, timeout: float = 5.0) -> bool:
        """Block until every queued alert has been delivered.

        Checking ``empty() and not _busy`` would be racy: the worker pops an
        event and only then sets ``_busy``, so in that window the queue looks
        empty while an alert is still undelivered. ``unfinished_tasks`` is
        decremented by ``task_done()`` *after* delivery, so it cannot reach zero
        early. For tests and shutdown, never the Pi's hot path.
        """
        deadline = time.monotonic() + timeout
        while True:
            with self._queue.mutex:
                if self._queue.unfinished_tasks == 0:
                    return True
            if time.monotonic() >= deadline:
                with self._queue.mutex:
                    return self._queue.unfinished_tasks == 0
            time.sleep(0.005)

    def status(self) -> dict[str, Any]:
        """Health snapshot for ``GET /api/status``. Must never raise."""
        thread = self._thread
        return {
            "running": bool(thread is not None and thread.is_alive()),
            "enabled": bool(self.channels),
            "base_url": self.base_url,
            "queued": self._queue.qsize(),
            "sent": self._sent,
            "failed": self._failed,
            "suppressed": self._suppressed,
            "dropped": self._dropped,
            "channels": [channel.status() for channel in self.channels],
        }


def lan_base_url(config: Config) -> str:
    """Best guess at the URL a phone on the LAN should open.

    ``web.host`` is usually ``0.0.0.0``, which is useless in a text message, so
    the machine's primary LAN address is substituted. This is a guess by
    construction (multi-homed hosts, VPNs) and only ever ends up in an SMS.
    """
    host = str(config.web.host)
    if host in ("0.0.0.0", "::", "*", ""):
        host = _primary_lan_address() or socket.gethostname()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{config.web.port}"


def _primary_lan_address() -> str | None:
    """Which local address would be used to reach the LAN.

    Connecting a UDP socket sends no packets -- it only asks the kernel to pick
    a source address for that route -- so this is safe with no network at all.
    The destination is TEST-NET-1, which is guaranteed never to be a real host.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.settimeout(0.2)
        sock.connect(("192.0.2.1", 9))
        return str(sock.getsockname()[0])
    except OSError:
        return None
    finally:
        sock.close()
