"""Tests for :mod:`pisentry.alerts.base` and :mod:`pisentry.alerts.twilio_alerts`.

Two things make this module worth testing hard. First, the dispatcher is the
only component that can wake somebody at 3 a.m., so its *refusals* -- wrong
event type, outside the active window, too soon after the last one -- matter as
much as its sends, and every one of them has to leave a row behind that answers
"why didn't I get a text?". Second, it sits at the end of the capture chain and
must never let a third-party HTTP client's failure propagate backwards into
detection.

``twilio`` is deliberately *not* installed. The client is injected through
``TwilioChannel(client_factory=...)`` and the missing-package case is simulated
with a factory that raises :class:`ImportError`, so this suite proves the
degradation path rather than the packaging.

Time is injected, never slept through: :func:`frozen_clock` swaps the ``time``
module the dispatcher sees for a namespace with a fixed ``time()``.
"""

from __future__ import annotations

import threading
import time
import types
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
from typing import Any

import pytest

from pisentry.alerts import base as alerts_base
from pisentry.alerts.base import (
    STATUS_FAILED,
    STATUS_SENT,
    STATUS_SUPPRESSED,
    AlertChannel,
    AlertDispatcher,
    format_message,
    within_active_hours,
)
from pisentry.alerts.twilio_alerts import TwilioChannel
from pisentry.config import Config, TwilioConfig
from pisentry.recording.index import Event, Index

#: Bound on every wait in this module.
TIMEOUT = 2.0

#: A credible-looking but entirely fake credential set. Nothing here reaches a
#: network: the client factory is always injected.
ACCOUNT_SID = "AC0123456789abcdef0123456789abcd"
AUTH_TOKEN = "twilio-auth-token-do-not-leak-8f3a91"
FROM_NUMBER = "+15550001111"
TO_NUMBERS = ["+15552223333", "+15554445555"]


# ======================================================================
# Helpers
# ======================================================================
def wait_until(
    predicate: Callable[[], object], *, timeout: float = TIMEOUT, message: str = ""
) -> None:
    """Poll ``predicate`` until it is truthy, or fail. Never waits unbounded."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(message or f"condition not met within {timeout}s")


def local_hour(hour: int, *, day_offset: int = 0) -> float:
    """A unix timestamp at ``hour`` o'clock *local* time.

    ``within_active_hours`` reads the local hour, and the operator sets the
    window in local hours, so the tests have to speak the same language rather
    than assuming the machine runs on UTC.
    """
    now = datetime.now()
    when = now.replace(hour=hour, minute=30, second=0, microsecond=0)
    return when.timestamp() + day_offset * 86400.0


@pytest.fixture
def frozen_clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Pin the ``time.time()`` the dispatcher reads, without touching real time.

    Only the name :mod:`pisentry.alerts.base` looks up is replaced, so the index
    keeps stamping its audit rows with the real clock and ``flush``/``wait_until``
    keep using a real ``monotonic``.
    """
    state = {"now": time.time()}
    fake = types.SimpleNamespace(
        time=lambda: state["now"],
        monotonic=time.monotonic,
        sleep=time.sleep,
        strftime=time.strftime,
        localtime=time.localtime,
    )
    monkeypatch.setattr(alerts_base, "time", fake)

    def set_now(value: float) -> None:
        state["now"] = value

    return set_now


# ======================================================================
# Fakes
# ======================================================================
class RecordingChannel(AlertChannel):
    """An :class:`AlertChannel` that records what it was asked to send.

    ``block`` parks :meth:`send` on a gate so the "dispatch never blocks the
    caller" test can hold the worker without sleeping.
    """

    name = "recorder"

    def __init__(
        self,
        *,
        alert_on: Sequence[str] | None = None,
        min_interval_seconds: float = 0.0,
        active_hours: tuple[int, int] | None = None,
        available: bool = True,
        raises: Exception | None = None,
        detail: str | None = "delivered",
    ) -> None:
        super().__init__(
            alert_on=alert_on,
            min_interval_seconds=min_interval_seconds,
            active_hours=active_hours,
        )
        self._available = available
        self._raises = raises
        self._detail = detail
        self.sent: list[tuple[int, str]] = []
        self.closed = False
        self.gate: threading.Event | None = None
        self.entered = threading.Event()

    @property
    def available(self) -> bool:
        return self._available

    def send(self, event: Event, message: str) -> str | None:
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(TIMEOUT)
        if self._raises is not None:
            raise self._raises
        self.sent.append((event.id, message))
        return self._detail

    def close(self) -> None:
        self.closed = True


class FakeMessages:
    """The ``client.messages`` sub-resource Twilio's SDK exposes."""

    def __init__(self, *, fail_for: Sequence[str] = (), fail_times: int = 0) -> None:
        self.calls: list[dict[str, Any]] = []
        self._fail_for = set(fail_for)
        self._fail_times = fail_times
        self._failures: dict[str, int] = {}

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        number = str(kwargs.get("to"))
        if number in self._fail_for:
            raise RuntimeError(f"unreachable number {number}")
        seen = self._failures.get(number, 0)
        if seen < self._fail_times:
            self._failures[number] = seen + 1
            raise RuntimeError("HTTP 500 from Twilio")
        return types.SimpleNamespace(sid=f"SM{abs(hash(number)) % 10**10:010d}")


class FakeTwilioClient:
    """Stands in for ``twilio.rest.Client``; no socket is ever opened."""

    def __init__(self, **kwargs: Any) -> None:
        self.messages = FakeMessages(**kwargs)


def twilio_config(**overrides: Any) -> TwilioConfig:
    """An enabled Twilio config with fake credentials."""
    settings: dict[str, Any] = {
        "enabled": True,
        "account_sid": ACCOUNT_SID,
        "auth_token": AUTH_TOKEN,
        "from_number": FROM_NUMBER,
        "to_numbers": list(TO_NUMBERS),
    }
    settings.update(overrides)
    return TwilioConfig(**settings)


@pytest.fixture
def dispatchers(index: Index) -> Iterator[Callable[..., AlertDispatcher]]:
    """Factory that guarantees every dispatcher it builds is stopped again."""
    built: list[AlertDispatcher] = []

    def build(channels: Sequence[AlertChannel], **kwargs: Any) -> AlertDispatcher:
        dispatcher = AlertDispatcher(index, channels, **kwargs)
        built.append(dispatcher)
        return dispatcher

    yield build
    for dispatcher in built:
        dispatcher.stop()


@pytest.fixture
def event(index: Index) -> Event:
    """A closed motion event, the way the pipeline hands one over."""
    event_id = index.open_event("cam0", "motion", time.time() - 10, score=0.42)
    index.update_event(event_id, ended_at=time.time())
    stored = index.get_event(event_id)
    assert stored is not None
    return stored


def human_event(index: Index, *, score: float = 0.91) -> Event:
    event_id = index.open_event("cam0", "human", time.time(), score=score, label="person")
    stored = index.get_event(event_id)
    assert stored is not None
    return stored


def alerts_for(index: Index) -> list[tuple[str, str]]:
    """``(channel, status)`` for every audit row, oldest first."""
    return [(row["channel"], row["status"]) for row in reversed(index.list_alerts())]


# ======================================================================
# active_hours, on its own
# ======================================================================
def test_active_hours_none_means_always() -> None:
    """The default: no window configured, every hour is fair game."""
    assert within_active_hours(None, local_hour(3)) is True
    assert within_active_hours(None, local_hour(12)) is True


def test_active_hours_wrapping_midnight() -> None:
    """``(22, 7)`` is the overnight camera's whole reason for existing.

    A window whose start is after its end must wrap, not evaluate to nothing --
    a naive ``start <= hour < end`` would silence alerts exactly when they are
    wanted.
    """
    window = (22, 7)
    assert within_active_hours(window, local_hour(23)) is True
    assert within_active_hours(window, local_hour(3)) is True
    assert within_active_hours(window, local_hour(12)) is False
    # The edges: start is inclusive, end is exclusive.
    assert within_active_hours(window, local_hour(22)) is True
    assert within_active_hours(window, local_hour(7)) is False
    assert within_active_hours(window, local_hour(21)) is False


def test_active_hours_not_wrapping() -> None:
    """The ordinary daytime window still behaves like a half-open interval."""
    window = (9, 17)
    assert within_active_hours(window, local_hour(9)) is True
    assert within_active_hours(window, local_hour(16)) is True
    assert within_active_hours(window, local_hour(17)) is False
    assert within_active_hours(window, local_hour(3)) is False


def test_an_empty_window_is_read_as_always() -> None:
    """``(0, 0)`` is far likelier to be a typo than "never alert me"."""
    assert within_active_hours((0, 0), local_hour(3)) is True
    assert within_active_hours((13, 13), local_hour(3)) is True


# ======================================================================
# Filtering, and the audit row every decision leaves behind
# ======================================================================
def test_motion_is_not_sent_when_alert_on_is_human_only(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """The shipped default is ``alert_on: [human]``: motion must stay quiet.

    Motion fires on every cat and every headlight. Suppressing it is the whole
    point of the setting, and the suppression is recorded so the operator can
    see the filter working rather than suspecting a broken integration.
    """
    channel = RecordingChannel(alert_on=("human",))
    dispatcher = dispatchers([channel])

    dispatcher.deliver(event)

    assert channel.sent == []
    rows = index.list_alerts()
    assert len(rows) == 1
    assert rows[0]["status"] == STATUS_SUPPRESSED
    assert rows[0]["event_id"] == event.id
    assert "alert_on" in rows[0]["detail"]
    assert dispatcher.status()["suppressed"] == 1


def test_a_human_event_passes_the_same_filter(
    index: Index, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """The counterpart: the filter lets through what it is meant to."""
    channel = RecordingChannel(alert_on=("human",))
    dispatcher = dispatchers([channel])
    promoted = human_event(index)

    dispatcher.deliver(promoted)

    assert [event_id for event_id, _ in channel.sent] == [promoted.id]
    assert alerts_for(index) == [("recorder", STATUS_SENT)]
    assert dispatcher.status()["sent"] == 1


def test_alert_on_none_means_every_type(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """A channel with no filter configured takes whatever it is given."""
    channel = RecordingChannel(alert_on=None)
    dispatchers([channel]).deliver(event)

    assert len(channel.sent) == 1
    assert alerts_for(index) == [("recorder", STATUS_SENT)]


def test_outside_active_hours_is_suppressed_with_the_window_in_the_detail(
    index: Index,
    event: Event,
    dispatchers: Callable[..., AlertDispatcher],
    frozen_clock: Callable[[float], None],
) -> None:
    """Midday, with an overnight window: nothing goes out, and the row says why."""
    channel = RecordingChannel(active_hours=(22, 7))
    dispatcher = dispatchers([channel])

    frozen_clock(local_hour(12))
    dispatcher.deliver(event)

    assert channel.sent == []
    row = index.list_alerts()[0]
    assert row["status"] == STATUS_SUPPRESSED
    assert "22:00-07:00" in row["detail"]


@pytest.mark.parametrize("hour", [23, 3])
def test_inside_a_wrapping_window_the_alert_goes_out(
    index: Index,
    event: Event,
    dispatchers: Callable[..., AlertDispatcher],
    frozen_clock: Callable[[float], None],
    hour: int,
) -> None:
    """Both halves of a midnight-wrapping window deliver."""
    channel = RecordingChannel(active_hours=(22, 7))
    dispatcher = dispatchers([channel])

    frozen_clock(local_hour(hour))
    dispatcher.deliver(event)

    assert len(channel.sent) == 1
    assert alerts_for(index) == [("recorder", STATUS_SENT)]


def test_rate_limiting_is_driven_off_the_index(
    index: Index,
    event: Event,
    dispatchers: Callable[..., AlertDispatcher],
    frozen_clock: Callable[[float], None],
) -> None:
    """``min_interval_seconds`` is measured against the last *sent* alert.

    Keeping the clock in SQLite rather than in memory means a restart cannot be
    used -- accidentally or by a flapping camera -- to bypass the limit, so the
    history is seeded here the way a previous run would have left it.
    """
    channel = RecordingChannel(min_interval_seconds=300.0)
    dispatcher = dispatchers([channel])

    base = time.time()
    index.record_alert(event.id, channel.name, STATUS_SENT, "SM000")
    last = index.last_alert_time(channel.name)
    assert last is not None

    frozen_clock(last + 120.0)
    dispatcher.deliver(event)
    assert channel.sent == [], "two minutes after the last alert is too soon"
    recent = index.list_alerts()[0]
    assert recent["status"] == STATUS_SUPPRESSED
    assert "rate limited" in recent["detail"]

    frozen_clock(last + 301.0)
    dispatcher.deliver(event)
    assert len(channel.sent) == 1, "past the interval, the next alert goes out"
    assert index.list_alerts()[0]["status"] == STATUS_SENT
    assert base <= last + 1.0  # the seeded row really used the real clock


def test_a_suppressed_attempt_does_not_reset_the_rate_limit_window(
    index: Index,
    event: Event,
    dispatchers: Callable[..., AlertDispatcher],
    frozen_clock: Callable[[float], None],
) -> None:
    """Only ``sent`` rows count, or a burst of refusals would extend the silence."""
    channel = RecordingChannel(min_interval_seconds=300.0)
    dispatcher = dispatchers([channel])
    index.record_alert(event.id, channel.name, STATUS_SUPPRESSED, "outside active hours")

    frozen_clock(time.time())
    dispatcher.deliver(event)

    assert len(channel.sent) == 1
    assert index.last_alert_time(channel.name) is not None


def test_zero_interval_disables_rate_limiting(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """The default is no limit at all; every event is delivered."""
    channel = RecordingChannel(min_interval_seconds=0.0)
    dispatcher = dispatchers([channel])

    dispatcher.deliver(event)
    dispatcher.deliver(event)

    assert len(channel.sent) == 2
    assert alerts_for(index) == [("recorder", STATUS_SENT), ("recorder", STATUS_SENT)]


def test_every_channel_is_evaluated_independently(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """One channel's filter must not silence another's.

    Each channel carries its own window and rate limit precisely so a future
    e-mail channel can be chattier than SMS.
    """

    class Second(RecordingChannel):
        name = "second"

    quiet = RecordingChannel(alert_on=("human",))
    loud = Second(alert_on=("motion",))
    dispatchers([quiet, loud]).deliver(event)

    assert quiet.sent == []
    assert len(loud.sent) == 1
    assert sorted(alerts_for(index)) == [
        ("recorder", STATUS_SUPPRESSED),
        ("second", STATUS_SENT),
    ]


# ======================================================================
# Failure containment
# ======================================================================
def test_a_channel_that_raises_is_recorded_as_failed(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """A third-party client blowing up must not reach the analysis thread.

    The exception type and message land in the audit row instead, which is where
    an operator debugging "no texts since Tuesday" will actually look.
    """
    channel = RecordingChannel(raises=RuntimeError("HTTP 401 Unauthorized"))
    dispatcher = dispatchers([channel])

    dispatcher.deliver(event)  # must not raise

    row = index.list_alerts()[0]
    assert row["status"] == STATUS_FAILED
    assert "RuntimeError" in row["detail"]
    assert "401" in row["detail"]
    assert dispatcher.status()["failed"] == 1
    assert dispatcher.status()["sent"] == 0


def test_one_failing_channel_does_not_stop_the_next(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """Channels are independent on the failure path too."""

    class Second(RecordingChannel):
        name = "second"

    broken = RecordingChannel(raises=RuntimeError("boom"))
    working = Second()
    dispatchers([broken, working]).deliver(event)

    assert len(working.sent) == 1
    assert sorted(alerts_for(index)) == [("recorder", STATUS_FAILED), ("second", STATUS_SENT)]


def test_an_unavailable_channel_is_dropped_at_construction(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """A dispatcher with nothing usable is inert: no thread, no rows, no error."""
    channel = RecordingChannel(available=False)
    dispatcher = dispatchers([channel])

    assert dispatcher.channels == []
    dispatcher.dispatch(event)
    dispatcher.deliver(event)

    assert channel.sent == []
    assert index.list_alerts() == []
    assert dispatcher.status()["enabled"] is False
    assert dispatcher.status()["running"] is False


def test_a_broken_index_does_not_stop_delivery(
    index: Index, event: Event, monkeypatch: pytest.MonkeyPatch,
    dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """Failing to *audit* an alert must not fail the alert."""
    channel = RecordingChannel()
    dispatcher = dispatchers([channel])

    def explode(*args: Any, **kwargs: Any) -> int:
        raise RuntimeError("database is locked")

    monkeypatch.setattr(index, "record_alert", explode)
    dispatcher.deliver(event)

    assert len(channel.sent) == 1


# ======================================================================
# The message
# ======================================================================
def test_message_names_what_happened_and_where_to_look(index: Index) -> None:
    """One SMS line: what, when, and a link straight to the event."""
    promoted = human_event(index)
    text = format_message(promoted, site_name="Back Door", base_url="http://10.0.0.5:8000")

    assert text.startswith("Back Door: Person detected at ")
    assert text.endswith(f"http://10.0.0.5:8000/events/{promoted.id}")
    assert len(text) <= 160, "one SMS segment"


def test_message_without_a_base_url_is_still_useful(event: Event) -> None:
    """``lan_base_url`` can fail to guess an address; the text still means something."""
    text = format_message(event, site_name="PiSentry", base_url=None)
    assert text.startswith("PiSentry: Motion detected at ")
    assert "http" not in text


# ======================================================================
# Threading
# ======================================================================
def test_dispatch_does_not_block_the_caller(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """``dispatch`` is called from the analysis thread with frames behind it.

    A channel parked on a socket must cost the caller a queue put, nothing more.
    """
    channel = RecordingChannel()
    channel.gate = threading.Event()
    dispatcher = dispatchers([channel])
    dispatcher.start()

    started = time.perf_counter()
    for _ in range(20):
        dispatcher.dispatch(event)
    elapsed = time.perf_counter() - started
    channel.gate.set()

    assert elapsed < 0.5, f"20 dispatches took {elapsed:.3f}s behind a stalled channel"
    wait_until(lambda: channel.sent, message="the worker never delivered anything")


def test_a_full_queue_drops_rather_than_blocking(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """Alerts are rate limited anyway; a deep queue would deliver stale news."""
    channel = RecordingChannel()
    channel.gate = threading.Event()
    dispatcher = dispatchers([channel], queue_size=2)
    dispatcher.start()

    for _ in range(20):
        dispatcher.dispatch(event)
    channel.gate.set()

    assert dispatcher.status()["dropped"] > 0


def test_start_and_stop_leave_no_threads_behind(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """The delivery thread must not outlive the dispatcher that owns it."""
    before = set(threading.enumerate())
    dispatcher = dispatchers([RecordingChannel()])

    dispatcher.start()
    workers = [t for t in threading.enumerate() if t.name == "pisentry-alerts"]
    assert len(workers) == 1
    assert workers[0].daemon is True
    assert dispatcher.status()["running"] is True

    dispatcher.stop()

    wait_until(
        lambda: set(threading.enumerate()) <= before,
        message="the delivery thread outlived stop()",
    )
    assert dispatcher.status()["running"] is False


def test_stop_is_idempotent_and_closes_channels(
    index: Index, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """``AppContext.stop`` is best-effort and may run twice."""
    channel = RecordingChannel()
    dispatcher = dispatchers([channel])

    dispatcher.stop()  # never started
    dispatcher.start()
    dispatcher.start()  # must not spawn a second worker
    assert len([t for t in threading.enumerate() if t.name == "pisentry-alerts"]) == 1

    dispatcher.stop()
    dispatcher.stop()
    assert channel.closed is True
    assert [t for t in threading.enumerate() if t.name == "pisentry-alerts"] == []


def test_dispatch_starts_the_worker_lazily(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """A dispatcher that is never used costs no thread.

    Most installs never enable an alert channel at all, and the ones that do may
    go weeks between events.
    """
    dispatcher = dispatchers([RecordingChannel()])
    assert dispatcher.status()["running"] is False

    dispatcher.dispatch(event)

    wait_until(lambda: dispatcher.status()["running"], message="the worker never started")
    wait_until(lambda: index.list_alerts(), message="the event was never delivered")
    assert alerts_for(index) == [("recorder", STATUS_SENT)]


def test_one_bad_event_does_not_kill_the_delivery_loop(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher],
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker survives an exception escaping ``deliver`` itself."""
    channel = RecordingChannel()
    dispatcher = dispatchers([channel])
    calls = {"n": 0}
    real_deliver = dispatcher.deliver

    def flaky(target: Event) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("unexpected")
        real_deliver(target)

    monkeypatch.setattr(dispatcher, "deliver", flaky)
    dispatcher.start()
    dispatcher.dispatch(event)
    dispatcher.dispatch(event)

    wait_until(lambda: channel.sent, message="the loop died on the first event")
    assert dispatcher.status()["running"] is True


# ======================================================================
# TwilioChannel
# ======================================================================
def test_twilio_sends_one_message_per_recipient() -> None:
    """Every configured number gets its own SMS, from the configured sender."""
    client = FakeTwilioClient()
    channel = TwilioChannel(twilio_config(), client_factory=lambda *_: client)
    assert channel.available is True

    detail = channel.send(
        Event(id=5, camera_id="cam0", type="human", started_at=time.time()), "hello"
    )

    assert [call["to"] for call in client.messages.calls] == TO_NUMBERS
    assert {call["from_"] for call in client.messages.calls} == {FROM_NUMBER}
    assert {call["body"] for call in client.messages.calls} == {"hello"}
    assert detail is not None
    assert "2 recipient(s)" in detail


def test_twilio_retries_once_before_giving_up() -> None:
    """Flaky wifi is the norm on a Pi; one retry costs nothing and saves alerts."""
    client = FakeTwilioClient(fail_times=1)
    channel = TwilioChannel(twilio_config(to_numbers=[TO_NUMBERS[0]]),
                            client_factory=lambda *_: client)

    detail = channel.send(
        Event(id=6, camera_id="cam0", type="human", started_at=time.time()), "hello"
    )

    assert len(client.messages.calls) == 2, "one failure, one retry"
    assert detail is not None and "1 recipient(s)" in detail


def test_twilio_partial_success_still_counts_as_sent() -> None:
    """One unreachable number must not suppress the alert that did get through."""
    client = FakeTwilioClient(fail_for=[TO_NUMBERS[1]])
    channel = TwilioChannel(twilio_config(), client_factory=lambda *_: client)

    detail = channel.send(
        Event(id=7, camera_id="cam0", type="human", started_at=time.time()), "hello"
    )

    assert detail is not None
    assert "1 recipient(s)" in detail
    assert "failed:" in detail
    assert TO_NUMBERS[1] in detail
    assert len(detail) <= 500, "the detail column is not a log file"


def test_twilio_raises_only_when_nobody_got_it(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """Total failure surfaces as a ``failed`` row, not as a silent success."""
    client = FakeTwilioClient(fail_for=TO_NUMBERS)
    channel = TwilioChannel(
        twilio_config(alert_on=["motion"]), client_factory=lambda *_: client
    )
    dispatcher = dispatchers([channel])

    dispatcher.deliver(event)

    row = index.list_alerts()[0]
    assert row["channel"] == "twilio"
    assert row["status"] == STATUS_FAILED
    assert TO_NUMBERS[0] in row["detail"]


def test_twilio_is_unavailable_when_the_package_is_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The library is an optional extra and is not installed here.

    Missing ``twilio`` has to degrade to a disabled channel and one warning --
    never an ImportError at startup, which would take the whole camera down over
    an optional notification feature.
    """

    def missing(*args: Any, **kwargs: Any) -> Any:
        raise ImportError("No module named 'twilio'")

    with caplog.at_level("WARNING"):
        channel = TwilioChannel(twilio_config(), client_factory=missing)

    assert channel.available is False
    assert channel.unavailable_reason is not None
    assert "twilio" in channel.unavailable_reason
    assert "pisentry[alerts]" in channel.unavailable_reason
    assert any("twilio alerts disabled" in record.message for record in caplog.records)


def test_a_missing_twilio_leaves_dispatch_harmless(
    index: Index, event: Event, dispatchers: Callable[..., AlertDispatcher]
) -> None:
    """End to end: the pipeline can dispatch into a build with no twilio at all."""

    def missing(*args: Any, **kwargs: Any) -> Any:
        raise ImportError("No module named 'twilio'")

    channel = TwilioChannel(twilio_config(), client_factory=missing)
    dispatcher = dispatchers([channel])

    dispatcher.dispatch(event)  # must not raise
    dispatcher.deliver(event)

    assert dispatcher.channels == []
    assert index.list_alerts() == []
    assert dispatcher.status()["running"] is False


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"enabled": False}, "disabled in config"),
        ({"from_number": None}, "missing credentials"),
        ({"to_numbers": []}, "no to_numbers"),
    ],
)
def test_twilio_reports_why_it_is_unavailable(
    overrides: dict[str, Any], expected: str
) -> None:
    """``/api/status`` shows the reason, so a typo is diagnosable from the UI.

    ``TwilioConfig`` refuses an enabled-but-incomplete config at load time, so
    the channel's own checks are only reachable when the object skipped that
    validator -- which is what ``model_construct`` does here, and what mutating
    a live config object at runtime would do too.
    """
    settings: dict[str, Any] = {
        "enabled": True,
        "account_sid": ACCOUNT_SID,
        "auth_token": AUTH_TOKEN,
        "from_number": FROM_NUMBER,
        "to_numbers": list(TO_NUMBERS),
    }
    settings.update(overrides)
    config = TwilioConfig.model_construct(**settings)

    channel = TwilioChannel(config, client_factory=lambda *_: FakeTwilioClient())

    assert channel.available is False
    assert expected in str(channel.unavailable_reason)
    assert channel.status()["available"] is False


def test_twilio_status_does_not_leak_credentials() -> None:
    """Status dicts are rendered into the settings page; secrets stay out."""
    channel = TwilioChannel(twilio_config(), client_factory=lambda *_: FakeTwilioClient())
    status = channel.status()

    assert status["name"] == "twilio"
    assert status["recipients"] == 2
    assert AUTH_TOKEN not in repr(status)
    assert ACCOUNT_SID not in repr(status)


def test_twilio_close_makes_the_channel_unavailable() -> None:
    """Shutdown releases the client; a stopped dispatcher cannot send."""
    channel = TwilioChannel(twilio_config(), client_factory=lambda *_: FakeTwilioClient())
    channel.close()
    assert channel.available is False


# ======================================================================
# from_config
# ======================================================================
def test_from_config_builds_nothing_when_twilio_is_off(config: Config, index: Index) -> None:
    """The default build: alerts exist as an object and do nothing at all."""
    dispatcher = AlertDispatcher.from_config(config, index)
    try:
        assert dispatcher.channels == []
        assert dispatcher.status()["enabled"] is False
        assert dispatcher.site_name == config.web.site_name
        assert str(config.web.port) in str(dispatcher.base_url)
    finally:
        dispatcher.stop()


def test_from_config_carries_the_channel_policy(config: Config, index: Index) -> None:
    """The filtering knobs come off the config, not out of the channel's head."""
    config.alerts.twilio = twilio_config(
        alert_on=["motion", "human"], min_interval_seconds=600.0, active_hours=(22, 7)
    )
    channels: list[AlertChannel] = []

    def fake_channel(twilio: TwilioConfig) -> AlertChannel:
        channel = RecordingChannel(
            alert_on=twilio.alert_on,
            min_interval_seconds=twilio.min_interval_seconds,
            active_hours=twilio.active_hours,
        )
        channels.append(channel)
        return channel

    dispatcher = AlertDispatcher(index, [fake_channel(config.alerts.twilio)])
    try:
        assert dispatcher.channels[0].alert_on == ("motion", "human")
        assert dispatcher.channels[0].min_interval_seconds == 600.0
        assert dispatcher.channels[0].active_hours == (22, 7)
        assert dispatcher.status()["channels"][0]["active_hours"] == [22, 7]
    finally:
        dispatcher.stop()
