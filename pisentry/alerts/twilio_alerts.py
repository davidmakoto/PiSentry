"""SMS alerts through Twilio.

``twilio`` is an optional extra (``pip install 'pisentry[alerts]'``) and this
module is the only place that knows it exists. It is imported inside a function
so that a machine without it -- which is every machine until the user opts in --
can still import :mod:`pisentry.alerts.base` and run the whole app.

Credentials never belong in ``config.yaml``. Put them in the systemd unit's
``EnvironmentFile`` (mode 0600) as ``PISENTRY_ALERTS__TWILIO__ACCOUNT_SID`` and
``PISENTRY_ALERTS__TWILIO__AUTH_TOKEN``; see ``docs/DEPLOY.md``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from pisentry.alerts.base import AlertChannel

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.config import TwilioConfig
    from pisentry.recording.index import Event

log = logging.getLogger(__name__)

#: Seconds to wait on a Twilio HTTP call. The Pi may be on flaky wifi and the
#: alert thread must not sit on a socket forever.
DEFAULT_TIMEOUT_SECONDS = 10.0

#: One retry, no backoff loop. If Twilio is down, later events will try again;
#: what matters is not blocking the queue behind a dead endpoint.
_MAX_ATTEMPTS = 2

#: Signature of the injectable client builder: ``(sid, token, timeout) -> client``.
ClientFactory = Callable[[str, str, float], Any]


def _default_client_factory(account_sid: str, auth_token: str, timeout: float) -> Any:
    """Import and build a Twilio REST client, with a socket timeout attached."""
    from twilio.rest import Client  # type: ignore[import-not-found]

    try:
        from twilio.http.http_client import TwilioHttpClient  # type: ignore[import-not-found]

        return Client(account_sid, auth_token, http_client=TwilioHttpClient(timeout=timeout))
    except ImportError:  # pragma: no cover - only if twilio's layout changes
        # Better a client with the library default timeout than no client.
        return Client(account_sid, auth_token)


class TwilioChannel(AlertChannel):
    """Sends one SMS per configured recipient.

    Unavailable -- with exactly one warning line -- when the package is missing
    or the credentials are incomplete. ``AlertDispatcher`` drops unavailable
    channels, so an unusable Twilio config costs a log line and nothing else.
    """

    name = "twilio"

    def __init__(
        self,
        config: TwilioConfig,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client_factory: ClientFactory | None = None,
    ) -> None:
        super().__init__(
            alert_on=config.alert_on,
            min_interval_seconds=config.min_interval_seconds,
            active_hours=config.active_hours,
        )
        self.config = config
        self.timeout = float(timeout)
        self._factory = client_factory or _default_client_factory
        self._client: Any | None = None
        self._unavailable_reason: str | None = None
        self._load()

    # -- availability -----------------------------------------------------
    @property
    def available(self) -> bool:
        return self._client is not None

    @property
    def unavailable_reason(self) -> str | None:
        return self._unavailable_reason

    def _disable(self, reason: str, *, exc: BaseException | None = None) -> None:
        self._client = None
        self._unavailable_reason = reason
        if exc is not None:
            log.warning("twilio alerts disabled: %s (%s: %s)", reason, type(exc).__name__, exc)
        else:
            log.warning("twilio alerts disabled: %s", reason)

    def _load(self) -> None:
        config = self.config
        if not config.enabled:
            self._unavailable_reason = "disabled in config"
            return
        missing = [
            field
            for field, value in (
                ("account_sid", config.account_sid),
                ("auth_token", config.auth_token),
                ("from_number", config.from_number),
            )
            if not value
        ]
        if missing:
            self._disable(f"missing credentials: {', '.join(missing)}")
            return
        if not config.to_numbers:
            self._disable("no to_numbers configured")
            return
        try:
            self._client = self._factory(
                str(config.account_sid), str(config.auth_token), self.timeout
            )
        except ImportError as exc:
            self._disable("twilio package not installed (pip install 'pisentry[alerts]')", exc=exc)
            return
        except Exception as exc:  # noqa: BLE001 - bad creds must not crash startup
            self._disable("could not create Twilio client", exc=exc)
            return
        self._unavailable_reason = None
        log.info("twilio alerts ready: %d recipient(s)", len(config.to_numbers))

    def close(self) -> None:
        self._client = None

    # -- delivery ---------------------------------------------------------
    def send(self, event: Event, message: str) -> str | None:
        """Send ``message`` to every recipient; raise if none of them got it.

        Partial success counts as success: one unreachable number should not
        suppress the alert that did reach the others. The returned detail names
        what happened so the ``alerts`` table can show it.
        """
        client = self._client
        if client is None:  # pragma: no cover - dispatcher filters these out
            raise RuntimeError("twilio channel is not available")
        sids: list[str] = []
        errors: list[str] = []
        for number in self.config.to_numbers:
            try:
                sids.append(self._send_one(client, number, message))
            except Exception as exc:  # noqa: BLE001 - reported, not raised, per number
                errors.append(f"{number}: {type(exc).__name__}: {exc}")
        if not sids:
            raise RuntimeError("; ".join(errors) or "no recipients")
        detail = f"sent to {len(sids)} recipient(s): {', '.join(sids)}"
        if errors:
            detail += f" (failed: {'; '.join(errors)})"
        return detail[:500]

    def _send_one(self, client: Any, number: str, message: str) -> str:
        """One message, one retry. Raises the last error if both attempts fail."""
        last_error: Exception | None = None
        for attempt in range(_MAX_ATTEMPTS):
            try:
                result = client.messages.create(
                    body=message, from_=self.config.from_number, to=number
                )
                return str(getattr(result, "sid", "") or "queued")
            except Exception as exc:  # noqa: BLE001 - retry once, then give up
                last_error = exc
                if attempt + 1 < _MAX_ATTEMPTS:
                    log.debug("twilio send to %s failed, retrying: %s", number, exc)
        raise last_error if last_error else RuntimeError("send failed")

    def status(self) -> dict[str, Any]:
        data = super().status()
        data["recipients"] = len(self.config.to_numbers)
        data["reason"] = self._unavailable_reason
        return data
