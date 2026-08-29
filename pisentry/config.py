"""Configuration model and loader.

Settings come from a YAML file (see ``config.example.yaml``). Any value may be
overridden with an environment variable using the ``PISENTRY_`` prefix and
double underscores for nesting, e.g. ``PISENTRY_WEB__PORT=9000`` or
``PISENTRY_ALERTS__TWILIO__AUTH_TOKEN=...``. Secrets should always come from the
environment rather than the YAML file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

ENV_PREFIX = "PISENTRY_"
DEFAULT_CONFIG_PATHS = (
    Path("config.yaml"),
    Path("/etc/pisentry/config.yaml"),
)

Size = Annotated[tuple[int, int], Field(description="(width, height) in pixels")]


class CameraConfig(BaseModel):
    """How frames are produced."""

    backend: Literal["picamera2", "synthetic"] = "picamera2"
    #: Full-resolution stream that gets encoded to disk.
    main_size: Size = (1920, 1080)
    #: Small stream used for the live preview and for motion/human analysis.
    lores_size: Size = (640, 360)
    fps: int = Field(default=15, ge=1, le=60)
    #: H.264 bitrate in bits per second.
    bitrate: int = Field(default=4_000_000, ge=100_000)
    #: Seconds between forced keyframes. Also the finest segment-rotation granularity.
    keyframe_interval_seconds: float = Field(default=2.0, gt=0)
    hflip: bool = False
    vflip: bool = False
    #: The Pi's ISP can flip but not transpose, so only 0 and 180 are possible.
    rotation: Literal[0, 180] = 0
    #: Optional libcamera tuning file (e.g. for NoIR modules at night).
    tuning_file: Path | None = None
    #: Burn a timestamp into the recorded/preview image.
    timestamp_overlay: bool = True

    @field_validator("rotation", mode="before")
    @classmethod
    def _check_rotation(cls, value: Any) -> Any:
        """Reject 90/270 at load time with a reason, rather than at camera start."""
        if value in (90, 270):
            raise ValueError(
                "rotation 90/270 is not supported: the Raspberry Pi's ISP can flip "
                "an image but cannot transpose it. Use 0 or 180, and mount the "
                "camera rotated if you need portrait framing."
            )
        return value

    @model_validator(mode="after")
    def _check_sizes(self) -> CameraConfig:
        if self.lores_size[0] > self.main_size[0] or self.lores_size[1] > self.main_size[1]:
            raise ValueError("lores_size must not exceed main_size")
        return self


class RecordingConfig(BaseModel):
    """Continuous recording to segmented MP4 files."""

    enabled: bool = True
    directory: Path = Path("data/recordings")
    #: Nominal wall-clock length of one segment. Rotation happens on the first
    #: keyframe at or after this point, so real segments are slightly longer.
    segment_seconds: int = Field(default=300, ge=10, le=3600)
    #: Where thumbnails for events are written.
    thumbnail_directory: Path = Path("data/thumbnails")


class RetentionConfig(BaseModel):
    """Automatic pruning of old footage. Oldest segments are deleted first."""

    enabled: bool = True
    #: Hard cap on the recordings directory. ``None`` disables the size cap.
    max_bytes: int | None = 64 * 1024**3
    #: Delete segments older than this. ``None`` disables the age cap.
    max_age_days: float | None = 14.0
    #: Keep pruning until at least this much free space exists on the volume.
    min_free_bytes: int = 2 * 1024**3
    check_interval_seconds: int = Field(default=300, ge=10)

    @field_validator("max_bytes", "min_free_bytes", mode="before")
    @classmethod
    def _parse_size(cls, value: Any) -> Any:
        """Accept human sizes such as ``64GB`` / ``512 MiB``."""
        if not isinstance(value, str):
            return value
        return parse_size(value)


class StreamingConfig(BaseModel):
    """Live MJPEG preview served over HTTP."""

    mjpeg_fps: int = Field(default=10, ge=1, le=30)
    mjpeg_quality: int = Field(default=75, ge=10, le=95)
    #: Refuse additional viewers beyond this to protect the Pi's CPU.
    max_clients: int = Field(default=4, ge=1)
    #: Drop a client that cannot keep up rather than stalling the broadcaster.
    client_queue_size: int = Field(default=2, ge=1)


class MotionConfig(BaseModel):
    """Frame-differencing motion detector running on the lores stream."""

    enabled: bool = True
    #: Per-pixel luma delta that counts as "changed" (0-255).
    pixel_threshold: int = Field(default=25, ge=1, le=255)
    #: Fraction of changed pixels needed to call it motion.
    min_area_fraction: float = Field(default=0.008, gt=0, le=1.0)
    #: Consecutive triggering frames required to open an event (debounce).
    consecutive_frames: int = Field(default=2, ge=1)
    #: Quiet seconds before an open motion event is closed.
    cooldown_seconds: float = Field(default=5.0, gt=0)
    #: Analysis frames per second. Lower means less CPU.
    analysis_fps: float = Field(default=5.0, gt=0, le=30)
    #: Ignore regions, as (x, y, w, h) fractions of the frame (0.0-1.0).
    exclude_zones: list[tuple[float, float, float, float]] = Field(default_factory=list)


class HumanDetectionConfig(BaseModel):
    """Optional ML stage that classifies motion events as person / not person."""

    enabled: bool = False
    #: TFLite model with a COCO-style "person" class (e.g. SSD MobileNet v2).
    model_path: Path | None = None
    labels_path: Path | None = None
    confidence: float = Field(default=0.5, gt=0, lt=1)
    #: Only run detection while a motion event is open (saves a lot of CPU).
    only_on_motion: bool = True
    #: Cap detector invocations per second.
    max_fps: float = Field(default=2.0, gt=0, le=15)
    num_threads: int = Field(default=2, ge=1, le=8)

    @model_validator(mode="after")
    def _needs_model(self) -> HumanDetectionConfig:
        if self.enabled and self.model_path is None:
            raise ValueError("events.human_detection.model_path is required when enabled")
        return self


class EventsConfig(BaseModel):
    motion: MotionConfig = Field(default_factory=MotionConfig)
    human_detection: HumanDetectionConfig = Field(default_factory=HumanDetectionConfig)


class TwilioConfig(BaseModel):
    """SMS alerts. Credentials should come from the environment, not YAML."""

    enabled: bool = False
    account_sid: str | None = None
    auth_token: str | None = None
    from_number: str | None = None
    to_numbers: list[str] = Field(default_factory=list)
    #: Which event types raise an alert.
    alert_on: list[Literal["motion", "human"]] = Field(default_factory=lambda: ["human"])
    #: Rate limit: minimum seconds between two alerts.
    min_interval_seconds: float = Field(default=300.0, ge=0)
    #: Only alert during these hours (local time), e.g. [22, 7] for 22:00-07:00.
    #: ``None`` means always.
    active_hours: tuple[int, int] | None = None

    @model_validator(mode="after")
    def _check_credentials(self) -> TwilioConfig:
        if not self.enabled:
            return self
        missing = [
            name
            for name, value in (
                ("account_sid", self.account_sid),
                ("auth_token", self.auth_token),
                ("from_number", self.from_number),
            )
            if not value
        ]
        if missing:
            raise ValueError(f"alerts.twilio is enabled but missing: {', '.join(missing)}")
        if not self.to_numbers:
            raise ValueError("alerts.twilio is enabled but to_numbers is empty")
        return self


class AlertsConfig(BaseModel):
    twilio: TwilioConfig = Field(default_factory=TwilioConfig)


class WebConfig(BaseModel):
    """LAN-only web UI. There is no authentication: do not expose this to the
    internet directly -- put it behind a VPN (Tailscale/WireGuard) instead."""

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    #: Human-readable name shown in the UI.
    site_name: str = "PiSentry"
    #: Warn loudly at startup if bound to a non-private address.
    warn_on_public_bind: bool = True


class Config(BaseModel):
    """Top-level application configuration."""

    camera: CameraConfig = Field(default_factory=CameraConfig)
    recording: RecordingConfig = Field(default_factory=RecordingConfig)
    retention: RetentionConfig = Field(default_factory=RetentionConfig)
    streaming: StreamingConfig = Field(default_factory=StreamingConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    alerts: AlertsConfig = Field(default_factory=AlertsConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    database_path: Path = Path("data/pisentry.db")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    #: Identifier for this camera; recorded on every segment and event so a
    #: future multi-camera setup can share one index.
    camera_id: str = "cam0"

    def ensure_directories(self) -> None:
        """Create every directory the app writes to."""
        for path in (
            self.recording.directory,
            self.recording.thumbnail_directory,
            self.database_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


_SIZE_UNITS = {
    "": 1,
    "b": 1,
    "k": 1000, "kb": 1000, "kib": 1024,
    "m": 1000**2, "mb": 1000**2, "mib": 1024**2,
    "g": 1000**3, "gb": 1000**3, "gib": 1024**3,
    "t": 1000**4, "tb": 1000**4, "tib": 1024**4,
}


def parse_size(value: str) -> int:
    """Parse ``"64GB"`` / ``"512 MiB"`` / ``"1024"`` into a byte count."""
    text = value.strip().lower().replace(" ", "")
    for suffix in sorted(_SIZE_UNITS, key=len, reverse=True):
        if suffix and text.endswith(suffix):
            number, unit = text[: -len(suffix)], suffix
            break
    else:
        number, unit = text, ""
    try:
        return int(float(number) * _SIZE_UNITS[unit])
    except ValueError as exc:  # pragma: no cover - defensive
        raise ValueError(f"cannot parse size {value!r}") from exc


def _coerce(raw: str) -> Any:
    """Interpret an environment value as YAML so ints/bools/lists work."""
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def _apply_env(data: dict[str, Any], environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Overlay ``PISENTRY_A__B=value`` variables onto a config dict."""
    environ = os.environ if environ is None else environ
    for key, raw in environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        path = key[len(ENV_PREFIX) :].lower().split("__")
        cursor = data
        for part in path[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[path[-1]] = _coerce(raw)
    return data


def load_config(
    path: str | Path | None = None,
    *,
    environ: dict[str, str] | None = None,
) -> Config:
    """Load configuration from ``path`` (or the first default that exists).

    A missing file is not an error -- the built-in defaults plus environment
    overrides are enough to start.
    """
    candidates = [Path(path)] if path is not None else list(DEFAULT_CONFIG_PATHS)
    data: dict[str, Any] = {}
    for candidate in candidates:
        if candidate.is_file():
            loaded = yaml.safe_load(candidate.read_text()) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"{candidate} must contain a YAML mapping")
            data = loaded
            break
    else:
        if path is not None:
            raise FileNotFoundError(f"config file not found: {path}")
    return Config.model_validate(_apply_env(data, environ))
