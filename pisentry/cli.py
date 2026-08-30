"""Command-line entry point.

``pisentry run`` is the only command the systemd unit needs; the others exist to
make a fresh install diagnosable without reading logs.
"""

from __future__ import annotations

import argparse
import ipaddress
import logging
import signal
import socket
import sys
import threading
from pathlib import Path

from pisentry import __version__
from pisentry.config import Config, load_config
from pisentry.logging_setup import configure_logging

log = logging.getLogger("pisentry.cli")


def _lan_address() -> str:
    """Best-effort primary LAN IP, for printing a reachable URL.

    Opens an unconnected UDP socket toward a public address: no packets are
    sent, but the kernel picks the interface it would route through.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.2)
            sock.connect(("192.0.2.1", 53))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _warn_if_public(config: Config) -> None:
    """PiSentry has no authentication, so a non-private bind is a real risk."""
    if not config.web.warn_on_public_bind:
        return
    host = config.web.host
    if host in ("0.0.0.0", "::"):
        log.warning(
            "Listening on %s with NO AUTHENTICATION. This is fine on a trusted LAN; "
            "never port-forward it. Use a VPN (Tailscale/WireGuard) for remote access.",
            host,
        )
        return
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return
    if not (address.is_private or address.is_loopback):
        log.warning(
            "Bound to public address %s with NO AUTHENTICATION. Stop and put this "
            "behind a VPN instead.",
            host,
        )


def cmd_run(args: argparse.Namespace) -> int:
    """Start the capture pipeline and serve the web UI until interrupted."""
    import uvicorn

    from pisentry.context import build_context
    from pisentry.web.app import create_app

    config = load_config(args.config)
    configure_logging(config.log_level)
    _warn_if_public(config)

    ctx = build_context(config)
    app = create_app(ctx)

    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=config.web.host,
            port=config.web.port,
            log_config=None,
            access_log=False,
            timeout_graceful_shutdown=5,
        )
    )

    # The pipeline runs on its own threads, independent of the event loop, so it
    # starts before uvicorn and stops after it. Signals are handled here rather
    # than by uvicorn alone so the camera is always released on the way out.
    stopping = threading.Event()

    def handle_signal(signum: int, _frame: object) -> None:
        if stopping.is_set():
            return
        stopping.set()
        log.info("received %s, shutting down", signal.Signals(signum).name)
        server.should_exit = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, handle_signal)

    ctx.start()
    for problem in ctx.degraded:
        log.warning("started in degraded state: %s", problem)
    log.info(
        "%s %s ready at http://%s:%d/",
        config.web.site_name,
        __version__,
        _lan_address(),
        config.web.port,
    )
    try:
        server.run()
    finally:
        ctx.stop()
        log.info("stopped")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Validate the config, probe the camera, and report writable storage.

    Each mode is checked against what it actually needs: a stills camera has no
    use for ffmpeg and would be failed by a check that demanded it, while it
    does need a JPEG encoder that video mode never touches.
    """
    import shutil

    config = load_config(args.config)
    configure_logging(config.log_level)
    stills_mode = config.stills.enabled

    ok = True
    print(f"config       : OK ({args.config or 'defaults'})")
    print(f"mode         : {config.mode}")
    print(
        f"camera       : backend={config.camera.backend} main={config.camera.main_size} "
        f"lores={config.camera.lores_size} fps={config.camera.fps}"
    )

    if stills_mode:
        # No video is ever encoded, so ffmpeg is not a dependency at all -- and
        # saying so matters on a Pi Zero, where it is a big install to skip.
        print(f"stills       : every {config.stills.interval_seconds:g}s, keeping "
              f"{config.stills.keep}, quality {config.stills.jpeg_quality}")
        print("ffmpeg       : not needed in stills mode")
        from pisentry.camera.jpeg import INSTALL_HINT, encoder_name

        encoder = encoder_name()
        if encoder is None:
            print(f"jpeg         : MISSING  -> {INSTALL_HINT}")
            ok = False
        else:
            print(f"jpeg         : OK ({encoder})")
    elif shutil.which("ffmpeg") is None:
        print("ffmpeg       : MISSING  -> sudo apt install -y ffmpeg")
        ok = False
    else:
        print("ffmpeg       : OK")

    media = config.media_directory
    try:
        config.ensure_directories()
        probe = media / ".pisentry-write-test"
        probe.write_bytes(b"ok")
        probe.unlink()
        usage = shutil.disk_usage(media)
        print(f"storage      : OK {media} "
              f"({usage.free / 1024**3:.1f} GiB free of {usage.total / 1024**3:.1f} GiB)")
    except OSError as exc:
        print(f"storage      : FAILED {exc}")
        ok = False

    try:
        from pisentry.camera.base import create_camera

        camera = create_camera(config.camera, config.stills)
        camera.start()
        status = camera.status()
        camera.stop()
        print(f"capture      : OK model={status.model or 'n/a'} backend={status.backend}")
    except Exception as exc:  # noqa: BLE001 - this command exists to report failures
        print(f"capture      : FAILED {exc}")
        ok = False

    detection = config.events.human_detection
    if detection.enabled:
        model_ok = detection.model_path is not None and Path(detection.model_path).is_file()
        print(f"detection    : {'OK' if model_ok else 'MISSING MODEL'} {detection.model_path}")
        ok = ok and model_ok
    elif stills_mode and config.stills.keep == "human":
        # The one combination that silently stores nothing at all: the keep
        # policy admits only frames a detector vouched for, and there is no
        # detector. Worth failing over rather than mentioning.
        print("detection    : DISABLED, but stills.keep is 'human' -- nothing will be saved")
        ok = False
    else:
        print("detection    : disabled")

    twilio = config.alerts.twilio
    print(f"alerts       : twilio {'enabled' if twilio.enabled else 'disabled'}")

    print("\nresult       :", "OK" if ok else "PROBLEMS FOUND")
    return 0 if ok else 1


def cmd_config(args: argparse.Namespace) -> int:
    """Print the effective configuration with secrets redacted."""
    import json

    config = load_config(args.config)
    data = json.loads(config.model_dump_json())
    twilio = data.get("alerts", {}).get("twilio", {})
    for secret in ("account_sid", "auth_token"):
        if twilio.get(secret):
            twilio[secret] = "***redacted***"
    print(json.dumps(data, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pisentry", description=__doc__)
    parser.add_argument("--version", action="version", version=f"pisentry {__version__}")
    parser.add_argument(
        "-c", "--config", default=None,
        help="path to config.yaml (default: ./config.yaml then /etc/pisentry/config.yaml)",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("run", help="record, stream and serve the web UI").set_defaults(func=cmd_run)
    sub.add_parser("check", help="validate config, camera and storage").set_defaults(func=cmd_check)
    sub.add_parser("config", help="print effective config").set_defaults(func=cmd_config)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "func", None) is None:
        args.func = cmd_run  # bare `pisentry` runs the service
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
