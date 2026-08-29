# PiSentry

A small, self-hosted security camera for the Raspberry Pi. It records
continuously, streams live to your browser, and marks motion (and optionally
people) on the timeline so you can find the interesting few seconds in a day of
footage.

Runs on a Pi 4 or Pi 5 with an official CSI camera module, on your LAN.

## What it does

- **Continuous recording.** H.264 straight from the sensor's hardware encoder to
  segmented MP4 files. No re-encoding, so CPU stays low.
- **Live view.** Low-latency MJPEG in any browser, no plugins, no app.
- **Event marks.** Motion events are indexed against the timeline; click a mark
  to jump to that moment in the recording.
- **Automatic cleanup.** Oldest footage is deleted to stay inside a size, age
  and free-space budget, so the disk never fills.
- **Human detection** (optional) promotes a motion event to a person event using
  a TFLite model.
- **SMS alerts** (optional) via Twilio, rate-limited and restricted to hours you
  choose.

## Quick start on a Pi

```bash
git clone https://github.com/davidmakoto/pisentry.git pisentry && cd pisentry
sudo ./deploy/install.sh
```

Then open `http://<your-pi>:8000/`. See [docs/DEPLOY.md](docs/DEPLOY.md) for the
manual path, hardware setup and troubleshooting.

## Try it without a Pi

The `synthetic` camera backend generates frames and encodes them with ffmpeg, so
the whole stack — recording, segmenting, streaming, motion detection, the web UI
— runs on any laptop:

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
cp config.example.yaml config.yaml
# edit config.yaml: camera.backend -> synthetic, and point the paths at ./data
.venv/bin/pisentry run
```

`pisentry check` validates your config, camera, ffmpeg and storage before you
start; `pisentry config` prints the effective settings with secrets redacted.

## Configuration

Everything lives in `config.yaml` ([annotated example](config.example.yaml)).
Any value can be overridden from the environment with a `PISENTRY_` prefix and
`__` for nesting, e.g. `PISENTRY_WEB__PORT=9000`. Secrets should only ever come
from the environment.

The settings worth thinking about first:

| Setting | Why you'd change it |
|---|---|
| `camera.main_size`, `camera.bitrate` | Trade image quality against days of retained footage. |
| `recording.segment_seconds` | Shorter segments seek faster and expire more precisely. |
| `retention.max_bytes` / `max_age_days` | How much history you keep. |
| `events.motion.min_area_fraction` | Raise it if leaves and shadows keep triggering. |
| `events.motion.exclude_zones` | Mask out a road or a neighbour's window. |
| `streaming.mjpeg_fps` | Lower it if the Pi runs hot with viewers connected. |

## Security

**PiSentry has no authentication.** It is built to sit on a trusted LAN. Do not
port-forward it. For remote access, put it behind a VPN such as Tailscale or
WireGuard — that gives you real authentication and encryption instead of a login
form bolted onto a camera feed.

Twilio credentials are read from the environment, never from `config.yaml`.

## How it's built

One capture feeds three consumers, so the Pi never encodes the same pixels
twice: the full-resolution stream goes to disk as H.264, while a small
low-resolution stream drives both the browser preview and the detectors.
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the data flow, the per-module
contracts and the threading rules. [docs/API.md](docs/API.md) documents the HTTP
API.

```
pisentry/
  camera/     capture backends (picamera2, synthetic) behind one interface
  recording/  segmented MP4 writer, retention janitor, SQLite index
  streaming/  MJPEG broadcaster
  events/     motion detection, optional human detection, event pipeline
  alerts/     dispatcher + Twilio channel
  web/        FastAPI JSON API and the browser UI
```

## Development

```bash
.venv/bin/python -m pytest      # test suite (ffmpeg-dependent tests skip without ffmpeg)
.venv/bin/ruff check .          # lint
```

## License

MIT
