# PiSentry

A small, self-hosted security camera for the Raspberry Pi. It records
continuously, streams live to your browser, and marks motion (and optionally
people) on the timeline so you can find the interesting few seconds in a day of
footage.

Runs on a Pi 4 or Pi 5 with an official CSI camera module, on your LAN. On a Pi
Zero W it runs as a [stills camera](docs/ZERO.md) instead.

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
- **Stills mode** (`mode: stills`) drops the video encoder entirely and stores
  only the pictures a person was detected in — the variant that fits a Pi Zero.

## Two modes

| | `mode: video` (default) | `mode: stills` |
|---|---|---|
| Stores | Segmented MP4, continuously | JPEGs, only when something is detected |
| Needs | Pi 4 / Pi 5, ffmpeg, a roomy disk | Pi Zero W and up, no ffmpeg |
| Detection | Marks the timeline | **Decides what is kept at all** |
| Browse at | `/recordings` | `/stills` |

Everything else — events, alerts, retention, the index, the live preview — is
shared. `mode` is the only setting you change; it derives the rest, and
`pisentry config` prints what it decided. The Pi Zero guide is
[docs/ZERO.md](docs/ZERO.md).

## Quick start on a Pi

```bash
git clone https://github.com/davidmakoto/pisentry.git pisentry && cd pisentry
sudo ./deploy/install.sh
```

Then open `http://<your-pi>:8000/`. The installer detects a Pi Zero and installs
the stills profile instead; force either one with `PISENTRY_PROFILE=zero` or
`PISENTRY_PROFILE=video`. See [docs/DEPLOY.md](docs/DEPLOY.md) for the manual
path, hardware setup and troubleshooting, and [docs/ZERO.md](docs/ZERO.md) for
the Zero.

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

Stills mode has a synthetic backend too, and it needs no ffmpeg at all — start
from `config.zero.example.yaml`, set `camera.backend: synthetic` and point the
paths at `./data`.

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
| `mode` | `video` or `stills`. It derives the camera backend, recording and the analysis rate. |
| `camera.main_size`, `camera.bitrate` | Trade image quality against days of retained footage. |
| `recording.segment_seconds` | Shorter segments seek faster and expire more precisely. |
| `retention.max_bytes` / `max_age_days` | How much history you keep. |
| `events.motion.min_area_fraction` | Raise it if leaves and shadows keep triggering. |
| `events.motion.exclude_zones` | Mask out a road or a neighbour's window. |
| `streaming.mjpeg_fps` | Lower it if the Pi runs hot with viewers connected. |
| `stills.interval_seconds` | Stills mode only: the duty cycle of the whole camera. |
| `stills.keep` | Stills mode only: `human`, `motion` or `all`. What reaches the disk. |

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

In stills mode the same capture feeds two consumers instead of three: the small
stream still drives the preview and the detectors, while the full-resolution
frame is *retained* rather than encoded, and becomes a JPEG only when a detector
says the picture is worth keeping.

```
pisentry/
  camera/     capture backends behind one interface: picamera2 and synthetic
              for video, their image-only counterparts for stills
  recording/  segmented MP4 writer, retention janitor, SQLite index
  stills/     JPEG writer and the keep/burst/rate policy behind it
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
