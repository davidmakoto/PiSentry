# PiSentry HTTP API

Everything the browser UI does, it does through the endpoints below. They are
stable enough to script against — a Home Assistant sensor, a cron job that pulls
yesterday's events, a wall display that embeds the live stream.

**There is no authentication.** Any client that can reach the port can read every
recording. Keep it on the LAN; see the security section of
[DEPLOY.md](DEPLOY.md).

Base URL is `http://<pi>:8000` (`web.host` / `web.port` in `config.yaml`).
An interactive, always-current version of this reference is served at
**`/docs`** (OpenAPI schema at `/openapi.json`).

## Conventions

| | |
|---|---|
| **Timestamps** | Unix seconds as JSON floats, always. Formatting is the client's job — the browser knows the viewer's timezone and the Pi may not. |
| **Durations / offsets** | Seconds, float. |
| **Sizes** | Bytes, integer. |
| **Paths** | On-disk paths are never returned. Media is addressed by id through `video_url` / `thumbnail_url`. |
| **Secrets** | `/api/status` is passed through a redactor: any key containing `token`, `secret`, `password`, `sid` or `api_key` comes back as `••• redacted •••`, and phone numbers are masked. |
| **Methods** | Every endpoint is `GET`. Nothing in the API mutates state; configuration is file-plus-environment only. |

### Errors

`/api`, `/healthz`, `*.jpg` and `*.mjpg` always answer with JSON. Application
errors use:

```json
{"detail": "segment 42 not found", "status": 404}
```

Query-parameter validation failures are FastAPI's standard `422` and carry a
list instead of a string:

```json
{"detail": [{"type": "greater_than_equal", "loc": ["query", "limit"],
             "msg": "Input should be greater than or equal to 1", "input": "0"}]}
```

An unhandled server error returns `{"detail": "internal server error", "status": 500}` —
the traceback goes to the journal, not to a browser on the LAN. Requests for
HTML pages get a rendered error page rather than JSON.

---

## Endpoint summary

| Method | Path | Returns |
|---|---|---|
| GET | `/api/status` | Live system status, secrets redacted |
| GET | `/api/days` | Calendar days that have footage |
| GET | `/api/segments` | Recorded segments, newest first |
| GET | `/api/segments/{id}` | One segment plus its event marks |
| GET | `/api/segments/{id}/video` | The MP4 itself (supports `Range`) |
| GET | `/api/events` | Motion / human events, newest first |
| GET | `/api/events/{id}` | One event |
| GET | `/api/events/{id}/thumbnail` | The event's JPEG |
| GET | `/api/still-days` | Calendar days that have stills |
| GET | `/api/stills` | Saved stills, newest first |
| GET | `/api/stills/{id}` | One still |
| GET | `/api/stills/{id}/image` | The JPEG itself |
| GET | `/api/alerts` | Alert audit log |
| GET | `/stream.mjpg` | Live MJPEG stream |
| GET | `/snapshot.jpg` | Single still frame |
| GET | `/healthz` | Liveness probe |

Browser pages — `/`, `/recordings`, `/stills`, `/events`, `/settings` — are
server-rendered HTML and are documented at the end.

Every endpoint exists in both modes; which ones return anything depends on
`mode`. A `video` camera has segments and no stills, a `stills` camera the
reverse, and `/api/status` reports which it is. The rest — events, alerts,
status, live media — is identical.

---

## `GET /api/status`

The dashboard polls this. No parameters. Always `200`: a component that is not
running reports `null` rather than failing the request.

```json
{
  "running": true,
  "started_at": 1717000000.0,
  "mode": "video",
  "camera_id": "cam0",
  "site_name": "PiSentry",
  "degraded": ["human detection: model not found"],
  "camera":    { "running": true, "backend": "picamera2", "model": "imx708",
                 "main_size": [1920, 1080], "lores_size": [640, 360], "fps": 15.0,
                 "frames_captured": 54321, "dropped_frames": 0,
                 "started_at": 1717000000.0, "last_frame_at": 1717003600.0,
                 "last_error": null, "extra": {} },
  "recorder":  { "running": true, "directory": "/var/lib/pisentry/recordings",
                 "segment_seconds": 300, "current_segment_id": 412,
                 "current_segment_age": 122.5, "current_segment_bytes": 61000000,
                 "segments_written": 411, "dropped_chunks": 0,
                 "ffmpeg_failures": 0 },
  "retention": { "enabled": true, "running": true,
                 "limits": {"max_bytes": 68719476736, "max_age_days": 14.0,
                            "min_free_bytes": 2147483648},
                 "total_bytes": 44000000000, "free_bytes": 9000000000,
                 "passes": 12, "segments_deleted": 30, "bytes_reclaimed": 3200000000,
                 "last_run_at": 1717003500.0 },
  "events":    { "running": true, "motion_enabled": true, "analysis_fps": 5.0,
                 "frames_received": 54321, "frames_analysed": 18107,
                 "frames_dropped": 3, "frames_rate_limited": 36211,
                 "errors": 0, "warmed_up": true, "motion_active": false,
                 "changed_fraction": 0.0012, "regions": [],
                 "open_event_id": null, "events_opened": 27, "events_promoted": 4,
                 "human_detection": {"enabled": false, "available": false,
                                     "reason": "disabled in config"} },
  "alerts":    { "running": false, "enabled": false, "queued": 0,
                 "sent": 0, "failed": 0, "suppressed": 0, "dropped": 0,
                 "channels": [] },
  "stills": null,
  "viewers": 1,
  "index": {"segments": 411, "events": 27, "bytes": 44000000000,
            "oldest": 1716000000.0,
            "stills": 0, "still_bytes": 0, "oldest_still": null},
  "disk": {"path": "/var/lib/pisentry/recordings", "total": 62000000000,
           "used": 52000000000, "free": 9000000000}
}
```

The fields worth watching: `degraded` (non-fatal startup problems, also shown as
a banner in the UI), `events.frames_dropped` and `recorder.dropped_chunks` (the
Pi cannot keep up), and `disk.free` against `retention.limits.min_free_bytes`.

`disk` is `null` only if the volume cannot be stat'ed. `camera`, `recorder`,
`stills`, `retention`, `events` and `alerts` are `null` when that component is
not configured — and `recorder` and `stills` are mutually exclusive, since
`mode` decides which one exists.

In `mode: stills`, `recorder` is `null` and `stills` carries the writer's own
counters. They are the first place to look when a stills camera is not storing
anything, because each way a capture can be turned down is counted separately:

```json
"stills": {"enabled": true, "directory": "/var/lib/pisentry/stills",
           "keep": "human", "interval_seconds": 2.0,
           "min_interval_seconds": 2.0, "max_per_event": 4,
           "heartbeat_seconds": 3600.0,
           "saved": 138, "skipped_policy": 41022, "skipped_rate_limited": 96,
           "skipped_burst_cap": 12, "errors": 0,
           "last_saved_at": 1717003512.4,
           "last_path": "/var/lib/pisentry/stills/2026-01-02/still-20260102-114512-human.jpg",
           "last_error": null}
```

A large `skipped_policy` is normal and is the design working: with
`keep: human` every frame nobody was in is turned down here. `disk` follows the
mode too — it reports the volume holding `stills.directory`.

## `GET /api/days`

Calendar days (local time) that have non-deleted footage, newest first. Drives
the day picker on the recordings page.

| Parameter | Type | Default | Limits |
|---|---|---|---|
| `limit` | int | `60` | 1–366 |

```json
[{"day": "2024-05-04", "segments": 288, "bytes": 6402048000}]
```

## `GET /api/segments`

Recorded segments, newest first.

| Parameter | Type | Default | Notes |
|---|---|---|---|
| `since` | float | — | Unix seconds, **inclusive** lower bound on `started_at` |
| `until` | float | — | Unix seconds, **exclusive** upper bound on `started_at` |
| `limit` | int | `200` | 1–1000 |
| `offset` | int | `0` | ≥ 0 |
| `include_incomplete` | bool | `false` | Include the segment currently being written |

Deleted (retention-pruned) segments are never returned. The segment currently
being recorded is excluded unless `include_incomplete=true`; it has no `moov`
atom on disk yet, so a browser cannot play it.

```json
[{"id": 412, "camera_id": "cam0", "started_at": 1717003400.0,
  "ended_at": 1717003700.0, "duration": 300.0, "size_bytes": 150000000,
  "width": 1920, "height": 1080, "complete": true, "event_count": 2,
  "video_url": "/api/segments/412/video"}]
```

`event_count` is the number of events attached to that segment. The on-disk
path is deliberately absent.

## `GET /api/segments/{segment_id}`

One segment with its events resolved onto the timeline. `404` if the id is
unknown or the segment has been pruned.

Same fields as above plus `events`, an array of event objects (see below) whose
`offset` is seconds from the start of this segment — that is what makes
"jump to this moment" links work. For a segment still being written, `duration`
is filled in from `ended_at` when it can be, and is otherwise `null`.

## `GET /api/segments/{segment_id}/video`

The MP4 file, `Content-Type: video/mp4`, with `Accept-Ranges: bytes`,
`Content-Length`, `Last-Modified` and an `ETag`.

**Range requests** are handled by Starlette's `FileResponse`, which is what makes
scrubbing work in the browser:

| Request | Response |
|---|---|
| no `Range` header | `200`, the whole file |
| `Range: bytes=100-199` | `206`, `Content-Range: bytes 100-199/<size>`, `Content-Length: 100` |
| `Range: bytes=1000-` | `206`, from byte 1000 to the end |
| `Range: bytes=<past EOF>-` | `416`, `Content-Range: bytes */<size>` |

`404` when the segment is unknown, has been marked deleted, or its file is no
longer on disk — the retention janitor deletes the file first and tombstones the
row a moment later, so a `404` here is normal during a prune.

The path stored in the index is resolved (symlinks included) and checked for
containment inside `recording.directory` before the file is opened. A row
pointing anywhere else returns `404`, never the file.

## `GET /api/events`

Motion and human events, newest first.

| Parameter | Type | Default | Notes |
|---|---|---|---|
| `since` | float | — | Unix seconds, inclusive |
| `until` | float | — | Unix seconds, exclusive |
| `types` | string | — | `motion` or `human`. **Repeatable**: `?types=motion&types=human`. Anything else is `422` |
| `limit` | int | `100` | 1–1000 |
| `offset` | int | `0` | ≥ 0 |

```json
[{"id": 27, "camera_id": "cam0", "type": "human",
  "started_at": 1717003512.4, "ended_at": 1717003530.1, "duration": 17.7,
  "score": 0.91, "label": "person", "segment_id": 412, "offset": 112.4,
  "thumbnail_url": "/api/events/27/thumbnail",
  "meta": {"changed_fraction": 0.0421, "regions": [[96, 48, 80, 64]]}}]
```

- `type` is `motion` until human detection promotes it to `human`.
- `score` is the detector's confidence for a `human` event.
- `ended_at`, `duration` are `null` while the event is still open.
- `offset` is `null` when the event has no segment (recording disabled, or the
  recorder was between files).
- `thumbnail_url` is `null` when no thumbnail was captured.
- `meta.changed_fraction` is the fraction of the (non-excluded) frame that
  differed from the background when the event opened; `meta.regions` are
  `[x, y, w, h]` boxes in lores-frame pixels.

## `GET /api/events/{event_id}`

One event, same shape. `404` if unknown. Unlike the list endpoint, `offset` is
resolved even for an event whose segment is not in the current page.

## `GET /api/events/{event_id}/thumbnail`

The event's JPEG, `Content-Type: image/jpeg` with
`Cache-Control: public, max-age=86400` — thumbnails never change once written.

`404` when the event is unknown, has no thumbnail recorded, or the file is gone.
The same containment check as the video route applies, against
`recording.thumbnail_directory`.

## `GET /api/still-days`

Calendar days that have saved stills, newest first. Same shape as `/api/days`:
`[{"day": "2026-01-02", "segments": 41, "bytes": 5033216}]` — the count field
keeps its name so one client can render either mode.

## `GET /api/stills`

Saved JPEGs, newest first. Empty outside `mode: stills`.

| Parameter | Type | Default | Notes |
|---|---|---|---|
| `since` | float | — | Unix seconds, inclusive |
| `until` | float | — | Unix seconds, exclusive |
| `types` | string | — | `human`, `motion`, `heartbeat`, `interval` or `manual`. **Repeatable**. Anything else is `422` |
| `limit` | int | `100` | 1–1000 |
| `offset` | int | `0` | ≥ 0 |

```json
[{"id": 913, "camera_id": "zero0", "captured_at": 1717003512.4,
  "type": "human", "score": 0.87, "label": "person",
  "width": 1280, "height": 720, "size_bytes": 121944, "event_id": 27,
  "box": [0.31, 0.12, 0.22, 0.61],
  "image_url": "/api/stills/913/image"}]
```

- `type` is the kind of capture: `human` and `motion` mirror the event types,
  `heartbeat` is the proof-of-life capture (`stills.heartbeat_seconds`),
  `interval` is a frame with nothing happening in it — only `stills.keep: all`
  keeps those — and `manual` is an operator-requested one.
- `box` is `[x, y, w, h]` as **fractions of the frame**, not pixels, so it can
  be drawn over the image at whatever size the client rendered it. It is `null`
  when there was no detection, and covers the whole frame when the model was a
  whole-frame classifier (see `docs/ZERO.md`).
- `event_id` is `null` for a heartbeat or a manual capture, and for a still
  whose event has since been pruned by retention.
- `width` / `height` describe the configured capture size.

## `GET /api/stills/{still_id}`

One still, same shape. `404` if unknown.

## `GET /api/stills/{still_id}/image`

The JPEG, `Content-Type: image/jpeg` with `Cache-Control: public, max-age=86400`
— a still never changes once written.

`404` when the still is unknown or its file is gone. The same containment check
as the video route applies, against `stills.directory`.

## `GET /api/alerts`

The alert audit log, newest first. Every delivery *attempt* appears here,
including the ones that were deliberately not sent — which is how you answer
"why didn't I get a text?".

| Parameter | Type | Default | Limits |
|---|---|---|---|
| `limit` | int | `50` | 1–1000 |

```json
[{"id": 9, "event_id": 27, "channel": "twilio", "status": "sent",
  "detail": "sent to 1 recipient(s): SM7f3c…", "created_at": 1717003531.0}]
```

`status` is one of:

| Status | Meaning |
|---|---|
| `sent` | The channel accepted it. `detail` names the provider's message id(s). |
| `failed` | The channel raised. `detail` carries the exception type and message. |
| `suppressed` | Filtered before sending. `detail` says which rule: `event type 'motion' not in alert_on`, `outside active hours 22:00-07:00`, or `rate limited, 214s until next alert`. |

---

## Live media

### `GET /stream.mjpg`

An endless `multipart/x-mixed-replace` MJPEG stream — exactly what
`<img src="/stream.mjpg">`, VLC and ffmpeg expect.

```
Content-Type: multipart/x-mixed-replace; boundary=<broadcaster boundary>
Cache-Control: no-store
X-Accel-Buffering: no
```

Each part carries `Content-Type: image/jpeg` and a `Content-Length`. Frame rate
and quality come from `streaming.mjpeg_fps` / `streaming.mjpeg_quality`.

`503` in two cases, both with a JSON body:

| Condition | `detail` |
|---|---|
| No broadcaster in the running context (camera disabled or failed to start) | `live preview is unavailable: no broadcaster` |
| `streaming.max_clients` already reached | `too many live viewers: …` |

The viewer-limit refusal is turned into a `503` *before any bytes are sent*: the
first chunk is pulled server-side (with a 2 s timeout) so the refusal cannot
arrive halfway through a `200` response that a browser has already started to
render. A viewer that cannot keep up has its oldest frame dropped rather than
stalling the broadcaster for everyone else.

### `GET /snapshot.jpg`

One still frame, `Content-Type: image/jpeg`, `Cache-Control: no-store`.

Served from the broadcaster's most recent frame when there is one, so polling
this costs the sensor nothing. It falls back to a fresh
`camera.capture_snapshot_jpeg()` (run in a threadpool, so the event loop keeps
pumping the MJPEG stream) only when no frame is cached.

`503` — `no snapshot available: camera is not running` — when there is neither a
cached frame nor a camera that will produce one, including when the capture
itself raises.

---

## `GET /healthz`

Liveness probe for systemd, uptime monitors or a Home Assistant binary sensor.
Touches no disk and no database.

```json
{"status": "ok", "running": true, "degraded": []}
```

Always `200` while the process is serving. `running` reflects
`AppContext.start()` having completed; `degraded` lists non-fatal startup
problems. A camera that failed to open still returns `200` with a populated
`degraded` — the process is alive, the camera is not.

---

## HTML pages

Server-rendered; the JavaScript in `/static` only enhances them. Not part of the
JSON contract, but the query parameters are stable because the pages link to
each other with them.

| Path | Parameters |
|---|---|
| `/` | — Live view, health, the last 8 events |
| `/recordings` | `day` (`YYYY-MM-DD`), `segment` (int, wins over `day`), `t` (float ≥ 0, seek offset in seconds) |
| `/stills` | `types` (repeatable), `day`, `limit` (1–500, default 120) |
| `/events` | `types` (repeatable `motion`/`human`), `day`, `limit` (1–500, default 100) |
| `/settings` | — Read-only effective config, secrets redacted |

The navigation offers `/recordings` or `/stills` according to `mode`, never
both. In `mode: stills`, `/recordings` answers `404` with a message pointing at
`/stills` — that camera has no footage and never will, which is a different
thing from having none yet.

A malformed `day` gives `400`; a bad `types` gives `422`. Static assets are
under `/static/`.

---

## Examples

```bash
PI=http://raspberrypi.local:8000

# Is it alive, and is anything degraded?
curl -s $PI/healthz | jq

# Free space and dropped-frame counters
curl -s $PI/api/status | jq '{free: .disk.free, dropped: .events.frames_dropped}'

# Everything that happened in the last hour
curl -s "$PI/api/events?since=$(( $(date +%s) - 3600 ))" | jq '.[] | {id, type, started_at}'

# People only, last 10
curl -s "$PI/api/events?types=human&limit=10" | jq

# Days with footage, then that day's segments
curl -s $PI/api/days | jq -r '.[].day'
curl -s "$PI/api/segments?since=$(date -d 2024-05-04 +%s)&until=$(date -d 2024-05-05 +%s)" | jq

# Stills mode: every picture a person was seen in today
mkdir -p today
curl -s "$PI/api/stills?types=human&since=$(date -d today +%s)" |
  jq -r '.[].id' |
  while read -r id; do curl -s -o "today/$id.jpg" "$PI/api/stills/$id/image"; done

# Why a stills camera is not saving anything
curl -s $PI/api/status | jq '.stills | {keep, saved, skipped_policy, last_error}'

# Download one segment
curl -o clip.mp4 $PI/api/segments/412/video

# Just the first megabyte of it (this is what the browser's scrubber does)
curl -r 0-1048575 -o head.mp4 $PI/api/segments/412/video

# Save an event's thumbnail
curl -o event.jpg $PI/api/events/27/thumbnail

# One still frame, and a 10-second recording of the live stream
curl -o now.jpg $PI/snapshot.jpg
ffmpeg -t 10 -i $PI/stream.mjpg -c:v libx264 preview.mp4

# Why no alert was sent
curl -s $PI/api/alerts | jq '.[] | {status, detail}'
```
