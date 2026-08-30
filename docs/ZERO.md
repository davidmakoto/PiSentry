# PiSentry on a Raspberry Pi Zero W — the stills variant

A Pi Zero W cannot run PiSentry's default build. This page is the variant that
fits it: a camera that grabs one image every couple of seconds, looks for a
person in it, and keeps only the pictures that had one.

```bash
sudo ./deploy/install.sh        # detects a Zero and installs this profile
```

> **Read [the security section of docs/DEPLOY.md](DEPLOY.md#security) too.**
> PiSentry has no authentication. Everything there applies here unchanged.

---

## 1. Why the default build does not fit

| | Pi 4 / Pi 5 | Pi Zero W | Pi Zero 2 W |
|---|---|---|---|
| Cores | 4 | **1** | 4 |
| Architecture | ARMv8 (NEON) | **ARMv6, no NEON** | ARMv8 (NEON) |
| RAM | 2–8 GB | **512 MB** (shared with the GPU) | 512 MB |
| Continuous 1080p H.264 | yes | no | marginal |
| `tflite-runtime` wheel | yes | **no** | yes |

Two of those are decisive.

**No spare I/O or RAM for continuous recording.** Video mode writes megabytes a
second to the SD card forever. A Zero's card and its single core spend the
whole time keeping up with that, and there is nothing left for detection — the
thing you actually wanted.

**No NEON.** This is the one people are caught by. Every fast TFLite kernel
(XNNPACK and the NEON paths under it) requires the vector unit an ARMv6 core
does not have. A 300×300 COCO SSD MobileNet, which runs in 60–90 ms on a Pi 4,
takes **seconds** per frame on a Zero W. Running the standard model there is
not slow, it is a different category of thing.

The stills variant answers both: no encoder at all, and a duty cycle slow
enough that seconds-per-inference is a design point rather than a failure.

A **Pi Zero 2 W** has four ARMv8 cores and NEON, and can use the ordinary COCO
SSD model at a couple of frames a second. It still cannot record 1080p
continuously, so this is the right profile for it too — just with
`num_threads: 4` and the bigger model.

---

## 2. What the variant does

```
every stills.interval_seconds (default 2s):

  sensor ──┬─ lores 320x240 luma ──► motion ──► person model ──► event
           │                                          │
           └─ main 1280x720 (retained, not encoded) ──┴─► JPEG on disk, indexed
```

* **No H.264, no ffmpeg, no MP4.** The still backends have no encoder and
  refuse a recording sink outright, so a stills install cannot start recording
  by accident.
* **The full-resolution frame is retained, not encoded**, and turned into a
  JPEG only when something decides the picture is worth keeping. With the
  default `keep: human`, an empty driveway costs one memory copy per grab and
  no disk at all.
* **The saved picture is the picture the detector fired on.** Detection runs on
  the analysis thread, so by the time it answers, the sensor has moved on;
  encoding the *retained* frame is what keeps the evidence and the verdict
  talking about the same moment.
* **The web UI adapts.** The navigation offers Stills instead of Recordings,
  the gallery draws each detection box over its image, and `/recordings` says
  what this camera is instead of claiming there is no footage yet.

Everything else — events, the SQLite index, alerts, retention, the live MJPEG
preview — is the same code as video mode.

---

## 3. Hardware

Follow [docs/DEPLOY.md §2](DEPLOY.md#2-hardware-setup) for the camera and the
ribbon cable, with two differences:

* **The Zero's CSI connector takes the narrow 22-pin cable**, not the 15-pin one
  in the camera box. A Zero camera cable is a separate purchase; the Zero 2 W
  uses the same one.
* **Power matters more here.** A Zero browns out on a marginal supply long
  before it crashes, and the first symptom is failed sensor reads —
  `dropped_frames` climbing in `/api/status`. Use a real 5 V 2.5 A supply.

An A1/A2 microSD is fine for this profile: with `keep: human` the card is
written to in bursts of a few hundred kilobytes, not continuously.

---

## 4. Install

```bash
git clone https://github.com/davidmakoto/pisentry.git pisentry && cd pisentry
sudo ./deploy/install.sh
```

The installer detects a Zero from the device-tree model and switches profile:
it skips ffmpeg, seeds `/etc/pisentry/config.yaml` from
[`config.zero.example.yaml`](../config.zero.example.yaml), and creates
`/var/lib/pisentry/stills`. Force the choice either way with
`PISENTRY_PROFILE=zero` or `PISENTRY_PROFILE=video`.

Building the venv takes a while on a Zero — 10–20 minutes is normal, and most
of it is pip. It is not stuck.

### Turning an existing install into a stills camera

Set `mode: stills` in `/etc/pisentry/config.yaml` and restart. That one setting
switches the camera backend to its image-only counterpart, disables recording
and raises the analysis rate to match the capture cadence. Check what it
decided before you trust it:

```bash
sudo -u pisentry /opt/pisentry/venv/bin/pisentry --config /etc/pisentry/config.yaml config
```

---

## 5. The person model

`stills.keep: human` stores **nothing at all** without a working detector, so
`pisentry check` fails rather than leaving you to discover an empty gallery in
a week. Two ways to satisfy it.

### The runtime

```bash
sudo /opt/pisentry/venv/bin/pip install tflite-runtime
```

On a **Zero 2 W** (and any 64-bit Pi OS) this just works. On a **Zero W** it
will probably fail: there is no `armv6l` wheel on PyPI. Options, best first:

1. **Use a Zero 2 W.** Same form factor, same camera cable, same price bracket,
   and everything below stops being a workaround.
2. **A community armv6 build.** Third-party `tflite_runtime` wheels for ARMv6
   exist; treat them as you would any unsigned binary from a stranger.
3. **`stills.keep: motion`.** No model, no runtime. The camera saves motion
   frames instead of person frames — more pictures of cats, but a working
   camera today. `max_per_event` and `min_interval_seconds` keep the volume
   sane.

### The model

Two shapes work, and PiSentry tells them apart from the model's own output
tensors — there is no setting to get wrong.

**A classifier** (the Zero W answer). The 96×96 person/no-person model from the
TensorFlow Lite Micro examples is about 250 KB, takes a single greyscale
channel — which is exactly what the analysis stream already is — and answers
"is there a person in this picture?". PiSentry reports it as a whole-frame
detection, which is all it was ever asked for.

```yaml
events:
  human_detection:
    enabled: true
    model_path: /var/lib/pisentry/models/person_detect.tflite
    confidence: 0.6      # a two-class softmax; tune it on your own scene
    num_threads: 1       # one core
```

**A COCO SSD detector** (the Zero 2 W answer) — the same model video mode uses,
downloaded as described in
[`pisentry/events/detector.py`](../pisentry/events/detector.py). It gives real
bounding boxes, which the gallery draws over each image.

```yaml
events:
  human_detection:
    enabled: true
    model_path: /var/lib/pisentry/models/detect.tflite
    labels_path: /var/lib/pisentry/models/labelmap.txt
    confidence: 0.5
    num_threads: 4
```

Confirm which one loaded:

```bash
curl -s localhost:8000/api/status | python3 -m json.tool | grep -A6 human_detection
```

`"layout": "classifier"` or `"layout": "detector"`, and `"available": true`.

---

## 6. Tuning

The settings that matter on this board, in the order worth touching them.

| Setting | Effect |
|---|---|
| `stills.interval_seconds` | The duty cycle of the entire camera. 2 s suits a doorstep; 5–10 s suits a shed and the board barely notices it is running. |
| `stills.keep` | `human` keeps almost nothing (the point). `motion` keeps every frame of a motion event — fine on a quiet scene, ruinous on a windy hedge. `all` is a timelapse, for checking framing. |
| `camera.main_size` | The saved picture. 720p is ~120 KB and encodes comfortably; 1080p is noticeably slower on ARMv6. |
| `camera.lores_size` | What the detectors see, and the number that decides whether the board keeps up. 320×240 is a good floor. |
| `events.motion.min_area_fraction` | Higher than video mode's default: at one frame every two seconds there is no debouncing to lean on, so the frame itself has to be convincing. |
| `events.motion.consecutive_frames` | Leave at 1. Requiring two means four seconds of sustained motion before anything is looked at. |
| `stills.max_per_event` | Pictures per event. One is evidence, four is a sequence you can read, forty is a full card. |
| `events.human_detection.max_fps` | A cap on model runs per second. Keep it **above** `1 / interval_seconds`, never exactly on it — a limit that coincides with the arrival rate throttles roughly every other frame to jitter. Lower it deliberately (a quarter of the grab rate, say) only when the board cannot keep up. |
| `retention.max_stills` | The limit that bites first for images: a directory with tens of thousands of entries is slow to list on an SD card long before it is large. |
| `streaming.mjpeg_fps` | The live view can only be as fresh as the capture cadence. Above 1 it just burns the core. |

### Expected timings

Rough, on a Zero W at the default 320×240 analysis size. Measure your own:
`/api/status` reports grab counts, and the detector reports its invocations.

| Step | Zero W (ARMv6) | Zero 2 W (ARMv8) |
|---|---|---|
| Sensor read + luma slice | ~10 ms | ~5 ms |
| Motion differencing | ~15 ms | ~5 ms |
| Person classifier (96×96) | 0.5–2 s | ~80 ms |
| COCO SSD (300×300) | **seconds** — not usable | 300–600 ms |
| JPEG encode, 1280×720 | 150–300 ms | ~80 ms |

With `only_on_motion: true` (the default) the detector line is only paid when
something moved, which is why an idle stills camera is nearly free.

---

## 7. Checking it works

```bash
sudo -u pisentry /opt/pisentry/venv/bin/pisentry --config /etc/pisentry/config.yaml check
```

In stills mode this reports the mode, the capture cadence, which JPEG encoder
was found, and the stills directory — and it does **not** ask for ffmpeg, which
this profile never uses.

Then open `http://<your-pi>:8000/` and walk in front of the camera. Within a
grab or two the **Stills** tab should have a picture of you with a box drawn on
it.

### It stores nothing

In order of likelihood:

1. **`keep: human` with no working detector.** `pisentry check` fails on
   exactly this. Fix the model or set `keep: motion`.
2. **Motion never triggers.** `/api/status` → `events.motion_active` and
   `changed_fraction`. If the fraction never approaches `min_area_fraction`,
   lower it.
3. **The person model is too strict.** Lower `confidence` to 0.4 and watch
   `events.human_detection.invocations` climb in `/api/status`. Remember it is
   looking at a *greyscale* image, so scores run lower than the same scene in
   colour.
4. **Everything is being rate-limited.** `/api/status` → `stills` shows
   `skipped_policy`, `skipped_rate_limited` and `skipped_burst_cap` separately,
   so the reason is named rather than guessed.

Set `stills.heartbeat_seconds` (default: one hour in the Zero profile) and a
picture is saved on a timer regardless. A camera that has gone days without
writing anything looks exactly like a broken one; the heartbeat is how you tell
those apart.

### It is slow or hot

`vcgencmd measure_temp` and `/api/status` → `camera.dropped_frames`. Raise
`stills.interval_seconds` first — it divides everything else — then lower
`camera.lores_size`, then `camera.main_size`.

### `no JPEG encoder is available`

The camera refuses to start rather than failing on the first person it sees.
picamera2 normally brings one; if it did not:

```bash
sudo apt install -y python3-simplejpeg   # or python3-pil
```

---

## 8. What this variant does not do

* **No video.** Not slower video, none. If you want footage you want a Pi 4 and
  the default profile.
* **No sub-second reaction.** The floor on noticing anything is one
  `interval_seconds`, plus inference. It is a camera for finding out who was
  there, not a tripwire.
* **No colour in the live preview.** The preview is encoded from the greyscale
  analysis plane, because that is free — the *saved* images are colour.
* **No face recognition, no tracking, no counting.** It answers one question:
  was there a person in this picture?
