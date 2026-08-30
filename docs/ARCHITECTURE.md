# PiSentry architecture

Target: Raspberry Pi 4/5 with an official CSI camera module, on a trusted LAN.
A second target, the Pi Zero W, is served by the stills mode described below.

## Data flow

```
                        ┌──────────────────────────────┐
                        │        CameraSource          │
                        │  (picamera2 | synthetic)     │
                        └──┬───────────┬────────────┬──┘
        H.264 main stream  │           │ JPEG lores │ raw lores
                           ▼           ▼            ▼
                   SegmentRecorder  MJPEG        EventPipeline
                   (RecordingSink)  Broadcaster  (AnalysisSink)
                           │        (FrameSink)      │
              ffmpeg -c copy│             │          │ motion → human
                           ▼             ▼          ▼
                     MP4 segments   /stream.mjpg   Index events
                           │                        │
                           └────────► Index ◄───────┘   → AlertDispatcher → Twilio
                                        │
                                   FastAPI web UI
```

One capture produces three consumers so the Pi never encodes the same pixels
twice. The sensor's *main* stream is encoded to H.264 in hardware and copied to
disk without re-encoding; the *lores* stream drives both the browser preview and
the detectors.

### Stills mode (`mode: stills`)

The Pi Zero variant. Same interfaces, one consumer fewer, and the arrow that
matters points the other way — a picture is pulled when something asks for it,
rather than pushed continuously:

```
                        ┌──────────────────────────────┐
                        │         StillSource          │
                        │ (picamera2-still | synthetic)│
                        └──┬──────────────────────┬────┘
      main, RETAINED not   │                      │ lores luma
      encoded              │                      ▼
                           │              MJPEG    EventPipeline
                           │              Broadcaster (AnalysisSink)
                           │                      │ motion → human
                           │   capture_still_jpeg │
                           └──────◄── StillWriter ┘
                                       │ keep / burst / rate
                                       ▼
                                  JPEG files ──► Index stills
```

Three consequences are load-bearing:

* **No `RecordingSink` exists.** The still backends refuse one, so a stills
  install is structurally incapable of recording rather than merely configured
  not to.
* **The full-resolution frame is retained, not encoded.** The JPEG is produced
  only when the writer's policy admits it, so with `keep: human` an idle scene
  costs one memory copy per grab. It is also what makes the saved picture the
  frame the detector actually fired on: detection is asynchronous, and asking
  the sensor again would photograph a different moment.
* **The pipeline is unchanged.** Motion, promotion, alerts, the watchdog and
  the event rows are the same code and the same table in both modes. Only the
  media differs.

`Config._apply_mode` derives the backend, disables recording and raises the
analysis rate to match the capture cadence, so `mode` is the only setting an
operator has to keep consistent.

## Module contracts

Everything below is the public surface other modules may rely on. Interfaces
live in `pisentry/camera/base.py` (`CameraSource`, `RecordingSink`, `FrameSink`,
`AnalysisSink`, `EncodedChunk`, `AnalysisFrame`, `CameraStatus`), the storage
schema in `pisentry/recording/index.py`, and the wiring in
`pisentry/context.py`.

### `pisentry/camera/picamera2_source.py` — `PiCamera2Source(CameraSource)`
Real hardware. Configures a video mode with `main` (H.264 to the recording sink)
and `lores` (YUV420, for preview and analysis). Must set the encoder to repeat
SPS/PPS headers inline so every segment starts decodable. Never raises on
per-frame errors; records them in `CameraStatus.last_error`.

### `pisentry/camera/synthetic_source.py` — `SyntheticSource(CameraSource)`
Generates frames with numpy and encodes via ffmpeg. Lets the whole stack run and
be tested on a laptop or in CI with no camera attached. Must emit real H.264 that
`SegmentRecorder` can mux, and must support a scripted "moving object" so motion
detection is testable.

### `pisentry/camera/still_source.py` — `StillSource(CameraSource)`
```python
class StillSource(CameraSource):        # abstract: cadence, counters, retention
    def _open(self) -> None
    def _grab(self) -> Grab             # subclass hook: one sensor read
    def _close(self) -> None
    def capture_still_jpeg(self) -> bytes   # full-size, encoded on demand
class PiStillSource(StillSource)        # picamera2, no encoders
class SyntheticStillSource(StillSource) # numpy only, no ffmpeg
```
One thread of its own at `stills.interval_seconds` — picamera2's per-frame
callbacks are exactly the rate this mode exists not to pay for. Each grab
yields the lores luma (pushed to the analysis sink and encoded as the grey
preview) and the retained full-resolution frame. `attach_recording_sink` warns
and ignores: there is no encoded video to give it.

### `pisentry/stills/writer.py` — `StillWriter`
```python
def capture(self, kind: str, *, event_id=None, score=None, label=None,
            box=None, timestamp=None, force=False) -> Path | None
def maybe_heartbeat(self, timestamp: float | None = None) -> Path | None
def status(self) -> dict
```
A policy object first and a file writer second, because a stills camera throws
almost everything away by design. `keep`, then the per-event burst cap, then the
rate limit; each rejection is counted separately so `/api/status` names the
reason nothing is being stored. File first via `.part` + rename, index row
second — a crash between the two leaves an orphan the janitor sweeps, not a row
pointing at nothing. Never raises: it runs on the analysis thread.

### `pisentry/streaming/mjpeg.py` — `MJPEGBroadcaster` (implements `FrameSink`)
```python
MULTIPART_BOUNDARY: str
def publish_jpeg(self, jpeg: bytes, timestamp: float) -> None   # capture thread
async def stream(self) -> AsyncIterator[bytes]                  # one HTTP client
def latest(self) -> tuple[bytes, float] | None                  # single snapshot
client_count: int
```
`publish_jpeg` is called from the capture thread and must never block: hand off
to each client's `asyncio.Queue` with `loop.call_soon_threadsafe`, and drop the
oldest frame for a client that is not keeping up. Refuse clients past
`max_clients`.

### `pisentry/recording/segmenter.py` — `SegmentRecorder` (implements `RecordingSink`)
```python
def __init__(self, config: Config, index: Index)
def start(self) -> None
def stop(self) -> None            # closes and indexes the open segment
def write_chunk(self, chunk: EncodedChunk) -> None   # capture thread, non-blocking
current_segment_id: int | None    # so events can attach to the right file
def status(self) -> dict
```
One `ffmpeg` subprocess per segment, fed the H.264 elementary stream on stdin:
`ffmpeg -f h264 -use_wallclock_as_timestamps 1 -i pipe:0 -c copy -movflags +faststart out.mp4`.
Rotation happens on the **first keyframe at or after** `segment_seconds`, so
every segment starts with an IDR and plays standalone. Chunks go through a
bounded queue drained by a writer thread; the capture thread drops frames rather
than stalling the sensor. Register segments with `index.open_segment` on start
and `index.close_segment` once ffmpeg exits and the file is on disk.

### `pisentry/recording/retention.py` — `RetentionManager`
```python
def start(self) / def stop(self)   # background janitor thread
def run_once(self) -> dict         # returns what it pruned; used by tests
def status(self) -> dict
```
Deletes oldest-first until all of `max_bytes`, `max_age_days` and
`min_free_bytes` are satisfied. Never deletes the segment currently being
written. Removes the file, then `index.mark_segment_deleted`, and cleans up
orphaned thumbnails. In stills mode it prunes the `stills` table instead, with
`max_stills` as a fourth limit and the newest image always protected; a still
has no tombstone because it is created whole by a rename.

### `pisentry/events/motion.py` — `MotionDetector`
Frame differencing on the lores luma plane against a decaying background, with
threshold/area/debounce/cooldown from `MotionConfig` and support for
`exclude_zones`. Pure and synchronous — `update(frame) -> MotionResult` — so it
is testable with synthetic arrays and has no I/O.

### `pisentry/events/detector.py` — `HumanDetector`
TFLite person detection, loaded lazily. Absent model or missing runtime must
degrade to disabled with a logged warning, never crash the app. Two model
shapes are supported and discovered from the model's own output tensors: a COCO
SSD **detector** (three or four outputs, real boxes) and a whole-frame
**classifier** (one output), which is what an ARMv6 board can run — see
`docs/ZERO.md`. Input geometry, dtype and channel count are read off the model
too, so a single-channel model gets the luma plane untouched.

### `pisentry/events/pipeline.py` — `EventPipeline` (implements `AnalysisSink`)
```python
def submit_frame(self, frame: AnalysisFrame) -> None   # capture thread, non-blocking
def start(self) / def stop(self) / def status(self) -> dict
def attach_camera(self, camera: CameraSource) -> None  # for snapshot thumbnails
```
Owns the worker thread that runs motion, then (only while motion is open, if
configured) human detection. Opens an event in the index on start, patches
`ended_at`/`score`/`label` as it resolves, writes a thumbnail, links
`segment_id` from the recorder, and hands qualifying events to the dispatcher.
In stills mode it also offers every analysed frame to the `StillWriter` — once
per frame, after the event state has settled, with the detection box converted
to fractions of the frame — and skips thumbnails, since the saved image is a
better picture than a re-encode of the preview.

### `pisentry/alerts/base.py` — `AlertDispatcher`, `AlertChannel`
```python
@classmethod
def from_config(cls, config: Config, index: Index) -> AlertDispatcher
def dispatch(self, event: Event) -> None   # non-blocking; queued to a worker
def status(self) -> dict
```
Applies rate limiting (`min_interval_seconds`), `active_hours` and `alert_on`
filtering, records every attempt in the `alerts` table, and never lets a channel
failure propagate into the capture path.

### `pisentry/web/` — FastAPI app
Routes are thin: they read `request.app.state.ctx` (an `AppContext`) and call
into the components above. See `docs/API.md`.

## Threading model

| Thread | Owner | Rule |
|---|---|---|
| capture | `CameraSource` | Never blocks. All sinks hand off to a queue. |
| still capture | `StillSource` | Stills mode only. Fixed cadence, no drift; a failed grab backs off and continues. |
| segment writer | `SegmentRecorder` | Only thread that touches ffmpeg stdin. |
| analysis | `EventPipeline` | Drops frames under load; detectors are rate-limited. |
| janitor | `RetentionManager` | Periodic; file deletion + index tombstones. |
| alert worker | `AlertDispatcher` | Network I/O only. |
| asyncio loop | uvicorn | Serves HTTP; never does blocking I/O inline. |

`Index` is safe across all of them (WAL, per-thread connections, serialised
writes).

## Security posture

There is no authentication. The web UI binds to the LAN and is intended to sit
behind a VPN (Tailscale/WireGuard) if you need it off-site. Twilio credentials
come from the environment, never from `config.yaml`. See `docs/DEPLOY.md`.
