# Deploying PiSentry on a Raspberry Pi

From a bare Pi to a camera recording on your LAN. Roughly 20 minutes, most of it
waiting for `apt`.

> **On a Pi Zero, read [ZERO.md](ZERO.md) instead.** That board runs the stills
> variant — images only, no video encoder — and the installer switches to it
> automatically. Hardware setup and the security rules below apply to both.

> ### ⚠️ Read this before you expose anything
>
> **PiSentry has no authentication.** Anyone who can reach the port can watch the
> live stream and download every recording. It is built to sit on a trusted LAN
> behind a VPN. **Never port-forward it and never put it in a DMZ.**
> See [Security](#security) — it is the section that matters most.

---

## 1. What you need

| | |
|---|---|
| **Board** | Raspberry Pi 4 (2 GB+) or Pi 5. A Pi Zero cannot record continuously — run the stills variant there instead: [ZERO.md](ZERO.md). |
| **Camera** | Any official CSI module: Camera Module 3 (imx708), Module 2 (imx219), HQ (imx477), or their NoIR variants. USB webcams are not supported by the picamera2 backend. |
| **Cable** | Pi 4: the 15-pin ribbon in the camera box. **Pi 5: you need a 15-pin-to-22-pin adapter cable** — the connectors are narrower and the box cable will not fit. |
| **Storage** | A good A2 microSD works, but continuous recording writes constantly. A USB SSD roughly doubles the card's life expectancy and is strongly recommended for 24/7 use. |
| **OS** | Raspberry Pi OS Bookworm (64-bit) or later. |
| **Power** | The official supply. Undervoltage shows up as dropped frames long before it shows up as a crash. |

---

## 2. Hardware setup

### Seat the ribbon cable

Do this with the Pi **powered off and unplugged**. The CSI connector is a
zero-insertion-force socket: never force the cable.

1. Pull the connector's plastic latch straight up (Pi 4) or straight out
   (Pi 5) — a couple of millimetres, gently, from both ends at once.
2. Slide the ribbon in fully, square to the socket.
3. Push the latch back down until it clicks.

**Orientation is the thing people get wrong.** The cable is not symmetric:

- **At the Pi:** the *silver contacts* face the **HDMI ports**. The blue
  stiffener faces the Ethernet/USB side.
- **At the camera module:** the *silver contacts* face the **camera's circuit
  board** — the blue stiffener faces up, the same side as the lens.

On a Pi 5, use the port labelled **CAM/DISP 0** (either works, but the config
and every error message below assume camera 0).

A backwards or half-seated cable does not damage anything; it just makes the
camera invisible. If `--list-cameras` below finds nothing, reseat it before you
change any software.

### Enable the camera

On Bookworm the camera stack is enabled by default and official modules are
auto-detected. Confirm that `/boot/firmware/config.txt` contains:

```ini
camera_auto_detect=1
```

If you edit it, `sudo reboot`. On the older Bullseye release the file is
`/boot/config.txt`; do **not** enable "Legacy Camera" in `raspi-config` — that
switches off the libcamera stack picamera2 needs.

### Check the camera before installing anything

```bash
rpicam-hello --list-cameras        # Bookworm and later
libcamera-hello --list-cameras     # Bullseye (same tool, older name)
```

You should see your sensor:

```
Available cameras
-----------------
0 : imx708 [4608x2592 10-bit RGGB] (/base/axi/pcie@120000/rp1/i2c@88000/imx708@1a)
```

Then capture five seconds to prove the whole path works. Headless (`-n`
suppresses the preview window):

```bash
rpicam-hello -t 5000 -n
rpicam-jpeg -n -o /tmp/test.jpg && ls -l /tmp/test.jpg
```

If that works, PiSentry will work. If it does not, fix it here — see
[Camera not detected](#camera-not-detected). Don't use `vcgencmd get_camera`:
it reports the legacy stack and says `detected=0` on a perfectly working
libcamera system.

---

## 3. Install

### With the script (recommended)

```bash
sudo apt update && sudo apt install -y git
git clone https://github.com/davidmakoto/cc6.git pisentry
cd pisentry
sudo ./deploy/install.sh
```

It is idempotent — re-run it after `git pull` to upgrade in place. It will:

1. refuse to run on anything that is not a Pi (and point you at the synthetic
   backend for development);
2. `apt install python3-picamera2 python3-venv ffmpeg`;
3. create the `pisentry` system user, add it to `video` (and `render`), and
   create `/var/lib/pisentry/{recordings,thumbnails,models}`;
4. build `/opt/pisentry/venv` **with `--system-site-packages`** and install the
   package into it;
5. install `config.example.yaml` to `/etc/pisentry/config.yaml` **only if that
   file does not already exist**, and create `/etc/pisentry/pisentry.env`
   (mode 0600, root-owned) for secrets;
6. install, enable and start `pisentry.service`, then print the LAN URL.

Your existing config and secrets are never overwritten.

### Manually

The same steps, if you would rather see each one:

```bash
# 1. System packages. picamera2 comes from apt, NOT pip: it needs libcamera's
#    Python bindings, which are built against the system libcamera. There is no
#    usable wheel, and `pip install picamera2` will fail.
sudo apt update
sudo apt install -y --no-install-recommends python3-picamera2 python3-venv ffmpeg

# 2. Service account, with access to the camera device nodes.
sudo groupadd --system pisentry
sudo useradd --system --gid pisentry --home-dir /var/lib/pisentry \
     --no-create-home --shell /usr/sbin/nologin pisentry
sudo usermod -aG video,render pisentry

# 3. State directories.
sudo mkdir -p /var/lib/pisentry/{recordings,thumbnails,models}
sudo chown -R pisentry:pisentry /var/lib/pisentry
sudo chmod 0750 /var/lib/pisentry

# 4. Virtualenv. --system-site-packages is REQUIRED so the venv can see the
#    apt-installed picamera2 and libcamera bindings.
sudo mkdir -p /opt/pisentry
sudo python3 -m venv --system-site-packages /opt/pisentry/venv
sudo /opt/pisentry/venv/bin/pip install --upgrade pip
sudo /opt/pisentry/venv/bin/pip install .

# 5. Configuration and secrets.
sudo mkdir -p /etc/pisentry && sudo chown root:pisentry /etc/pisentry
sudo chmod 0750 /etc/pisentry
sudo install -o root -g pisentry -m 0640 config.example.yaml /etc/pisentry/config.yaml
sudo install -o root -g root -m 0600 /dev/null /etc/pisentry/pisentry.env

# 6. The service.
sudo install -m 0644 deploy/pisentry.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now pisentry
```

---

## 4. Configure

Everything lives in `/etc/pisentry/config.yaml`
([annotated example](../config.example.yaml)). The settings worth looking at on
day one:

```yaml
camera:
  main_size: [1920, 1080]   # drop to [1280, 720] to roughly halve storage
  fps: 15                   # 15 is plenty for a security camera
  bitrate: 4000000          # ~1.8 GB/hour
  rotation: 0               # 180 if the camera is mounted upside down
  # vflip / hflip for a mirror-mounted module

recording:
  segment_seconds: 300      # shorter = finer-grained deletion, faster seeking

retention:
  max_bytes: 64GB           # set below your free space
  max_age_days: 14
  min_free_bytes: 2GB       # the janitor keeps at least this much free

events:
  motion:
    min_area_fraction: 0.008  # raise if leaves and shadows keep triggering
    exclude_zones: []         # mask a road or a neighbour's window
```

`exclude_zones` are **fractions of the frame**, `[x, y, width, height]`, each
0.0–1.0 — so they survive a resolution change. To ignore the left third and a
strip along the top:

```yaml
    exclude_zones:
      - [0.0, 0.0, 0.33, 1.0]
      - [0.0, 0.0, 1.0, 0.15]
```

Any setting can also be overridden from the environment with the `PISENTRY_`
prefix and `__` for nesting — `PISENTRY_WEB__PORT=9000`. That is how secrets get
in; see [Twilio](#sms-alerts-with-twilio).

Apply changes with `sudo systemctl restart pisentry`.

---

## 5. Verify

`pisentry check` validates the config, probes the camera, and reports storage.
Run it **as the service user**, so it exercises the same permissions the service
will have:

```bash
sudo systemctl stop pisentry     # only one process can own the sensor
sudo -u pisentry /opt/pisentry/venv/bin/pisentry \
     --config /etc/pisentry/config.yaml check
sudo systemctl start pisentry
```

```
config       : OK (/etc/pisentry/config.yaml)
camera       : backend=picamera2 main=(1920, 1080) lores=(640, 360) fps=15
ffmpeg       : OK
storage      : OK /var/lib/pisentry/recordings (48.2 GiB free of 58.1 GiB)
capture      : OK model=imx708 backend=picamera2
detection    : disabled
alerts       : twilio disabled

result       : OK
```

It exits non-zero if anything failed, so it works in a health check.
`pisentry config` prints the effective settings (secrets redacted) — useful for
confirming that an environment override actually landed.

Then:

```bash
systemctl status pisentry
journalctl -u pisentry -f
curl -s localhost:8000/healthz
```

---

## 6. View it

```bash
hostname -I | awk '{print $1}'
```

Open `http://<that address>:8000/` (or `http://raspberrypi.local:8000/` if mDNS
works on your network).

- **`/`** — live view, health, recent events
- **`/recordings`** — browse by day, scrub, jump to event marks
- **`/events`** — filter by type and day
- **`/settings`** — the effective config, read-only, secrets redacted

The live stream is a plain MJPEG endpoint, so it also embeds directly:
`<img src="http://<pi>:8000/stream.mjpg">`. See [API.md](API.md).

---

## 7. Human detection (optional)

Off by default. It classifies an open motion event as a person, which is what
makes SMS alerts tolerable — motion alone fires on every cat and headlight.

Budget roughly **60–90 ms per inference** on a Pi 4 CPU with two threads. With
`only_on_motion: true` (keep it), an idle scene costs nothing at all.

### Install the runtime

```bash
sudo /opt/pisentry/venv/bin/pip install tflite-runtime
```

This is the small standalone interpreter, a few MB — the full `tensorflow`
package is *not* needed (though PiSentry will use it if it happens to be
installed). If there is no wheel for your Python/architecture, PiSentry logs one
warning and carries on with motion-only detection; nothing crashes.

### Download the model

The standard quantised COCO SSD MobileNet v1:

```bash
sudo mkdir -p /var/lib/pisentry/models
cd /var/lib/pisentry/models
sudo curl -fsSLO https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
sudo unzip coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip   # -> detect.tflite, labelmap.txt
sudo rm coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
sudo chown -R pisentry:pisentry /var/lib/pisentry/models
```

That gives `detect.tflite` (300×300 uint8 input, ~4 MB) and `labelmap.txt`.

A slightly more accurate alternative with the same output layout:

```bash
sudo curl -fsSL -o ssd_mobilenet_v2_coco.tflite \
  https://github.com/google-coral/test_data/raw/master/ssd_mobilenet_v2_coco_quant_postprocess.tflite
sudo curl -fsSL -o coco_labels.txt \
  https://raw.githubusercontent.com/google-coral/test_data/master/coco_labels.txt
```

### Turn it on

```yaml
events:
  human_detection:
    enabled: true
    model_path: /var/lib/pisentry/models/detect.tflite
    labels_path: /var/lib/pisentry/models/labelmap.txt
    confidence: 0.45        # see the note below
    only_on_motion: true    # keep this true: it is what makes it affordable
    max_fps: 2.0            # cap on inferences per second
    num_threads: 2          # 2 on a Pi 4; 3-4 on a Pi 5
```

```bash
sudo systemctl restart pisentry
curl -s localhost:8000/api/status | jq .events.human_detection
```

`{"enabled": true, "available": true, ...}` means it loaded. If `available` is
`false`, `reason` says why — a missing file, a missing runtime — and the
dashboard shows it as a degraded banner. Motion detection and recording are
unaffected either way.

**Tune `confidence` *down*, not up.** The detector sees the camera's luma plane,
so the model gets a greyscale image replicated across three channels. COCO SSD
copes, but scores run lower than the same scene in colour. 0.4–0.5 is a sensible
range; start at 0.45 and watch `score` on the events page.

---

## 8. SMS alerts with Twilio (optional)

```bash
sudo /opt/pisentry/venv/bin/pip install 'twilio>=9'
```

Put the **policy** in `config.yaml`:

```yaml
alerts:
  twilio:
    enabled: true
    from_number: "+15550001111"      # your Twilio number
    to_numbers: ["+15552223333"]
    alert_on: [human]                # [motion] is very chatty
    min_interval_seconds: 300        # at most one text every 5 minutes
    active_hours: [22, 7]            # overnight only; omit for always
```

Put the **credentials** in `/etc/pisentry/pisentry.env` — never in
`config.yaml`:

```bash
sudo tee -a /etc/pisentry/pisentry.env >/dev/null <<'EOF'
PISENTRY_ALERTS__TWILIO__ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
PISENTRY_ALERTS__TWILIO__AUTH_TOKEN=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
EOF
sudo chmod 0600 /etc/pisentry/pisentry.env
sudo chown root:root /etc/pisentry/pisentry.env
sudo systemctl restart pisentry
```

That file is read by systemd as root, before privileges are dropped, so it never
needs to be readable by the service user. `config.yaml`, by contrast, is
rendered on the settings page (redacted, but there is no reason to keep secrets
there), gets copied into backups, and ends up in git the first time someone
version-controls their configuration.

`alert_on: [human]` requires human detection to be working — without it, events
never get promoted past `motion` and you will get no alerts at all.

Check the result:

```bash
curl -s localhost:8000/api/status | jq .alerts
curl -s localhost:8000/api/alerts | jq
```

Every attempt is recorded, including the ones deliberately not sent:
`sent`, `failed`, or `suppressed` with a reason such as
`outside active hours 22:00-07:00` or `rate limited, 214s until next alert`.
That log is the answer to "why didn't I get a text?".

---

## 9. Troubleshooting

### Camera not detected

`rpicam-hello --list-cameras` prints nothing, or the log says
`camera: no cameras available`.

```bash
sudo systemctl stop pisentry     # the service holds the sensor exclusively
rpicam-hello --list-cameras
dmesg | grep -iE 'imx|unicam|csi|rp1'
grep -E 'camera_auto_detect|dtoverlay|start_x' /boot/firmware/config.txt
```

In order of how often it is the cause:

1. **The ribbon.** Reseat both ends with the Pi powered off. Contacts toward the
   HDMI ports at the Pi, toward the camera's board at the module. It is the
   cause far more often than anything else.
2. **The wrong cable on a Pi 5.** The 15-pin cable in the camera box does not
   fit a Pi 5's 22-pin CAM/DISP port. You need the adapter cable.
3. **`camera_auto_detect=0`**, or a leftover `start_x=1` from the legacy stack.
   Set `camera_auto_detect=1`, remove `start_x`, reboot.
4. **A third-party or older module** that auto-detect misses: add the explicit
   overlay to `/boot/firmware/config.txt` (`dtoverlay=imx219`, `imx477`,
   `imx708`, …) and reboot.
5. **Stale OS.** `sudo apt update && sudo apt full-upgrade` then reboot. Support
   for newer sensors arrives through kernel and libcamera updates.

If `rpicam-hello` works but PiSentry does not, it is a permissions problem, not
a hardware one — see the next section.

### Permission denied on /dev/video*

The log shows `PermissionError: [Errno 13] ... '/dev/video0'` or the camera
opens for your user but not for the service.

```bash
id pisentry                       # must list "video"
ls -l /dev/video0 /dev/media0
ls -l /dev/dma_heap/
```

- **Not in the `video` group:** `sudo usermod -aG video pisentry`, then
  `sudo systemctl restart pisentry`. Group membership is fixed at process start,
  so a restart is mandatory — `usermod` alone changes nothing for a running
  service.
- **`/dev/dma_heap` missing or root-only:** Raspberry Pi OS ships a udev rule
  giving it group `video`. On a hand-rolled image you may need to add one:
  ```
  # /etc/udev/rules.d/99-pisentry-dma.rules
  SUBSYSTEM=="dma_heap", GROUP="video", MODE="0660"
  ```
  then `sudo udevadm control --reload && sudo udevadm trigger`.
- **The unit's device allow-list.** `deploy/pisentry.service` lists the device
  nodes the service may touch, which turns systemd's policy into
  deny-by-default. A node that is not listed fails with `EACCES`/`ENODEV` and no
  other clue. If capture works by hand but not under systemd, comment out the
  whole `DeviceAllow=` block, `daemon-reload`, restart, and see if that was it —
  then add the missing node back rather than leaving it open.
- **`PrivateDevices=yes`** added to the unit by a well-meaning hardening guide
  removes `/dev/video*` entirely. The shipped unit explains, inline, which
  options must stay off and why.

### The disk is filling up

```bash
df -h /var/lib/pisentry
du -sh /var/lib/pisentry/recordings
curl -s localhost:8000/api/status | jq '{retention, disk}'
```

- Check `retention.running` is `true` and `retention.last_run_at` is recent. If
  `enabled` is false, nothing is ever deleted.
- The janitor prunes oldest-first until **all three** of `max_bytes`,
  `max_age_days` and `min_free_bytes` are satisfied. Set `max_bytes` below your
  actual free space; it does not know about anything else sharing the volume.
- It only manages `recording.directory`. Files you dropped there yourself, or
  footage left over from an older path, are never touched.
- To store less in the first place: lower `camera.bitrate`, drop `main_size` to
  `[1280, 720]`, or lower `camera.fps`. Bitrate is the big lever —
  4 Mbit/s is about 1.8 GB per hour, or 43 GB a day.
- Continuous recording is hard on an SD card. For 24/7 use, put the recordings
  on a USB SSD, and remember to add the mount point to `ReadWritePaths=` in the
  unit — under `ProtectSystem=strict` every write outside `/var/lib/pisentry`
  fails with `EROFS`:
  ```
  sudo systemctl edit pisentry
  # [Service]
  # ReadWritePaths=/mnt/ssd/pisentry
  ```

### The night image is unusable

An ordinary camera module has an IR filter and simply cannot see in the dark.

- **Use a NoIR module** plus an IR illuminator. Without illumination, NoIR in a
  genuinely dark room gets you nothing either.
- **Point libcamera at the NoIR tuning file** — without it the white balance is
  badly wrong and the image comes out pink:
  ```yaml
  camera:
    tuning_file: /usr/share/libcamera/ipa/rpi/vc4/imx219_noir.json   # Pi 4
    # tuning_file: /usr/share/libcamera/ipa/rpi/pisp/imx708_noir.json  # Pi 5
  ```
  List what your OS actually ships with `ls /usr/share/libcamera/ipa/rpi/*/` and
  pick the `*_noir.json` matching your sensor. Pi 4 uses the `vc4` directory,
  Pi 5 the `pisp` one.
- **Lower `camera.fps`** to 10 or 8. A longer frame interval lets the sensor use
  a longer exposure, which is worth more at night than any other setting.
- **Retune motion for the dark.** Sensor noise at high gain looks like motion:
  raise `events.motion.pixel_threshold` (30–40) and `min_area_fraction` until
  the false events stop. Do not chase this by disabling motion detection.

### High CPU / the Pi runs hot

```bash
top -b -n1 | head -15
vcgencmd measure_temp
curl -s localhost:8000/api/status | jq '{viewers, events: .events.frames_analysed}'
```

Recording itself is nearly free on a Pi 4 — H.264 comes out of the hardware
encoder and is muxed with `-c copy`, never re-encoded. The CPU goes to MJPEG
preview and detection. In the order that helps most:

1. **`streaming.mjpeg_fps: 5`** (from 10). Every connected viewer costs a JPEG
   encode per frame; this is usually the whole problem.
2. **`streaming.mjpeg_quality: 60`** and **`streaming.max_clients: 2`**.
3. **`camera.lores_size: [480, 270]`** (from `[640, 360]`). The lores stream
   feeds both the preview and the detectors, so this one helps twice.
4. **`events.motion.analysis_fps: 3`** (from 5).
5. **Human detection:** keep `only_on_motion: true` and lower `max_fps` to 1.0.
6. Note that a **Pi 5 has no hardware H.264 encoder**, so it encodes in
   software — on a Pi 5, dropping `main_size` or `fps` matters much more.

Also check `vcgencmd get_throttled`; a non-zero result means undervoltage or
thermal throttling, and no software setting will fix a marginal power supply.

### The live stream is choppy or keeps dropping

The MJPEG broadcaster deliberately drops the oldest frame for a viewer that
cannot keep up, rather than stalling capture for everyone. Choppiness in the
browser is normally the network, not the Pi.

- **Wi-Fi.** 1080p-derived MJPEG at 10 fps is a few Mbit/s per viewer. Ethernet
  fixes this outright; if you must use Wi-Fi, prefer 5 GHz.
- **Too many viewers.** Check `viewers` in `/api/status` against
  `streaming.max_clients`. Past the limit new viewers get a `503`, not a slot.
  Every open dashboard tab counts, including forgotten ones on a phone.
- **Lower the load per viewer:** `mjpeg_fps`, `mjpeg_quality`, `lores_size`.
- **`client_queue_size: 1`** trades smoothness for latency — good for a door
  camera you glance at, bad for watching something move.
- **A buffering reverse proxy.** The endpoint already sends
  `X-Accel-Buffering: no`; with nginx also set `proxy_buffering off;`.
- For a dashboard that only needs a picture every few seconds, poll
  `/snapshot.jpg` instead of holding a stream open. It is served from the last
  broadcast frame and costs the sensor nothing.

### The service will not start

```bash
systemctl status pisentry
journalctl -u pisentry -n 100 --no-pager
```

- **A config error** shows as a pydantic validation message naming the field.
  Check it with `sudo -u pisentry /opt/pisentry/venv/bin/pisentry --config /etc/pisentry/config.yaml config`.
- **`Address already in use`** — something else has port 8000
  (`sudo ss -lntp | grep 8000`). Change `web.port`. Note that a port below 1024
  also needs `AmbientCapabilities=CAP_NET_BIND_SERVICE` in the unit.
- **`ModuleNotFoundError: No module named 'picamera2'`** — the venv was built
  without `--system-site-packages`. Delete `/opt/pisentry/venv` and re-run the
  installer.
- **picamera2 imports but fails oddly** — usually a numpy ABI clash, where pip
  pulled a newer numpy into the venv than the apt picamera2 was built against.
  `sudo /opt/pisentry/venv/bin/pip install 'numpy<2'` and restart.
- **`Read-only file system`** — you moved a path outside `/var/lib/pisentry`
  without adding it to `ReadWritePaths=`.

---

## Security

PiSentry has **no login, no users, and no TLS**. This is deliberate: a password
box bolted onto a camera feed is security theatre, and the real answer is a VPN,
which gives you actual authentication and encryption for every service on the
Pi at once.

**What that means in practice:**

- **Keep it on your LAN.** Anyone who can reach `http://<pi>:8000/` can watch
  the live stream, download every recording, and read your configuration
  (credentials excepted — those are redacted).
- **Never port-forward it.** Not on 8000, not on 443, not "just for a week".
  A camera exposed to the internet is found by scanners within hours.
- **Turn off UPnP on your router** so nothing forwards the port on your behalf.
- **For remote access, use a VPN.**
  [Tailscale](https://tailscale.com) is the easiest — install it on the Pi and
  on your phone, and `http://<tailscale-name>:8000/` works from anywhere with no
  firewall changes and no open ports:
  ```bash
  curl -fsSL https://tailscale.com/install.sh | sh
  sudo tailscale up
  ```
  WireGuard on the router is the equivalent do-it-yourself option.
- **Bind narrowly if you can.** `web.host: 127.0.0.1` plus a VPN interface, or a
  specific LAN address, beats `0.0.0.0`. PiSentry logs a warning at startup when
  it binds to a non-private address.
- **Firewall the port to your LAN** as a second line of defence:
  ```bash
  sudo ufw allow from 192.168.1.0/24 to any port 8000 proto tcp
  sudo ufw enable
  ```
- **Treat the recordings as sensitive.** They are unencrypted MP4s in
  `/var/lib/pisentry/recordings`, readable by the `pisentry` user. Anyone with
  shell access to the Pi has your footage.
- **Keep credentials out of `config.yaml`.** They belong in
  `/etc/pisentry/pisentry.env` (mode 0600, root-owned), which systemd reads
  before dropping privileges.
- **Consider a separate VLAN or guest network** for cameras, and keep the Pi
  updated: `sudo apt update && sudo apt full-upgrade`.

The systemd unit runs the service as an unprivileged user with no capabilities,
a read-only filesystem, a private `/tmp` and an explicit device allow-list — so
a compromise of the web layer is contained. That hardening protects the *host*.
It does nothing about the fact that the API itself is unauthenticated, which is
why the network boundary is the one that matters.

---

## Appendix: useful commands

```bash
# Service
sudo systemctl {status,restart,stop} pisentry
journalctl -u pisentry -f                    # follow
journalctl -u pisentry --since '1 hour ago'  # recent history
sudo systemctl edit pisentry                 # local overrides, survives upgrades

# Health
curl -s localhost:8000/healthz | jq
curl -s localhost:8000/api/status | jq '{degraded, disk, viewers}'
sudo -u pisentry /opt/pisentry/venv/bin/pisentry -c /etc/pisentry/config.yaml check

# Storage
df -h /var/lib/pisentry
ls -lh /var/lib/pisentry/recordings | tail

# Upgrade
cd ~/pisentry && git pull && sudo ./deploy/install.sh

# Uninstall
sudo systemctl disable --now pisentry
sudo rm /etc/systemd/system/pisentry.service && sudo systemctl daemon-reload
sudo rm -rf /opt/pisentry /etc/pisentry
# recordings and the index survive in /var/lib/pisentry until you remove it
```
