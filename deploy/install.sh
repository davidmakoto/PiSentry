#!/usr/bin/env bash
#
# PiSentry installer for Raspberry Pi OS (Bookworm or later).
#
#   sudo ./deploy/install.sh
#
# Safe to re-run: it never overwrites an existing /etc/pisentry/config.yaml or
# secrets file, and every step checks before it acts. Run it again after
# `git pull` to upgrade the code in place.
#
# What it does:
#   1. refuses to run on anything that is not a Raspberry Pi
#   2. apt-installs python3-picamera2 and (video mode only) ffmpeg
#   3. creates the pisentry system user and /var/lib/pisentry
#   4. builds /opt/pisentry/venv --system-site-packages and installs the package
#   5. seeds /etc/pisentry/config.yaml and /etc/pisentry/pisentry.env
#   6. installs, enables and starts the systemd unit
#
# On a Pi Zero it installs the STILLS variant instead: no ffmpeg, no video
# encoder, and config.zero.example.yaml as the starting configuration. That
# board cannot record 1080p H.264 continuously and a camera that crash-loops
# trying is worse than one that takes pictures. See docs/ZERO.md.
# Override the choice with PISENTRY_PROFILE=zero or PISENTRY_PROFILE=video.

set -euo pipefail

SERVICE_NAME="pisentry"
SERVICE_USER="pisentry"
SERVICE_GROUP="pisentry"
CONFIG_DIR="/etc/pisentry"
CONFIG_FILE="${CONFIG_DIR}/config.yaml"
ENV_FILE="${CONFIG_DIR}/pisentry.env"
STATE_DIR="/var/lib/pisentry"
INSTALL_DIR="/opt/pisentry"
VENV_DIR="${INSTALL_DIR}/venv"
UNIT_PATH="/etc/systemd/system/${SERVICE_NAME}.service"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "${SCRIPT_DIR}")"

# ffmpeg is appended for the video profile only; a stills camera never encodes
# video and the install is a big one to skip on a Zero's SD card.
APT_PACKAGES=(python3-picamera2 python3-venv)

# Set by detect_profile(): "video" or "zero".
PROFILE=""
EXAMPLE_CONFIG=""

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
if [ -t 1 ]; then
    BOLD=$'\033[1m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RED=$'\033[31m'; RESET=$'\033[0m'
else
    BOLD=""; GREEN=""; YELLOW=""; RED=""; RESET=""
fi

step() { printf '%s==>%s %s\n' "${BOLD}${GREEN}" "${RESET}" "$*"; }
info() { printf '    %s\n' "$*"; }
warn() { printf '%swarning:%s %s\n' "${YELLOW}" "${RESET}" "$*" >&2; }
die() { printf '%serror:%s %s\n' "${RED}" "${RESET}" "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# 1. Preconditions
# ---------------------------------------------------------------------------
require_root() {
    if [ "$(id -u)" -ne 0 ]; then
        die "this installer must run as root: sudo ${BASH_SOURCE[0]}"
    fi
}

pi_model() {
    # The device tree model is the authoritative answer; /proc/cpuinfo is the
    # fallback for kernels booted without a device tree.
    if [ -r /proc/device-tree/model ]; then
        tr -d '\0' < /proc/device-tree/model
    elif [ -r /proc/cpuinfo ]; then
        awk -F': ' '/^Model/ {print $2; exit}' /proc/cpuinfo
    fi
}

require_raspberry_pi() {
    local model
    model="$(pi_model || true)"
    if [ -n "${model}" ] && printf '%s' "${model}" | grep -qi 'raspberry pi'; then
        info "detected: ${model}"
        return 0
    fi
    if [ "${PISENTRY_FORCE_INSTALL:-0}" = "1" ]; then
        warn "not a Raspberry Pi (${model:-unknown}), continuing because PISENTRY_FORCE_INSTALL=1"
        return 0
    fi
    cat >&2 <<EOF
${RED}This does not look like a Raspberry Pi${RESET} (model: ${model:-unknown}).

PiSentry's default camera backend is picamera2, which needs a Pi CSI camera and
the packages this script installs from Raspberry Pi OS. Installing it here would
give you a service that cannot start.

To develop or try PiSentry on this machine instead, use the synthetic camera
backend -- it generates frames and encodes them with ffmpeg, so recording,
streaming, motion detection and the whole web UI run with no camera at all:

    python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
    cp config.example.yaml config.yaml
    # in config.yaml: camera.backend: synthetic, and point the paths at ./data
    .venv/bin/pisentry check
    .venv/bin/pisentry run

If you really are on a Pi and the model string above is wrong, re-run with
PISENTRY_FORCE_INSTALL=1.
EOF
    exit 1
}

detect_profile() {
    # Which of the two shapes of PiSentry this board can actually run. A Zero
    # (single core, 512 MB, and on the original Zero W no NEON at all) cannot
    # record continuously; it can take a picture every couple of seconds and
    # look for a person in it, which is what the stills profile does.
    local model
    if [ -n "${PISENTRY_PROFILE:-}" ]; then
        PROFILE="${PISENTRY_PROFILE}"
        info "profile: ${PROFILE} (from PISENTRY_PROFILE)"
    else
        model="$(pi_model || true)"
        if printf '%s' "${model}" | grep -qi 'zero'; then
            PROFILE="zero"
        else
            PROFILE="video"
        fi
        info "profile: ${PROFILE}"
    fi

    case "${PROFILE}" in
        zero)
            EXAMPLE_CONFIG="${REPO_DIR}/config.zero.example.yaml"
            info "stills mode: images only, no video encoder, ffmpeg not needed"
            ;;
        video)
            EXAMPLE_CONFIG="${REPO_DIR}/config.example.yaml"
            APT_PACKAGES+=(ffmpeg)
            ;;
        *)
            die "unknown PISENTRY_PROFILE '${PROFILE}': use 'video' or 'zero'"
            ;;
    esac
    [ -f "${EXAMPLE_CONFIG}" ] || die "missing ${EXAMPLE_CONFIG}"
}

# ---------------------------------------------------------------------------
# 2. System packages
# ---------------------------------------------------------------------------
install_packages() {
    local missing=()
    local package status
    for package in "${APT_PACKAGES[@]}"; do
        status="$(dpkg-query -W -f='${Status}' "${package}" 2>/dev/null || true)"
        if [ "${status}" != "install ok installed" ]; then
            missing+=("${package}")
        fi
    done
    if [ "${#missing[@]}" -eq 0 ]; then
        info "already installed: ${APT_PACKAGES[*]}"
        return 0
    fi
    step "Installing system packages: ${missing[*]}"
    # picamera2 is packaged by Raspberry Pi OS and is NOT pip-installable in any
    # useful form (it needs libcamera's Python bindings, which are built against
    # the system libcamera). apt is the only supported route.
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y --no-install-recommends "${missing[@]}"
}

# ---------------------------------------------------------------------------
# 3. Service account and state directories
# ---------------------------------------------------------------------------
create_service_user() {
    if ! getent group "${SERVICE_GROUP}" >/dev/null; then
        step "Creating group ${SERVICE_GROUP}"
        groupadd --system "${SERVICE_GROUP}"
    fi
    if ! id -u "${SERVICE_USER}" >/dev/null 2>&1; then
        step "Creating system user ${SERVICE_USER}"
        useradd --system \
            --gid "${SERVICE_GROUP}" \
            --home-dir "${STATE_DIR}" \
            --no-create-home \
            --shell /usr/sbin/nologin \
            --comment "PiSentry security camera" \
            "${SERVICE_USER}"
    else
        info "user ${SERVICE_USER} already exists"
    fi

    # `video` is what grants access to /dev/video*, /dev/media* and
    # /dev/dma_heap/*; without it every capture fails with EACCES. `render` is
    # only needed for a DRM/GL preview and is skipped when the group is absent.
    local group
    for group in video render; do
        if getent group "${group}" >/dev/null; then
            if ! id -nG "${SERVICE_USER}" | tr ' ' '\n' | grep -qx "${group}"; then
                step "Adding ${SERVICE_USER} to the ${group} group"
                usermod -aG "${group}" "${SERVICE_USER}"
            fi
        else
            info "no ${group} group on this system, skipping"
        fi
    done
}

create_directories() {
    step "Creating state directories under ${STATE_DIR}"
    local directory
    # `stills` is created in both profiles: it costs nothing, and it means
    # switching an existing install to mode: stills needs no second run.
    for directory in "${STATE_DIR}" "${STATE_DIR}/recordings" "${STATE_DIR}/thumbnails" \
                     "${STATE_DIR}/stills" "${STATE_DIR}/models"; do
        mkdir -p "${directory}"
        chown "${SERVICE_USER}:${SERVICE_GROUP}" "${directory}"
        chmod 0750 "${directory}"
    done

    mkdir -p "${CONFIG_DIR}"
    chown "root:${SERVICE_GROUP}" "${CONFIG_DIR}"
    chmod 0750 "${CONFIG_DIR}"
}

# ---------------------------------------------------------------------------
# 4. Virtualenv and the package itself
# ---------------------------------------------------------------------------
create_venv() {
    if [ -x "${VENV_DIR}/bin/python" ]; then
        info "virtualenv already present at ${VENV_DIR}"
        return 0
    fi
    step "Creating ${VENV_DIR} with --system-site-packages"
    mkdir -p "${INSTALL_DIR}"
    # --system-site-packages is REQUIRED, not a convenience. picamera2 and its
    # libcamera bindings come from apt into /usr/lib/python3/dist-packages; an
    # isolated venv cannot see them and `pip install picamera2` fails to build
    # (there is no wheel, and it needs the system libcamera headers). The venv
    # exists only to keep PiSentry's own PyPI dependencies out of the system
    # Python, which Bookworm marks as externally managed anyway.
    python3 -m venv --system-site-packages "${VENV_DIR}"
}

install_package() {
    step "Installing PiSentry from ${REPO_DIR}"
    [ -f "${REPO_DIR}/pyproject.toml" ] || die "no pyproject.toml in ${REPO_DIR}"
    "${VENV_DIR}/bin/pip" install --upgrade pip
    "${VENV_DIR}/bin/pip" install --upgrade "${REPO_DIR}"
    chown -R root:root "${INSTALL_DIR}"

    # pip may pull a newer numpy into the venv than the one picamera2 was built
    # against, which shadows the apt copy and breaks the camera import. Check it
    # here rather than letting the service crash-loop at 03:00.
    if ! "${VENV_DIR}/bin/python" -c 'import picamera2' >/dev/null 2>&1; then
        warn "the venv cannot import picamera2. Usually this is a numpy ABI clash:"
        warn "  sudo ${VENV_DIR}/bin/pip install 'numpy<2'"
        warn "Then check with: sudo -u ${SERVICE_USER} ${VENV_DIR}/bin/pisentry check"
    fi
}

# ---------------------------------------------------------------------------
# 5. Configuration and secrets
# ---------------------------------------------------------------------------
install_config() {
    if [ -f "${CONFIG_FILE}" ]; then
        info "keeping your existing ${CONFIG_FILE}"
    else
        step "Installing the ${PROFILE} configuration to ${CONFIG_FILE}"
        install -o root -g "${SERVICE_GROUP}" -m 0640 "${EXAMPLE_CONFIG}" "${CONFIG_FILE}"
    fi

    if [ -f "${ENV_FILE}" ]; then
        info "keeping your existing ${ENV_FILE}"
    else
        step "Creating ${ENV_FILE} for secrets (mode 0600)"
        # Read by systemd as root before privileges are dropped, so it does not
        # need to be readable by the service user -- and must not be by anyone
        # else. Secrets never belong in config.yaml, which the settings page
        # renders (redacted, but why keep them there at all).
        install -o root -g root -m 0600 /dev/null "${ENV_FILE}"
        cat > "${ENV_FILE}" <<'EOF'
# PiSentry secrets and overrides. Read by systemd (EnvironmentFile=), not by
# the service user. Mode 0600, root-owned: keep it that way.
#
# Any config key can be set here with the PISENTRY_ prefix and __ for nesting.
#
# Twilio SMS alerts (also set alerts.twilio.enabled: true in config.yaml):
#PISENTRY_ALERTS__TWILIO__ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
#PISENTRY_ALERTS__TWILIO__AUTH_TOKEN=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
EOF
        chmod 0600 "${ENV_FILE}"
    fi
}

# ---------------------------------------------------------------------------
# 6. The unit
# ---------------------------------------------------------------------------
install_unit() {
    step "Installing ${UNIT_PATH}"
    install -o root -g root -m 0644 "${SCRIPT_DIR}/${SERVICE_NAME}.service" "${UNIT_PATH}"
    systemctl daemon-reload
    systemctl enable "${SERVICE_NAME}.service"
    step "Starting ${SERVICE_NAME}"
    systemctl restart "${SERVICE_NAME}.service"
}

# ---------------------------------------------------------------------------
# 7. Report
# ---------------------------------------------------------------------------
configured_port() {
    # Ask the real config loader rather than grepping YAML, so environment
    # overrides and defaults are accounted for.
    "${VENV_DIR}/bin/python" - "${CONFIG_FILE}" <<'EOF' 2>/dev/null || echo 8000
import sys

from pisentry.config import load_config

print(load_config(sys.argv[1]).web.port)
EOF
}

lan_address() {
    hostname -I 2>/dev/null | awk '{print $1}'
}

report() {
    local port address
    port="$(configured_port)"
    address="$(lan_address)"
    [ -n "${address}" ] || address="$(hostname).local"

    printf '\n'
    if systemctl is-active --quiet "${SERVICE_NAME}.service"; then
        step "PiSentry is running: ${BOLD}http://${address}:${port}/${RESET}"
    else
        warn "the service did not come up. Look at:"
        warn "  systemctl status ${SERVICE_NAME}"
        warn "  journalctl -u ${SERVICE_NAME} -n 50 --no-pager"
    fi
    local media_line="Recordings    : ${STATE_DIR}/recordings"
    if [ "${PROFILE}" = "zero" ]; then
        media_line="Stills        : ${STATE_DIR}/stills"
    fi

    cat <<EOF

  Configuration : ${CONFIG_FILE}
  Secrets       : ${ENV_FILE}       (mode 0600, root-owned)
  ${media_line}
  Logs          : journalctl -u ${SERVICE_NAME} -f
  Self-check    : sudo -u ${SERVICE_USER} ${VENV_DIR}/bin/pisentry \\
                      --config ${CONFIG_FILE} check

  ${BOLD}There is no authentication.${RESET} Keep this on your LAN; for remote
  access use a VPN such as Tailscale or WireGuard. Do not port-forward it.
  See docs/DEPLOY.md.

EOF

    if [ "${PROFILE}" = "zero" ]; then
        # The stills profile ships with keep: human, which stores nothing at
        # all until a detector exists. Better to say so now than to let someone
        # discover an empty gallery in a week.
        cat <<EOF
  ${BOLD}One step left.${RESET} This profile keeps only frames a person was
  detected in, so it needs a model and the TFLite runtime:

      sudo ${VENV_DIR}/bin/pip install tflite-runtime
      sudo mkdir -p ${STATE_DIR}/models

  Then put a person-detection model at
  ${STATE_DIR}/models/person_detect.tflite and re-run the self-check.
  ${BOLD}docs/ZERO.md${RESET} has the download, the alternatives if
  tflite-runtime has no wheel for your board, and the timings to expect.

  Until then, set ${BOLD}stills.keep: motion${RESET} to store motion frames
  without a detector.

EOF
    fi
}

# ---------------------------------------------------------------------------
main() {
    require_root
    require_raspberry_pi
    detect_profile
    install_packages
    create_service_user
    create_directories
    create_venv
    install_package
    install_config
    install_unit
    report
}

main "$@"
