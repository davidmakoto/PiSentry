"""Encoding a numpy image to JPEG, without adding a dependency to do it.

In video mode nothing needs this: the Pi's hardware blocks encode both the
recording and the preview, and PiSentry only ever moves the resulting bytes. A
stills camera is the opposite -- the JPEG *is* the product -- and it has to make
one from an array the ISP handed over.

Rather than pull in an imaging library, this module binds whichever of three
encoders is already present, in ascending order of cost:

``simplejpeg``  a thin libjpeg-turbo wrapper; a picamera2 dependency, so it is
                on every Raspberry Pi OS image that can run this at all.
``PIL``         Pillow. Also present on Raspberry Pi OS, and what picamera2
                itself falls back to.
``cv2``         OpenCV, which some installs already carry for the timestamp
                overlay.

If none of them is importable the camera says so at ``start()`` with an install
line, instead of failing on the first person it sees at 03:00.

Colour order is a parameter because the Pi's ISP does not hand back what its
format name suggests: a picamera2 stream configured ``RGB888`` yields arrays
whose channels are in **BGR** order (the name describes the packed byte layout,
which is little-endian). Getting this wrong is not a crash, it is a fortnight
of blue-skinned intruders, so the caller states the order it actually has and
this module converts.
"""

from __future__ import annotations

import io
import logging
import threading
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

INSTALL_HINT = (
    "install one of them with: sudo apt install -y python3-simplejpeg  (or python3-pil)"
)

#: Resolved once, on first use. ``None`` means "not looked yet"; a bound
#: encoder is a ``(name, callable)`` pair and ``("", None)`` means none exist.
_ENCODER: tuple[str, Any] | None = None
_ENCODER_LOCK = threading.Lock()


class JpegEncodeError(RuntimeError):
    """No JPEG encoder is available, or one failed on this image."""


def _normalise(image: np.ndarray, order: str) -> tuple[np.ndarray, str]:
    """Return a contiguous uint8 array plus the colour space it is in.

    Accepts what the two still backends actually produce: a 2-D luma plane, a
    3-channel colour image in either order, or a single-channel 3-D array.
    """
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim == 2:
        return np.ascontiguousarray(array), "GRAY"
    if array.ndim != 3 or array.shape[2] != 3:
        raise JpegEncodeError(f"cannot encode an image of shape {array.shape}")
    colourspace = "BGR" if order.upper() == "BGR" else "RGB"
    return np.ascontiguousarray(array), colourspace


def _bind_simplejpeg() -> Any:
    import simplejpeg  # type: ignore[import-not-found]

    def encode(array: np.ndarray, colourspace: str, quality: int) -> bytes:
        data = array[:, :, np.newaxis] if array.ndim == 2 else array
        return simplejpeg.encode_jpeg(data, quality=quality, colorspace=colourspace)

    return encode


def _bind_pil() -> Any:
    from PIL import Image  # type: ignore[import-not-found]

    def encode(array: np.ndarray, colourspace: str, quality: int) -> bytes:
        if colourspace == "BGR":
            array = array[:, :, ::-1]
        image = Image.fromarray(array, mode="L" if array.ndim == 2 else "RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        return buffer.getvalue()

    return encode


def _bind_cv2() -> Any:
    import cv2  # type: ignore[import-not-found]

    def encode(array: np.ndarray, colourspace: str, quality: int) -> bytes:
        # cv2.imencode wants BGR for colour, which is the one case where the
        # ISP's byte order needs no conversion at all.
        if colourspace == "RGB":
            array = array[:, :, ::-1]
        ok, buffer = cv2.imencode(".jpg", array, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:  # pragma: no cover - only for a malformed array
            raise JpegEncodeError("cv2.imencode refused the image")
        return bytes(buffer)

    return encode


def _encoder() -> tuple[str, Any]:
    """Bind the first available encoder. Cached, and never raises on import."""
    global _ENCODER
    if _ENCODER is not None:
        return _ENCODER
    with _ENCODER_LOCK:
        if _ENCODER is not None:  # pragma: no cover - lost the race, fine
            return _ENCODER
        for name, binder in (
            ("simplejpeg", _bind_simplejpeg),
            ("pil", _bind_pil),
            ("cv2", _bind_cv2),
        ):
            try:
                _ENCODER = (name, binder())
            except Exception:  # noqa: BLE001 - try the next one
                log.debug("JPEG encoder %s is unavailable", name, exc_info=True)
                continue
            log.info("JPEG encoder: %s", name)
            return _ENCODER
        _ENCODER = ("", None)
        return _ENCODER


def encoder_name() -> str | None:
    """Name of the bound encoder, or ``None`` when there is none.

    Reported in ``CameraStatus.extra`` so an operator can see which one a board
    ended up using without reading the log.
    """
    name, encode = _encoder()
    return name if encode is not None else None


def encode_jpeg(image: np.ndarray, quality: int = 80, *, order: str = "RGB") -> bytes:
    """Encode ``image`` as a JPEG.

    ``image`` is a 2-D luma plane or an ``(h, w, 3)`` colour image; ``order``
    says whether those three channels are ``RGB`` or ``BGR`` (see the module
    docstring -- picamera2's ``RGB888`` is ``BGR``).
    """
    name, encode = _encoder()
    if encode is None:
        raise JpegEncodeError(f"no JPEG encoder is available ({INSTALL_HINT})")
    array, colourspace = _normalise(image, order)
    try:
        return encode(array, colourspace, int(quality))
    except JpegEncodeError:
        raise
    except Exception as exc:  # noqa: BLE001 - one message, whichever backend
        raise JpegEncodeError(f"{name} could not encode a {array.shape} image: {exc}") from exc
