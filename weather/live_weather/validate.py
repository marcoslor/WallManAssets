"""Checks every output must pass before anything is published."""
from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image

from . import storms, wind


class InvalidOutput(ValueError):
    pass


def _check(cond: bool, what: str) -> None:
    if not cond:
        raise InvalidOutput(what)


def _is_baseline_jpeg(data: bytes) -> bool:
    """True if the first frame header is SOF0 (baseline DCT)."""
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            return False
        marker = data[i + 1]
        if marker == 0xC0:
            return True
        if marker in (0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            return False
        length = int.from_bytes(data[i + 2:i + 4], "big")
        i += 2 + length
    return False


def decode_wind(data: bytes) -> np.ndarray:
    """Decode a wind JPEG to float RGB in [0, 1], checking its container."""
    _check(data[:3] == b"\xff\xd8\xff", "not a JPEG")
    _check(_is_baseline_jpeg(data), "JPEG is not baseline")
    with Image.open(io.BytesIO(data)) as im:
        _check(im.format == "JPEG", "not a JPEG")
        _check(im.size == (wind.WIDTH, wind.HEIGHT), "wrong dimensions")
        _check(im.mode == "RGB", "not RGB")
        im.load()
        return np.asarray(im, dtype=np.float64) / 255.0


def zonal_mean(channel: np.ndarray, lat_lo: float, lat_hi: float) -> float:
    h = channel.shape[0]
    lats = 90.0 - np.arange(h) * (180.0 / (h - 1))
    rows = (lats >= lat_lo) & (lats <= lat_hi)
    return float(channel[rows].mean())


def gap_luminance_min(rgb: np.ndarray) -> float:
    """Minimum luminance after the app's 1/5 bilinear downscale. The app's
    ImageGapFinder rejects an image with empty (luminance <= 0.05) regions."""
    im = Image.fromarray(np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8), "RGB")
    small = np.asarray(im.resize((rgb.shape[1] // 5, rgb.shape[0] // 5), Image.BILINEAR),
                       dtype=np.float64) / 255.0
    lum = 0.3 * small[..., 0] + 0.59 * small[..., 1] + 0.11 * small[..., 2]
    return float(lum.min())


def validate_wind(data: bytes, level: int) -> dict:
    rgb = decode_wind(data)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # R/G carry a unit vector: decoded length ~1 almost everywhere.
    length = 2.0 * np.hypot(r - 0.5, g - 0.5)
    _check(0.9 <= float(np.median(length)) <= 1.1, "R/G are not a unit direction vector")
    # B is speed normalised to the field maximum (1.0 at one cell; JPEG blurs
    # that peak a little, the originals decode to 1.0 and 0.988).
    _check(float(b.max()) >= 0.8, "B is not normalised to the maximum speed")
    _check(gap_luminance_min(rgb) > 0.05, "image would be rejected by the app's gap finder")
    # Climatological fingerprints that hold in every season: Southern Ocean
    # westerlies at both levels; trade-wind easterlies at 1000 hPa.
    southern_westerlies = zonal_mean(r, -60, -40)
    _check(southern_westerlies > 0.6, "no Southern Ocean westerlies (orientation?)")
    report = {"southern_westerlies_R": round(southern_westerlies, 3)}
    if level == 1000:
        trades = (zonal_mean(r, 5, 20) + zonal_mean(r, -20, -5)) / 2
        _check(trades < 0.45, "no trade-wind easterlies (orientation?)")
        report["trades_R"] = round(trades, 3)
    return report


def validate_storms(data: bytes) -> dict:
    try:
        points = storms.decode_locations(data)
    except ValueError as e:
        raise InvalidOutput(f"storm_locations does not parse: {e}") from None
    _check(storms.MIN_POINTS <= len(points) <= storms.MAX_POINTS, "storm count out of bounds")
    for lat, lng in points:
        _check(math.isfinite(lat) and math.isfinite(lng), "non-finite storm coordinate")
        _check(-storms.MAX_ABS_LAT <= lat <= storms.MAX_ABS_LAT, "storm latitude out of range")
        _check(-180.0 <= lng < 180.0, "storm longitude out of range")
    _check(storms.encode_locations(points) == data, "storm_locations does not round-trip")
    return {"count": len(points)}
