"""Wind field JPEGs in the format of the retired gstatic ``gfs_wind_{500,1000}.jpg``.

Format, proven against the Google originals (see README and tests):

* 1440 x 721 pixels, the GFS 0.25 degree grid; row 0 is 90N, row 720 is 90S;
  column 0 is 180W and longitude increases east (GFS native column 0 is 0E,
  so the grid is rolled by half its width).
* R = 0.5 + 0.5 * u / |V|, G = 0.5 + 0.5 * v / |V|: the unit wind direction,
  u eastward and v northward positive. The app's particle shader decodes
  ``(rg - 0.5) * (1, -1)``; the minus flips north-up data into its y-down
  texture space. Calm cells (|V| = 0) are 0.5, 0.5.
* B = |V| / max(|V|) over the whole field: the background shader mixes its two
  colours by B.
* Baseline JFIF JPEG, 4:2:0 chroma subsampling, IJG quality 80 (the same
  quantisation tables as the originals), decodable by libGDX ``Pixmap``.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 1440, 721
JPEG_QUALITY = 80
JPEG_SUBSAMPLING = 2  # Pillow: 2 = 4:2:0


def to_output_grid(native: np.ndarray) -> np.ndarray:
    """GFS native (row 0 = 90N, column 0 = 0E) -> output (column 0 = 180W)."""
    return np.roll(native, native.shape[1] // 2, axis=1)


def encode_rgb(u: np.ndarray, v: np.ndarray, speed_max: float | None = None) -> np.ndarray:
    """Encode u/v (m/s, GFS native orientation) as an 8-bit RGB array in the
    output orientation."""
    if u.shape != v.shape or u.ndim != 2:
        raise ValueError("u and v must be 2-D arrays of one shape")
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError("wind field has missing values")
    u = to_output_grid(np.asarray(u, dtype=np.float64))
    v = to_output_grid(np.asarray(v, dtype=np.float64))
    speed = np.hypot(u, v)
    if speed_max is None:
        speed_max = float(speed.max())
    if not speed_max > 0:
        raise ValueError("wind field is calm everywhere")
    with np.errstate(invalid="ignore", divide="ignore"):
        du = np.where(speed > 0, u / speed, 0.0)
        dv = np.where(speed > 0, v / speed, 0.0)
    rgb = np.stack([0.5 + 0.5 * du, 0.5 + 0.5 * dv, np.clip(speed / speed_max, 0.0, 1.0)], axis=-1)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def to_jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(
        buf, "JPEG", quality=JPEG_QUALITY, subsampling=JPEG_SUBSAMPLING,
        progressive=False, optimize=False)
    return buf.getvalue()


def wind_jpeg(u: np.ndarray, v: np.ndarray) -> bytes:
    rgb = encode_rgb(u, v)
    if rgb.shape != (HEIGHT, WIDTH, 3):
        raise ValueError("wind field is not on the 0.25 degree grid")
    return to_jpeg(rgb)
