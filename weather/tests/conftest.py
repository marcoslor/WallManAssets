import io
import os

import numpy as np
import pytest
from PIL import Image

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def fixture_path(name: str) -> str:
    return os.path.join(FIXTURES, name)


def read_fixture(name: str) -> bytes:
    with open(fixture_path(name), "rb") as f:
        return f.read()


def jpeg_rgb(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0


@pytest.fixture(scope="session")
def gfs2019():
    """GFS analysis 2019-06-12 06Z (the data behind the Google reference
    JPEGs), u/v in m/s at 500 and 1000 hPa on every 4th grid point, native GFS
    orientation (row 0 = 90N, column 0 = 0E), plus each level's full-grid
    maximum speed. Source: NCAR RDA ds084.1 (NOAA GFS, public domain)."""
    z = np.load(fixture_path("gfs_2019061206_anl_uv_every4.npz"))
    out = {k: z[k].astype(np.float64) / 100.0 for k in ("u500", "v500", "u1000", "v1000")}
    out["speed_max500"] = float(z["speed_max500"])
    out["speed_max1000"] = float(z["speed_max1000"])
    return out


@pytest.fixture(scope="session")
def reference():
    """The retired Google JPEGs, decoded, plus their every-4th-pixel subsample
    aligned with the gfs2019 fixture."""
    out = {}
    for level in (500, 1000):
        rgb = jpeg_rgb(read_fixture(f"gfs_wind_{level}.jpg"))
        out[level] = rgb
        out[f"{level}_every4"] = rgb[::4, ::4]
    return out


def full_grid(sub: np.ndarray) -> np.ndarray:
    """Every-4th-point field -> a 721 x 1440 field (bilinear, longitude wraps)."""
    rows = np.arange(721) / 4.0
    r0 = np.minimum(np.floor(rows).astype(int), sub.shape[0] - 2)
    fr = (rows - r0)[:, None]
    cols = np.arange(1440) / 4.0
    c0 = np.floor(cols).astype(int)
    fc = (cols - c0)[None, :]
    c1 = (c0 + 1) % sub.shape[1]
    top = sub[r0][:, c0] * (1 - fc) + sub[r0][:, c1] * fc
    bot = sub[r0 + 1][:, c0] * (1 - fc) + sub[r0 + 1][:, c1] * fc
    return top * (1 - fr) + bot * fr
