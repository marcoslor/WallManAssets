"""Thunderstorm locations in the format of the retired gstatic ``storm_locations``.

Wire format (from the app's ``StormProtos``)::

    message StormLocations { repeated LatLng locations = 1; }
    message LatLng { float lat_deg = 1; float lng_deg = 2; }

served raw (not gzip-wrapped, not length-delimited). The original carried about
90 points, latitude/longitude in degrees rounded to 0.01, longitude in
[-180, 180).

GFS carries no lightning field on the 0.25 degree grid, so storms come from a
lightning proxy: flash rate is proportional to CAPE x precipitation rate (Romps
et al., Science 346:851, 2014). We use the convective part of the precipitation
(CPRAT, 0-1 h mean of forecast hour 1) and surface-based CAPE at hour 1, and
scale ocean cells down because lightning is roughly ten times rarer over ocean
than over land for the same convective rain (satellite lightning climatology).
Cells above the threshold are reduced to local maxima at least ``PEAK_SEPARATION``
grid cells apart; each becomes the proxy-weighted centroid of its neighbourhood.
Points are taken strongest first, at most ``MAX_PER_BOX`` per ``BOX_DEG`` box so
one storm complex cannot take every slot, up to ``MAX_POINTS``.
"""
from __future__ import annotations

import struct

import numpy as np

# Proxy and thresholds (documented in weather/README.md).
OCEAN_WEIGHT = 0.1        # proxy multiplier where LAND < 0.5
CAPE_MIN = 200.0          # J/kg: below this, convection is too shallow to electrify
RAIN_MIN = 1.0            # mm/h of convective precipitation
PROXY_MIN = 1000.0        # (J/kg) * (mm/h) after ocean weighting
MAX_ABS_LAT = 70.0        # deg: no thunderstorms are drawn beyond this
PEAK_SEPARATION = 2       # grid cells (0.5 degree) between two storm points
CENTROID_RADIUS = 1       # grid cells around a peak averaged into its centroid
BOX_DEG = 10.0            # at most MAX_PER_BOX points per BOX_DEG x BOX_DEG box,
MAX_PER_BOX = 10          #   like the original (29 boxes, at most 11 per box)
MAX_POINTS = 90           # the original feed's count
MIN_POINTS = 10           # fewer than this means bad input, not quiet weather

GRID_STEP = 0.25


# ---------------------------------------------------------------------- protobuf


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _read_varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = result = 0
    while True:
        if i >= len(buf):
            raise ValueError("truncated varint")
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")


def encode_locations(points: list[tuple[float, float]]) -> bytes:
    """Serialise [(lat, lng), ...] as StormLocations."""
    out = bytearray()
    for lat, lng in points:
        inner = b"\x0d" + struct.pack("<f", lat) + b"\x15" + struct.pack("<f", lng)
        out += b"\x0a" + _varint(len(inner)) + inner
    return bytes(out)


def _skip(buf: bytes, i: int, wire: int) -> int:
    if wire == 0:
        return _read_varint(buf, i)[1]
    if wire == 1:
        return i + 8
    if wire == 2:
        n, i = _read_varint(buf, i)
        return i + n
    if wire == 5:
        return i + 4
    raise ValueError(f"unsupported wire type {wire}")


def decode_locations(buf: bytes) -> list[tuple[float, float]]:
    """Parse StormLocations; unknown fields are skipped like protobuf does."""
    points = []
    i = 0
    while i < len(buf):
        tag, i = _read_varint(buf, i)
        field, wire = tag >> 3, tag & 7
        if field == 1 and wire == 2:
            n, i = _read_varint(buf, i)
            sub, i = buf[i:i + n], i + n
            if len(sub) != n:
                raise ValueError("truncated LatLng")
            lat = lng = 0.0
            j = 0
            while j < len(sub):
                t, j = _read_varint(sub, j)
                f, w = t >> 3, t & 7
                if f in (1, 2) and w == 5:
                    if j + 4 > len(sub):
                        raise ValueError("truncated float")
                    (val,) = struct.unpack("<f", sub[j:j + 4])
                    j += 4
                    if f == 1:
                        lat = val
                    else:
                        lng = val
                else:
                    j = _skip(sub, j, w)
            points.append((lat, lng))
        else:
            i = _skip(buf, i, wire)
        if i > len(buf):
            raise ValueError("truncated message")
    return points


# ---------------------------------------------------------------------- detection


def lightning_proxy(cape: np.ndarray, cprat: np.ndarray, land: np.ndarray) -> np.ndarray:
    """CAPE (J/kg) x convective rain (mm/h), ocean-weighted, masked by the
    CAPE/rain minimums. Native GFS grid in, same grid out; NaN counts as 0."""
    cape = np.nan_to_num(np.asarray(cape, dtype=np.float64), nan=0.0)
    rain = np.nan_to_num(np.asarray(cprat, dtype=np.float64), nan=0.0) * 3600.0  # kg m-2 s-1 -> mm/h
    land = np.nan_to_num(np.asarray(land, dtype=np.float64), nan=0.0)
    proxy = np.clip(cape, 0, None) * np.clip(rain, 0, None)
    proxy = np.where(land >= 0.5, proxy, proxy * OCEAN_WEIGHT)
    proxy[(cape < CAPE_MIN) | (rain < RAIN_MIN)] = 0.0
    return proxy


def _lat_of_row(row: np.ndarray | int, nj: int):
    return 90.0 - np.asarray(row) * (180.0 / (nj - 1))


def find_storms(proxy: np.ndarray, max_points: int = MAX_POINTS) -> list[tuple[float, float]]:
    """Storm cell centroids [(lat, lng)], strongest first. ``proxy`` is on a
    global regular lat/lon grid, row 0 = 90N, column 0 = 0E."""
    nj, ni = proxy.shape
    p = np.where(proxy >= PROXY_MIN, proxy, 0.0)
    lats = _lat_of_row(np.arange(nj), nj)
    p[np.abs(lats) > MAX_ABS_LAT, :] = 0.0

    # Local maxima (8-neighbourhood, longitude wraps, ties broken by order below).
    padded = np.pad(p, ((1, 1), (0, 0)))
    neigh = np.full(p.shape, -np.inf)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                shifted = np.roll(padded, -dx, axis=1)[1 + dy:1 + dy + nj, :]
                neigh = np.maximum(neigh, shifted)
    rows, cols = np.nonzero((p > 0) & (p >= neigh))
    order = np.argsort(-p[rows, cols], kind="stable")
    rows, cols = rows[order], cols[order]

    deg_per_cell_lon = 360.0 / ni
    accepted: list[tuple[int, int]] = []
    cells = []
    sep2 = PEAK_SEPARATION ** 2
    for r, c in zip(rows.tolist(), cols.tolist()):
        coslat = max(np.cos(np.radians(lats[r])), 1e-3)
        too_close = False
        for ar, ac in accepted:
            dc = (c - ac + ni // 2) % ni - ni // 2
            if (r - ar) ** 2 + (dc * coslat) ** 2 < sep2:
                too_close = True
                break
        if too_close:
            continue
        accepted.append((r, c))
        r0, r1 = max(r - CENTROID_RADIUS, 0), min(r + CENTROID_RADIUS, nj - 1)
        rr = np.arange(r0, r1 + 1)
        cc = np.arange(c - CENTROID_RADIUS, c + CENTROID_RADIUS + 1)
        w = p[np.ix_(rr, cc % ni)]
        total = float(w.sum())
        lat = float((w.sum(axis=1) * _lat_of_row(rr, nj)).sum() / total)
        lon = float((w.sum(axis=0) * (cc * deg_per_cell_lon)).sum() / total)
        lon = round((lon + 180.0) % 360.0 - 180.0, 2)
        if lon >= 180.0:
            lon -= 360.0
        cells.append((total, round(lat, 2) + 0.0, lon + 0.0))  # + 0.0: no -0.0
    cells.sort(key=lambda t: -t[0])
    per_box: dict[tuple[int, int], int] = {}
    out = []
    for _, lat, lng in cells:
        box = (int(np.floor(lat / BOX_DEG)), int(np.floor(lng / BOX_DEG)))
        if per_box.get(box, 0) >= MAX_PER_BOX:
            continue
        per_box[box] = per_box.get(box, 0) + 1
        out.append((lat, lng))
        if len(out) == max_points:
            break
    return out


def storm_locations(cape: np.ndarray, cprat: np.ndarray, land: np.ndarray) -> bytes:
    return encode_locations(find_storms(lightning_proxy(cape, cprat, land)))
