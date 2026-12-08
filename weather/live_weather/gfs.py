"""NOAA GFS 0.25 degree access on the AWS Open Data bucket.

Only the GRIB2 messages we need are fetched, by HTTP byte range, using the
``.idx`` inventory that NOAA publishes next to every GRIB2 file. Nothing here
logs anything but counts, sizes, cycle ids and durations.
"""
from __future__ import annotations

import datetime as dt
import logging
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

BUCKET_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
USER_AGENT = "live-weather-generator/1 (+https://github.com/marcoslor/WallManAssets)"

# GFS 0.25 degree global grid as published on the bucket.
NI, NJ = 1440, 721


@dataclass(frozen=True)
class Field:
    """One GRIB2 record, identified the way the .idx inventory names it."""

    key: str  # short name used by the generator
    forecast: int  # forecast hour of the file (0 = analysis)
    var: str  # e.g. "UGRD"
    level: str  # e.g. "500 mb"
    step: str  # e.g. "anl", "1 hour fcst", "0-1 hour ave fcst"


WIND_FIELDS = (
    Field("u500", 0, "UGRD", "500 mb", "anl"),
    Field("v500", 0, "VGRD", "500 mb", "anl"),
    Field("u1000", 0, "UGRD", "1000 mb", "anl"),
    Field("v1000", 0, "VGRD", "1000 mb", "anl"),
)
STORM_FIELDS = (
    Field("cprat", 1, "CPRAT", "surface", "0-1 hour ave fcst"),
    Field("cape", 1, "CAPE", "surface", "1 hour fcst"),
    Field("land", 1, "LAND", "surface", "1 hour fcst"),
)
ALL_FIELDS = WIND_FIELDS + STORM_FIELDS


class FetchError(RuntimeError):
    pass


class NotPublished(FetchError):
    """The cycle (or one of its files/records) is not on the bucket yet."""


# --------------------------------------------------------------------------- HTTP


def http_get(url: str, byte_range: tuple[int, int | None] | None = None, *,
             timeout: float = 30.0, attempts: int = 4, backoff: float = 2.0,
             opener=urllib.request.urlopen, sleep=time.sleep) -> bytes:
    """GET with timeout and exponential backoff. 404/403 raise NotPublished at once."""
    headers = {"User-Agent": USER_AGENT}
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers=headers)
            with opener(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                body = resp.read()
            if byte_range is not None and status != 206:
                raise FetchError(f"range request answered {status}")
            if byte_range is not None and byte_range[1] is not None:
                want = byte_range[1] - byte_range[0] + 1
                if len(body) != want:
                    raise FetchError(f"short range read {len(body)}/{want}")
            return body
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise NotPublished(f"HTTP {e.code}") from None
            last = e
        except (urllib.error.URLError, TimeoutError, OSError, FetchError) as e:
            last = e
        if attempt + 1 < attempts:
            sleep(backoff * (2 ** attempt))
    raise FetchError(f"giving up after {attempts} attempts: {type(last).__name__}")


# ---------------------------------------------------------------------- inventory


@dataclass(frozen=True)
class IdxRecord:
    number: int
    offset: int
    end: int | None  # inclusive; None for the last record of the file
    var: str
    level: str
    step: str


def parse_idx(text: str) -> list[IdxRecord]:
    """Parse a wgrib2-style inventory: ``n:offset:d=YYYYMMDDHH:VAR:LEVEL:STEP:``."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split(":")
        if len(parts) < 6:
            raise FetchError("malformed idx line")
        rows.append((int(parts[0]), int(parts[1]), parts[3], parts[4], parts[5]))
    rows.sort(key=lambda r: r[1])
    out = []
    for i, (n, off, var, level, step) in enumerate(rows):
        end = rows[i + 1][1] - 1 if i + 1 < len(rows) else None
        out.append(IdxRecord(n, off, end, var, level, step))
    return out


def find_record(records: list[IdxRecord], field: Field) -> IdxRecord:
    hits = [r for r in records if (r.var, r.level, r.step) == (field.var, field.level, field.step)]
    if len(hits) != 1:
        raise NotPublished(f"{field.key}: {len(hits)} matching records")
    return hits[0]


# -------------------------------------------------------------------------- cycles


def cycle_id(cycle: dt.datetime) -> str:
    return cycle.strftime("%Y%m%d%H")


def file_url(cycle: dt.datetime, forecast: int) -> str:
    hh = cycle.strftime("%H")
    return (f"{BUCKET_URL}/gfs.{cycle:%Y%m%d}/{hh}/atmos/"
            f"gfs.t{hh}z.pgrb2.0p25.f{forecast:03d}")


def candidate_cycles(now: dt.datetime, count: int = 8) -> list[dt.datetime]:
    """Newest first: the cycle containing ``now`` and the ``count - 1`` before it."""
    now = now.astimezone(dt.timezone.utc)
    base = now.replace(hour=now.hour - now.hour % 6, minute=0, second=0, microsecond=0)
    return [base - dt.timedelta(hours=6 * i) for i in range(count)]


@dataclass
class Plan:
    cycle: dt.datetime
    ranges: dict[str, tuple[str, IdxRecord]]  # field key -> (url, record)


def plan_cycle(cycle: dt.datetime, fields=ALL_FIELDS, get=http_get) -> Plan:
    """Resolve every field to a byte range, or raise NotPublished."""
    ranges = {}
    for fh in sorted({f.forecast for f in fields}):
        url = file_url(cycle, fh)
        records = parse_idx(get(url + ".idx").decode("ascii"))
        for f in fields:
            if f.forecast == fh:
                rec = find_record(records, f)
                if rec.end is None:
                    raise FetchError(f"{f.key}: open-ended record")
                ranges[f.key] = (url, rec)
    return Plan(cycle, ranges)


def newest_complete_cycle(now: dt.datetime, fields=ALL_FIELDS, get=http_get,
                          count: int = 8) -> Plan:
    """Walk back from the newest cycle until one has every field published."""
    for cycle in candidate_cycles(now, count):
        try:
            plan = plan_cycle(cycle, fields, get)
            log.info("cycle %s complete", cycle_id(cycle))
            return plan
        except NotPublished:
            log.info("cycle %s not complete, falling back", cycle_id(cycle))
    raise FetchError(f"no complete cycle among the last {count}")


# ------------------------------------------------------------------------ decoding


def decode_grib(message: bytes) -> np.ndarray:
    """Decode one GRIB2 message on the GFS 0.25 grid to a float64 (721, 1440)
    array in native order: row 0 = 90N, column 0 = 0E, increasing east."""
    import pygrib  # imported lazily so tests that never decode don't need it

    msgs = pygrib.fromstring(message)
    msg = msgs if not isinstance(msgs, list) else msgs[0]
    if (msg["Ni"], msg["Nj"]) != (NI, NJ):
        raise FetchError("unexpected grid size")
    if (msg["latitudeOfFirstGridPointInDegrees"], msg["latitudeOfLastGridPointInDegrees"]) != (90.0, -90.0):
        raise FetchError("unexpected latitude order")
    if msg["longitudeOfFirstGridPointInDegrees"] != 0.0 or msg["iDirectionIncrementInDegrees"] != 0.25:
        raise FetchError("unexpected longitude origin")
    values = np.ma.filled(msg.values.astype(np.float64), np.nan)
    if values.shape != (NJ, NI):
        raise FetchError("unexpected array shape")
    return values


def fetch_fields(plan: Plan, get=http_get, decode=None) -> tuple[dict[str, np.ndarray], int]:
    """Download and decode every planned field. Returns (fields, bytes downloaded)."""
    decode = decode or decode_grib
    items = list(plan.ranges.items())
    with ThreadPoolExecutor(max_workers=4) as pool:
        bodies = list(pool.map(lambda kv: get(kv[1][0], (kv[1][1].offset, kv[1][1].end)), items))
    out, total = {}, 0
    for (key, _), body in zip(items, bodies):
        if body[:4] != b"GRIB":
            raise FetchError(f"{key}: not a GRIB message")
        total += len(body)
        out[key] = decode(body)
    return out, total
