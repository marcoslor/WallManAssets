"""Generate the live-weather feed: ``python -m live_weather --out DIR``.

Writes gfs_wind_500.jpg, gfs_wind_1000.jpg, storm_locations and meta.json into
DIR only after every output passed validation; any failure exits non-zero and
leaves DIR untouched. Logs carry counts, sizes, cycle ids and durations only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import sys
import tempfile
import threading
import time

from . import gfs, storms, validate, wind

log = logging.getLogger("live_weather")

SOURCE = ("NOAA Global Forecast System (GFS) 0.25 degree, "
          "AWS Open Data bucket noaa-gfs-bdp-pds (public domain)")


def generate(now: dt.datetime, get=None) -> tuple[dict[str, bytes], dict]:
    get = get or gfs.http_get
    t0 = time.monotonic()
    downloaded = 0

    lock = threading.Lock()

    def counting_get(url, byte_range=None, **kw):
        nonlocal downloaded
        body = get(url, byte_range, **kw)
        with lock:
            downloaded += len(body)
        return body

    plan = gfs.newest_complete_cycle(now, get=counting_get)
    fields, _ = gfs.fetch_fields(plan, get=counting_get)
    t_fetch = time.monotonic() - t0
    log.info("fetched %d records, %d bytes, %.1fs", len(fields), downloaded, t_fetch)

    files = {
        "gfs_wind_500.jpg": wind.wind_jpeg(fields["u500"], fields["v500"]),
        "gfs_wind_1000.jpg": wind.wind_jpeg(fields["u1000"], fields["v1000"]),
        "storm_locations": storms.storm_locations(fields["cape"], fields["cprat"], fields["land"]),
    }
    checks = {
        "gfs_wind_500.jpg": validate.validate_wind(files["gfs_wind_500.jpg"], 500),
        "gfs_wind_1000.jpg": validate.validate_wind(files["gfs_wind_1000.jpg"], 1000),
        "storm_locations": validate.validate_storms(files["storm_locations"]),
    }
    for name, data in files.items():
        log.info("%s: %d bytes, valid", name, len(data))
    log.info("storm_locations: %d points", checks["storm_locations"]["count"])

    meta = {
        "cycle": gfs.cycle_id(plan.cycle),
        "cycle_time": plan.cycle.strftime("%Y-%m-%dT%H:%MZ"),
        "wind_forecast_hour": 0,
        "storm_forecast_hour": 1,
        "generated": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": SOURCE,
        "storm_proxy": "CAPE x convective precipitation rate (Romps et al. 2014), ocean x0.1",
        "storm_count": checks["storm_locations"]["count"],
        "bytes_downloaded": downloaded,
        "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                  for name, data in files.items()},
    }
    log.info("cycle %s generated in %.1fs", meta["cycle"], time.monotonic() - t0)
    return files, meta


def write_atomically(out_dir: str, files: dict[str, bytes], meta: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        payload = dict(files)
        payload["meta.json"] = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode()
        for name, data in payload.items():
            with open(os.path.join(tmp, name), "wb") as f:
                f.write(data)
        for name in payload:
            os.replace(os.path.join(tmp, name), os.path.join(out_dir, name))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="live_weather", description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        files, meta = generate(dt.datetime.now(dt.timezone.utc))
    except (gfs.FetchError, validate.InvalidOutput, ValueError) as e:
        # Messages are fixed strings built from ids and counts only.
        log.error("generation failed: %s: %s", type(e).__name__, e)
        return 1
    write_atomically(args.out, files, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
