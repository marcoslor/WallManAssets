import datetime as dt
import io
import os
import urllib.error

import pytest

from live_weather import gfs

# Real lines from gfs.t06z.pgrb2.0p25.f000.idx / f001.idx (2026-12-08), reduced.
IDX_F000 = """\
355:258571712:d=2026120806:HGT:500 mb:anl:
356:259111488:d=2026120806:UGRD:500 mb:anl:
357:259650969:d=2026120806:VGRD:500 mb:anl:
358:260190000:d=2026120806:ABSV:500 mb:anl:
547:384500000:d=2026120806:HGT:1000 mb:anl:
548:385190899:d=2026120806:UGRD:1000 mb:anl:
549:386154540:d=2026120806:VGRD:1000 mb:anl:
550:387100000:d=2026120806:TMP:1000 mb:anl:
"""
IDX_F001 = """\
594:414447905:d=2026120806:CPRAT:surface:0-1 hour ave fcst:
595:415152788:d=2026120806:PRATE:surface:0-1 hour ave fcst:
592:413118190:d=2026120806:CPRAT:surface:1 hour fcst:
624:424019934:d=2026120806:CAPE:surface:1 hour fcst:
625:424535179:d=2026120806:CIN:surface:1 hour fcst:
728:506842156:d=2026120806:LAND:surface:1 hour fcst:
729:506874192:d=2026120806:ICEC:surface:1 hour fcst:
"""


def test_parse_idx_ranges_end_at_next_offset():
    recs = gfs.parse_idx(IDX_F000)
    u500 = gfs.find_record(recs, gfs.WIND_FIELDS[0])
    assert (u500.offset, u500.end) == (259111488, 259650968)
    assert recs[-1].end is None


def test_find_record_matches_exact_step():
    recs = gfs.parse_idx(IDX_F001)
    cprat = gfs.find_record(recs, gfs.STORM_FIELDS[0])
    assert cprat.offset == 414447905  # the 0-1 h mean, not the instantaneous rate
    assert cprat.end == 415152787


def test_missing_record_is_not_published():
    with pytest.raises(gfs.NotPublished):
        gfs.find_record(gfs.parse_idx(IDX_F000), gfs.Field("x", 0, "UGRD", "850 mb", "anl"))


def test_candidate_cycles_newest_first():
    now = dt.datetime(2026, 12, 8, 14, 22, tzinfo=dt.timezone.utc)
    ids = [gfs.cycle_id(c) for c in gfs.candidate_cycles(now, 4)]
    assert ids == ["2026120812", "2026120806", "2026120800", "2026120718"]


def test_file_url():
    c = dt.datetime(2026, 12, 8, 6, tzinfo=dt.timezone.utc)
    assert gfs.file_url(c, 1) == (
        "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20261208/06/atmos/gfs.t06z.pgrb2.0p25.f001")


class FakeBucket:
    """Serves .idx files for the cycles given; everything else is a 404."""

    def __init__(self, idx_by_url):
        self.idx_by_url = idx_by_url
        self.calls = []

    def __call__(self, url, byte_range=None, **kw):
        self.calls.append((url, byte_range))
        if url in self.idx_by_url:
            return self.idx_by_url[url].encode()
        if byte_range is not None:
            return b"GRIB" + b"\0" * (byte_range[1] - byte_range[0] - 3)
        raise gfs.NotPublished("HTTP 404")


def idx_for(cycle, f000=IDX_F000, f001=IDX_F001):
    return {gfs.file_url(cycle, 0) + ".idx": f000, gfs.file_url(cycle, 1) + ".idx": f001}


def test_falls_back_when_newest_cycle_is_missing_or_incomplete():
    now = dt.datetime(2026, 12, 8, 14, 22, tzinfo=dt.timezone.utc)
    c12, c06, c00 = gfs.candidate_cycles(now, 3)
    bucket = FakeBucket({
        # 12Z: not published at all. 06Z: f001 lacks CAPE (still uploading).
        **idx_for(c06, f001=IDX_F001.replace("CAPE", "XXXX")),
        **idx_for(c00),
    })
    plan = gfs.newest_complete_cycle(now, get=bucket)
    assert plan.cycle == c00
    assert set(plan.ranges) == {f.key for f in gfs.ALL_FIELDS}


def test_no_complete_cycle_fails():
    now = dt.datetime(2026, 12, 8, 14, 22, tzinfo=dt.timezone.utc)
    with pytest.raises(gfs.FetchError):
        gfs.newest_complete_cycle(now, get=FakeBucket({}), count=3)


def test_fetch_fields_downloads_only_planned_ranges():
    now = dt.datetime(2026, 12, 8, 7, 0, tzinfo=dt.timezone.utc)
    c06 = gfs.candidate_cycles(now, 1)[0]
    bucket = FakeBucket(idx_for(c06))
    plan = gfs.plan_cycle(c06, get=bucket)
    fields, total = gfs.fetch_fields(plan, get=bucket, decode=lambda b: len(b))
    ranged = [r for _, r in bucket.calls if r is not None]
    assert len(ranged) == len(gfs.ALL_FIELDS)
    assert total == sum(e - s + 1 for s, e in ranged)
    assert fields["u500"] == 259650968 - 259111488 + 1


def test_fetch_fields_rejects_non_grib():
    now = dt.datetime(2026, 12, 8, 7, 0, tzinfo=dt.timezone.utc)
    c06 = gfs.candidate_cycles(now, 1)[0]
    bucket = FakeBucket(idx_for(c06))
    plan = gfs.plan_cycle(c06, get=bucket)
    with pytest.raises(gfs.FetchError):
        gfs.fetch_fields(plan, get=lambda url, r=None: b"<html>", decode=len)


class FakeResponse(io.BytesIO):
    def __init__(self, body, status):
        super().__init__(body)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_http_get_retries_with_backoff_then_succeeds():
    attempts, sleeps = [], []

    def opener(req, timeout):
        attempts.append((req.get_header("Range"), timeout))
        if len(attempts) < 3:
            raise urllib.error.URLError("connection reset")
        return FakeResponse(b"abcd", 206)

    body = gfs.http_get("https://x/y", (10, 13), opener=opener, sleep=sleeps.append, timeout=7)
    assert body == b"abcd"
    assert attempts == [("bytes=10-13", 7)] * 3
    assert sleeps == [2.0, 4.0]


def test_http_get_404_is_not_retried():
    calls = []

    def opener(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)

    with pytest.raises(gfs.NotPublished):
        gfs.http_get("https://x/y", opener=opener, sleep=lambda s: None)
    assert len(calls) == 1


def test_http_get_short_read_or_ignored_range_fails_after_retries():
    with pytest.raises(gfs.FetchError):
        gfs.http_get("https://x/y", (0, 9), opener=lambda r, timeout: FakeResponse(b"abc", 206),
                     sleep=lambda s: None)
    with pytest.raises(gfs.FetchError):
        gfs.http_get("https://x/y", (0, 2), opener=lambda r, timeout: FakeResponse(b"abc", 200),
                     sleep=lambda s: None)


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("LIVE_GFS") != "1", reason="set LIVE_GFS=1 to hit NOAA")
def test_live_bucket_has_a_complete_cycle():
    plan = gfs.newest_complete_cycle(dt.datetime.now(dt.timezone.utc))
    assert set(plan.ranges) == {f.key for f in gfs.ALL_FIELDS}
