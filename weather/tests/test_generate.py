"""Validation of wind outputs, and the generator end to end with a fake bucket."""
import datetime as dt
import io
import json
import os

import numpy as np
import pytest
from PIL import Image

from conftest import full_grid, read_fixture
from live_weather import __main__ as cli
from live_weather import gfs, storms, validate, wind


@pytest.mark.parametrize("level", [500, 1000])
def test_google_originals_pass_our_validation(level):
    """The checks are calibrated on the real thing: the originals pass."""
    validate.validate_wind(read_fixture(f"gfs_wind_{level}.jpg"), level)


@pytest.fixture(scope="module")
def good_fields(gfs2019):
    return {k: full_grid(gfs2019[k]) for k in ("u500", "v500", "u1000", "v1000")}


@pytest.mark.parametrize("level", [500, 1000])
def test_our_output_passes_validation(good_fields, level):
    data = wind.wind_jpeg(good_fields[f"u{level}"], good_fields[f"v{level}"])
    report = validate.validate_wind(data, level)
    assert report["southern_westerlies_R"] > 0.7


def jpeg(rgb, **kw):
    buf = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buf, "JPEG", quality=80, **kw)
    return buf.getvalue()


def good_rgb(good_fields, level=1000):
    return wind.encode_rgb(good_fields[f"u{level}"], good_fields[f"v{level}"])


@pytest.mark.parametrize("mutate,reason", [
    (lambda rgb: jpeg(rgb, progressive=True), "baseline"),
    (lambda rgb: jpeg(rgb[:, :720]), "dimensions"),
    (lambda rgb: b"\x89PNG\r\n\x1a\n", "not a JPEG"),
    (lambda rgb: jpeg(np.concatenate([255 - rgb[..., :1], rgb[..., 1:]], axis=-1)), "westerlies"),
    (lambda rgb: jpeg(np.concatenate([rgb[..., :2], rgb[..., 2:] // 2], axis=-1)), "normalised"),
    (lambda rgb: jpeg(np.concatenate([(rgb[..., :2].astype(int) // 2 + 64).astype(np.uint8),
                                      rgb[..., 2:]], axis=-1)), "unit direction"),
    (lambda rgb: jpeg(np.where(np.arange(1440)[None, :, None] < 400, 0, rgb).astype(np.uint8)),
     "gap finder|unit direction"),
])
def test_validation_rejects_bad_wind(good_fields, mutate, reason):
    with pytest.raises(validate.InvalidOutput, match=reason):
        validate.validate_wind(mutate(good_rgb(good_fields)), 1000)


def test_validation_requires_trades_at_1000(good_fields):
    rgb = good_rgb(good_fields)
    lats = 90.0 - np.arange(721) * 0.25
    tropics = (np.abs(lats) >= 5) & (np.abs(lats) <= 20)
    rgb[tropics, :, 0] = 255 - rgb[tropics, :, 0]
    with pytest.raises(validate.InvalidOutput, match="trade"):
        validate.validate_wind(jpeg(rgb, subsampling=2), 1000)


def fake_fields(good_fields):
    """Wind from the 2019 fixture; a ring of tropical storms over land."""
    cape = np.zeros((721, 1440))
    cprat = np.zeros((721, 1440))
    land = np.ones((721, 1440))
    for i in range(60):
        r, c = 360 + int(40 * np.sin(i)), (i * 24) % 1440
        cape[r - 1:r + 2, c - 1:c + 2] = 2000.0
        cprat[r - 1:r + 2, c - 1:c + 2] = (5.0 + i) / 3600.0
    return {**good_fields, "cape": cape, "cprat": cprat, "land": land}


class FakeBucket:
    def __init__(self, fields):
        self.fields = fields
        self.keys = {}

    def __call__(self, url, byte_range=None, **kw):
        if "t06z" not in url:  # only the 06Z cycle is on this bucket
            raise gfs.NotPublished("HTTP 404")
        if url.endswith(".idx"):
            fh = int(url[-7:-4])
            lines, off = [], 0
            for n, f in enumerate(gfs.ALL_FIELDS):
                if f.forecast == fh:
                    lines.append(f"{n}:{off}:d=x:{f.var}:{f.level}:{f.step}:")
                    self.keys[(url[:-4], off)] = f.key
                    off += 100
            lines.append(f"{n + 1}:{off}:d=x:TMP:surface:x:")
            return "\n".join(lines).encode()
        key = self.keys[(url, byte_range[0])]
        return b"GRIB" + key.encode().ljust(96, b"\0")


@pytest.fixture
def fake_bucket(good_fields, monkeypatch):
    fields = fake_fields(good_fields)
    monkeypatch.setattr(gfs, "decode_grib", lambda body: fields[body[4:].rstrip(b"\0").decode()])
    return FakeBucket(fields)


def test_generate_end_to_end(fake_bucket, tmp_path):
    now = dt.datetime(2026, 12, 8, 14, 22, tzinfo=dt.timezone.utc)
    files, meta = cli.generate(now, get=fake_bucket)
    assert meta["cycle"] == "2026120806"  # 12Z was not published yet
    assert meta["storm_count"] == len(storms.decode_locations(files["storm_locations"]))
    assert meta["bytes_downloaded"] > 0
    cli.write_atomically(str(tmp_path), files, meta)
    assert sorted(os.listdir(tmp_path)) == ["gfs_wind_1000.jpg", "gfs_wind_500.jpg", "meta.json",
                                            "storm_locations"]
    written = json.loads((tmp_path / "meta.json").read_text())
    assert written["source"].startswith("NOAA Global Forecast System")
    assert written["files"]["storm_locations"]["bytes"] == len(files["storm_locations"])


def test_failure_exits_nonzero_and_writes_nothing(fake_bucket, tmp_path, monkeypatch):
    def broken(*a, **kw):
        raise validate.InvalidOutput("storm count out of bounds")

    monkeypatch.setattr(cli.validate, "validate_storms", broken)
    monkeypatch.setattr(gfs, "http_get", fake_bucket)
    out = tmp_path / "out"
    assert cli.main(["--out", str(out)]) == 1
    assert not out.exists()
