"""Prove the wind encoding against the Google originals.

The fixtures hold the retired gstatic JPEGs and the GFS analysis they were made
from (2019-06-12 06Z: the best match among the 00Z f003-f009 and 06Z f000-f003
fields of that day). Our encoder, fed that analysis, must reproduce the
originals to within JPEG noise, and every plausible alternative orientation,
sign, channel order or scale must fit clearly worse.
"""
import io

import numpy as np
import pytest
from PIL import Image, JpegImagePlugin

from conftest import read_fixture
from live_weather import wind

LEVELS = (500, 1000)


def encode(gfs2019, level, u_tf=lambda u: u, v_tf=lambda v: v):
    return wind.encode_rgb(u_tf(gfs2019[f"u{level}"]), v_tf(gfs2019[f"v{level}"]),
                           speed_max=gfs2019[f"speed_max{level}"]).astype(np.float64) / 255.0


def mae(a, b):
    return float(np.abs(a - b).mean())


@pytest.mark.parametrize("level", LEVELS)
def test_encoding_reproduces_google_reference(gfs2019, reference, level):
    ours = encode(gfs2019, level)
    ref = reference[f"{level}_every4"]
    assert ours.shape == ref.shape
    for c, name in enumerate("RGB"):
        err = mae(ours[..., c], ref[..., c]) * 255
        corr = np.corrcoef(ours[..., c].ravel(), ref[..., c].ravel())[0, 1]
        # Measured on the full grid: 500 hPa R 3.2 G 2.1 B 3.3, 1000 hPa
        # R 5.9 G 3.7 B 5.4 (x/255). B correlates less at 1000 hPa only
        # because its range there is narrow (max speed 38 m/s, most cells < 10).
        assert err < 8.0, f"{level} {name} MAE {err:.1f}/255"
        assert corr > (0.93 if name == "B" else 0.985), f"{level} {name} corr {corr:.4f}"


ALTERNATIVES = {
    # orientation
    "column 0 at 0E (no roll)": lambda g, lv: np.roll(encode(g, lv), -180, axis=1),
    "south-up": lambda g, lv: encode(g, lv)[::-1],
    # sign
    "G = -v": lambda g, lv: encode(g, lv, v_tf=lambda v: -v),
    "R = -u": lambda g, lv: encode(g, lv, u_tf=lambda u: -u),
    # channel order
    "R/G swapped": lambda g, lv: encode(g, lv)[..., [1, 0, 2]],
}


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("alt", sorted(ALTERNATIVES))
def test_alternative_conventions_fit_worse(gfs2019, reference, level, alt):
    ref = reference[f"{level}_every4"][..., :2]
    ours = mae(encode(gfs2019, level)[..., :2], ref)
    other = mae(ALTERNATIVES[alt](gfs2019, level)[..., :2], ref)
    assert other > 4 * ours, f"{alt}: {other * 255:.1f} vs ours {ours * 255:.1f} (x/255)"


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("full_scale", [5.0, 10.0, 20.0, 40.0])
def test_linear_velocity_scales_fit_worse(gfs2019, reference, level, full_scale):
    """R/G are a unit direction, not velocity on a linear scale (any range)."""
    u, v = (np.roll(gfs2019[k], 180, axis=1) for k in (f"u{level}", f"v{level}"))
    linear = np.stack([np.clip(0.5 + u / (2 * full_scale), 0, 1),
                       np.clip(0.5 + v / (2 * full_scale), 0, 1)], axis=-1)
    ref = reference[f"{level}_every4"][..., :2]
    assert mae(linear, ref) > 4 * mae(encode(gfs2019, level)[..., :2], ref)


@pytest.mark.parametrize("level", LEVELS)
def test_blue_is_speed_over_field_maximum(gfs2019, reference, level):
    u, v = (np.roll(gfs2019[k], 180, axis=1) for k in (f"u{level}", f"v{level}"))
    speed = np.hypot(u, v)
    ref_b = reference[f"{level}_every4"][..., 2]
    ours = mae(speed / gfs2019[f"speed_max{level}"], ref_b)
    for fixed in (30.0, 50.0, 80.0, 100.0):
        if abs(fixed - gfs2019[f"speed_max{level}"]) > 8:
            assert mae(np.clip(speed / fixed, 0, 1), ref_b) > 2 * ours


ZONAL_BANDS = [(60, 75), (40, 60), (20, 40), (5, 20), (-5, 5), (-20, -5), (-40, -20), (-60, -40), (-75, -60)]


def zonal(rgb, c, lo, hi):
    h = rgb.shape[0]
    lats = 90.0 - np.arange(h) * (180.0 / (h - 1))
    return float(rgb[(lats >= lo) & (lats <= hi), :, c].mean())


@pytest.mark.parametrize("level", LEVELS)
def test_zonal_mean_profiles_match_reference(gfs2019, reference, level):
    ours = encode(gfs2019, level)
    ref = reference[f"{level}_every4"]
    for lo, hi in ZONAL_BANDS:
        for c in (0, 1):
            assert abs(zonal(ours, c, lo, hi) - zonal(ref, c, lo, hi)) < 0.03, (level, lo, hi, "RG"[c])


def test_reference_shows_climatological_fingerprint(reference):
    """North-up, u eastward: Southern Ocean westerlies at both levels, trade
    easterlies and the summer-hemisphere-to-ITCZ cross-equatorial flow at 1000 hPa."""
    for level in LEVELS:
        assert zonal(reference[level], 0, -60, -40) > 0.7
    r1000 = reference[1000]
    assert zonal(r1000, 0, 5, 20) < 0.45 and zonal(r1000, 0, -20, -5) < 0.3
    # June: SE trades cross the equator northward (v > 0) toward the ITCZ near 10N.
    assert zonal(r1000, 1, -5, 5) > 0.6


def test_jpeg_flavour_matches_reference(gfs2019):
    """Baseline JFIF, 4:2:0, same quantisation tables (IJG quality 80)."""
    from conftest import full_grid

    ours = wind.wind_jpeg(full_grid(gfs2019["u500"]), full_grid(gfs2019["v500"]))
    for name in ("gfs_wind_500.jpg", "gfs_wind_1000.jpg"):
        with Image.open(io.BytesIO(read_fixture(name))) as ref, Image.open(io.BytesIO(ours)) as im:
            assert im.format == ref.format == "JPEG"
            assert im.size == ref.size == (1440, 721)
            assert im.mode == ref.mode == "RGB"
            assert JpegImagePlugin.get_sampling(im) == JpegImagePlugin.get_sampling(ref) == 2
            assert not im.info.get("progressive") and not ref.info.get("progressive")
            assert {k: list(v) for k, v in im.quantization.items()} == \
                   {k: list(v) for k, v in ref.quantization.items()}


@pytest.mark.parametrize("level", LEVELS)
def test_jpeg_round_trip_noise_within_google_originals(gfs2019, level):
    """JPEG noise of ours (measured 500: 2.7/1.7/2.8, 1000: 4.2/2.6/4.1 x/255)
    stays below what the originals carry against their source (3.2/2.1/3.3,
    5.9/3.7/5.4); the file size is in the originals' range too."""
    from conftest import full_grid, jpeg_rgb

    u, v = full_grid(gfs2019[f"u{level}"]), full_grid(gfs2019[f"v{level}"])
    rgb = wind.encode_rgb(u, v).astype(np.float64) / 255.0
    data = wind.wind_jpeg(u, v)
    back = jpeg_rgb(data)
    limit = {500: (3.2, 2.1, 3.3), 1000: (5.9, 3.7, 5.4)}[level]
    for c in range(3):
        assert mae(rgb[..., c], back[..., c]) * 255 < limit[c]
    assert 60_000 < len(data) < 400_000


def test_calm_cell_is_neutral():
    u = np.zeros((4, 8))
    v = np.zeros((4, 8))
    u[0, 0] = 3.0  # one windy cell so the field is not calm everywhere
    rgb = wind.encode_rgb(u, v)
    assert tuple(rgb[1, 1]) == (128, 128, 0)
    # (0, 0) native moves to column 4 (180W is column 0).
    assert tuple(rgb[0, 4]) == (255, 128, 255)


def test_northward_and_eastward_signs():
    u = np.zeros((3, 4))
    v = np.zeros((3, 4))
    u[1, 0], v[1, 1] = 10.0, 10.0  # eastward at 0E, northward at 90E
    rgb = wind.encode_rgb(u, v)
    assert tuple(rgb[1, 2][:2]) == (255, 128)  # 0E -> column ni/2
    assert tuple(rgb[1, 3][:2]) == (128, 255)


def test_rejects_missing_values():
    u = np.ones((3, 4))
    u[0, 0] = np.nan
    with pytest.raises(ValueError):
        wind.encode_rgb(u, np.ones((3, 4)))
