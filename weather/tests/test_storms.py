import struct

import numpy as np
import pytest

from conftest import read_fixture
from live_weather import storms, validate

MM_PER_H = 1.0 / 3600.0  # kg m-2 s-1 per mm/h


def test_reference_decodes_with_our_schema():
    data = read_fixture("storm_locations")
    points = storms.decode_locations(data)
    assert len(points) == 90
    lats = np.array([p[0] for p in points])
    lngs = np.array([p[1] for p in points])
    assert np.all(np.abs(lats) <= 90) and np.all((lngs >= -180) & (lngs < 180))
    # Two-decimal degrees, longitude in [-180, 180): a storm near Bogota and one near Denver.
    assert any(abs(la - 6.70) < 1e-4 and abs(lo + 76.49) < 1e-4 for la, lo in points)
    assert any(abs(la - 39.69) < 1e-4 and abs(lo + 103.06) < 1e-4 for la, lo in points)
    assert np.allclose(np.round(lats, 2), lats, atol=1e-4)


def test_reference_round_trips_byte_for_byte():
    data = read_fixture("storm_locations")
    assert storms.encode_locations(storms.decode_locations(data)) == data


def test_reference_passes_validation():
    assert validate.validate_storms(read_fixture("storm_locations")) == {"count": 90}


def test_encoding_layout():
    data = storms.encode_locations([(1.5, -2.25)])
    assert data == b"\x0a\x0a\x0d" + struct.pack("<f", 1.5) + b"\x15" + struct.pack("<f", -2.25)


def test_decoder_skips_unknown_fields_and_defaults_missing_ones():
    inner = b"\x15" + struct.pack("<f", 7.0) + b"\x18\x05"  # lng only, plus unknown varint field 3
    data = b"\x0a" + bytes([len(inner)]) + inner + b"\x10\x01"  # plus unknown top-level field 2
    assert storms.decode_locations(data) == [(0.0, 7.0)]


def test_decoder_rejects_truncation():
    data = storms.encode_locations([(1.0, 2.0)])
    with pytest.raises(ValueError):
        storms.decode_locations(data[:-2])


def blob(field, lat, lon, peak, sigma=0.5):
    nj, ni = field.shape
    lats = 90.0 - np.arange(nj) * 0.25
    lons = np.arange(ni) * 0.25
    dlon = (lons - lon + 180.0) % 360.0 - 180.0
    d2 = (lats[:, None] - lat) ** 2 + dlon[None, :] ** 2
    field += peak * np.exp(-d2 / (2 * sigma ** 2))


def grid():
    return np.zeros((721, 1440))


def test_proxy_units_thresholds_and_ocean_weight():
    cape = np.array([[1000.0, 1000.0, 100.0, 1000.0]])
    cprat = np.array([[2.0, 2.0, 2.0, 0.5]]) * MM_PER_H
    land = np.array([[1.0, 0.0, 1.0, 1.0]])
    p = storms.lightning_proxy(cape, cprat, land)
    assert p[0, 0] == pytest.approx(2000.0)            # J/kg * mm/h over land
    assert p[0, 1] == pytest.approx(2000.0 * storms.OCEAN_WEIGHT)
    assert p[0, 2] == 0.0                              # CAPE below minimum
    assert p[0, 3] == 0.0                              # rain below minimum


def test_proxy_treats_missing_as_zero():
    nan = np.array([[np.nan]])
    assert storms.lightning_proxy(nan, nan, nan)[0, 0] == 0.0


def test_storm_centroids_signs_and_order():
    p = grid()
    blob(p, 39.75, 360 - 104.75, 20000)   # Colorado: north, west
    blob(p, -15.0, 47.5, 10000)           # Madagascar: south, east
    points = storms.find_storms(p)
    assert len(points) >= 2
    (lat0, lng0), (lat1, lng1) = points[0], points[1]
    assert lat0 == pytest.approx(39.75, abs=0.05) and lng0 == pytest.approx(-104.75, abs=0.05)
    assert lat1 == pytest.approx(-15.0, abs=0.05) and lng1 == pytest.approx(47.5, abs=0.05)


def test_storm_across_the_dateline():
    p = grid()
    blob(p, -17.0, 180.0, 20000)
    (lat, lng), *_ = storms.find_storms(p)
    assert lat == pytest.approx(-17.0, abs=0.05)
    assert abs(abs(lng) - 180.0) < 0.05 and -180.0 <= lng < 180.0


def test_weak_and_polar_cells_are_ignored():
    p = grid()
    blob(p, 10.0, 20.0, storms.PROXY_MIN * 0.9)
    blob(p, 80.0, 20.0, 50000)
    assert storms.find_storms(p) == []


def test_peaks_are_separated_and_boxes_capped():
    p = grid()
    rng = np.random.default_rng(1)
    # One large, noisy convective complex spanning several boxes.
    p[300:340, 100:200] = 5000 + 4000 * rng.random((40, 100))
    points = storms.find_storms(p, max_points=1000)
    a = np.array(points)
    for i, (la, lo) in enumerate(a):
        d = np.hypot(a[:, 0] - la, (a[:, 1] - lo) * np.cos(np.radians(la)))
        d[i] = 1e9
        assert d.min() >= storms.PEAK_SEPARATION * 0.25 * 0.6  # centroids drift < a cell
    boxes = {}
    for la, lo in points:
        key = (int(np.floor(la / storms.BOX_DEG)), int(np.floor(lo / storms.BOX_DEG)))
        boxes[key] = boxes.get(key, 0) + 1
    assert max(boxes.values()) <= storms.MAX_PER_BOX
    assert len(storms.find_storms(p)) <= storms.MAX_POINTS


def test_count_is_capped_near_reference():
    p = grid()
    rng = np.random.default_rng(2)
    for _ in range(400):
        blob(p, rng.uniform(-40, 40), rng.uniform(0, 360), rng.uniform(2000, 20000), sigma=0.3)
    data = storms.encode_locations(storms.find_storms(p))
    assert validate.validate_storms(data)["count"] == storms.MAX_POINTS


@pytest.mark.parametrize("points,reason", [
    ([], "count"),
    ([(10.0, 10.0)] * (storms.MAX_POINTS + 1), "count"),
    ([(10.0, 10.0)] * 20 + [(85.0, 10.0)], "latitude"),
    ([(10.0, 10.0)] * 20 + [(10.0, 180.0)], "longitude"),
    ([(10.0, 10.0)] * 20 + [(float("nan"), 10.0)], "non-finite"),
])
def test_validation_rejects_bad_storms(points, reason):
    with pytest.raises(validate.InvalidOutput, match=reason):
        validate.validate_storms(storms.encode_locations(points))


def test_validation_rejects_garbage():
    with pytest.raises(validate.InvalidOutput):
        validate.validate_storms(b"\x0a\xff")


def test_equator_is_not_negative_zero():
    p = grid()
    blob(p, 0.0, 30.0, 20000)
    (lat, _), *_ = storms.find_storms(p)
    data = storms.encode_locations([(lat, 30.0)])
    assert data[3:7] != b"\x00\x00\x00\x80"
