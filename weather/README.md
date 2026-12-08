# Live weather generator

Replaces the three Google weather feeds the ported Pixel live wallpapers download,
which stopped updating in 2019 and 2021, with files generated every six hours from
NOAA GFS. The output is published on the orphan branch `live-weather`:

| Served at `https://raw.githubusercontent.com/marcoslor/WallManAssets/live-weather/…` | Replaces |
| --- | --- |
| `gfs_wind_500.jpg` | `https://www.gstatic.com/pixel/livewallpaper/windy/gfs_wind_500.jpg` |
| `gfs_wind_1000.jpg` | `https://www.gstatic.com/pixel/livewallpaper/windy/gfs_wind_1000.jpg` |
| `storm_locations` | `https://www.gstatic.com/pixel/livewallpaper/myworld/storm_locations` |
| `meta.json` | (new) cycle, generation time, sizes, checksums |

## Run

```sh
cd weather
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q             # LIVE_GFS=1 adds one test against the live bucket
.venv/bin/python -m live_weather --out out
```

The generator picks the newest GFS cycle whose files are complete on the bucket
(walking back up to two days), reads only the seven GRIB2 messages it needs by
HTTP byte range from each file's `.idx` inventory (about 4.3 MB a run), and retries
with backoff and timeouts. It writes the outputs only after all of them pass
validation (`live_weather/validate.py`); any failure exits non-zero and writes
nothing, so the workflow publishes nothing and the last good branch stays served.
Logs carry counts, sizes, cycle ids and durations only.

## Wind JPEGs

Derived from the app (`WindVectorField`, `ImageGapFinder`, `BlurUtils`,
`windy/particle_system.frag`, `windy/background.frag`) and proven against the
Google originals (`tests/test_wind_fidelity.py`):

* **Grid:** 1440 x 721, the GFS 0.25 degree grid (both levels; only the APK's
  bundled fallback `wind_cache_500.jpg` is 360 x 180). Row 0 is 90N, row 720 is
  90S. Column 0 is 180W, increasing east: GFS native column 0 is 0E, so the
  grid is rolled by half its width.
* **R, G:** the unit wind direction, `R = 0.5 + 0.5 u/|V|`, `G = 0.5 + 0.5 v/|V|`
  (u east, v north positive); the particle shader decodes `(rg - 0.5) * (1, -1)`,
  the minus flipping north-up data into texture space. Particles move at one
  speed, only their direction comes from the data.
* **B:** `|V| / max|V|` over the field; `background.frag` mixes its two
  background colours by B.
* **JPEG:** baseline JFIF, 4:2:0 chroma, IJG quality 80 (identical quantisation
  tables to the originals). Unit-vector R/G can never be dark enough to trip the
  app's gap finder (luminance <= 0.05 after a 1/5 downscale).
* **Source fields:** `UGRD`/`VGRD` at 500 and 1000 mb from the analysis (`anl`,
  forecast hour 0), as the originals were.

How it was proven: the originals were matched against the archived GFS 0.25
degree fields of their day (NCAR RDA ds084.1). The analysis of 2019-06-12 06Z fits
best among the 00Z f003–f009 and 06Z f000–f003 candidates. Encoding that analysis
reproduces the originals to within JPEG noise. Mean absolute error per channel,
on a 0–255 scale, is R 3.2, G 2.1, B 3.3 at 500 hPa and R 5.9, G 3.7, B 5.4 at
1000 hPa. Correlation is 0.998 / 0.999 (R/G, 500 hPa).

Every alternative fits at least 4x worse in R/G: no longitude roll, south-up, a
negated u or v, swapped R/G, or a linear velocity scale of any range from ±5 to
±40 m/s. A fixed speed scale for B also fits worse. The zonal-mean R and G
profiles by latitude band match the originals within 0.03. The tests repeat all
of this on every run from `tests/fixtures/`: the original JPEGs, plus the 2019
u/v on every 4th grid point (int16 cm/s, 418 KB).

## Storms

`storm_locations` is `StormLocations { repeated LatLng locations = 1; }` with
`LatLng { float lat_deg = 1; float lng_deg = 2; }`, served raw. The original held
90 points rounded to 0.01 degree, longitude in [-180, 180), clustered on land
(29 occupied 10-degree boxes, at most 11 points in one). The app picks a random
point from the list for each of its 250 flashes, so the list is a set of places,
not a ranking.

GFS 0.25 degree has no lightning field (`LTNG` is in neither `pgrb2` nor
`pgrb2b`). Rather than threshold a single field such as `REFC` (composite
reflectivity) or `CAPE`, we use a published lightning parameterisation built
from model fields: **flash rate is proportional to CAPE x precipitation rate**
(Romps et al., *Science* 346:851, 2014). We take only the convective part of the
precipitation:

| Input | GFS record (file `f001`) |
| --- | --- |
| convective precipitation | `CPRAT:surface:0-1 hour ave fcst` (kg m-2 s-1, x 3600 = mm/h) |
| instability | `CAPE:surface:1 hour fcst` (J/kg) |
| land/sea | `LAND:surface:1 hour fcst` |

The analysis (`f000`) carries no 0–1 h precipitation mean, so forecast hour 1 is the
earliest with all three. Thresholds (`live_weather/storms.py`):

* a cell counts if CAPE >= 200 J/kg and convective rain >= 1 mm/h (deep, not
  shallow, convection), and |lat| <= 70;
* proxy = CAPE x rain, x 0.1 over water (LAND < 0.5): lightning is about ten
  times rarer over ocean for the same convective rain;
* proxy >= 1000 (J/kg)(mm/h) qualifies;
* local maxima at least 2 cells (0.5 degree) apart become storm cells, each the
  proxy-weighted centroid of its 3 x 3 neighbourhood;
* strongest first, at most 10 per 10-degree box, up to 90 points; validation
  requires 10 to 90.

## Workflow

`.github/workflows/live-weather.yml` runs at 04:15, 10:15, 16:15 and 22:15 UTC
(each GFS cycle's first hours land on AWS about 3.5 h after 00/06/12/18Z) and on
demand. It installs the pinned wheels, runs the tests, generates and validates,
then force-pushes a single-commit orphan `live-weather` branch with the three
files, `meta.json` and a README, so the branch never grows history. A final step
re-enables the workflow through the API on every run, so GitHub's 60-day
inactivity rule never switches the schedule off.

## Licence

GFS data is produced by NOAA/NCEP, a US Government agency, and is in the public
domain; the files here are derived from it, read from the NOAA Open Data
Dissemination bucket. This is not an official NOAA product and NOAA does not
endorse it. The test fixture
`gfs_2019061206_anl_uv_every4.npz` is derived from the same GFS data as archived
by NCAR RDA (ds084.1). The fixture JPEGs and `storm_locations` are the retired
Google files, kept only as the format reference.
