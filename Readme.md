# WallManAssets

## Live weather feed

The ported Pixel live wallpapers download three weather files that Google stopped
updating in 2019 and 2021. They are now regenerated every six hours from NOAA GFS
by `.github/workflows/live-weather.yml` (code and documentation in
[`weather/`](weather/README.md)), and published on the orphan branch
[`live-weather`](https://github.com/marcoslor/WallManAssets/tree/live-weather):

| File | URL | Replaces |
| --- | --- | --- |
| 500 hPa wind | `https://raw.githubusercontent.com/marcoslor/WallManAssets/live-weather/gfs_wind_500.jpg` | `https://www.gstatic.com/pixel/livewallpaper/windy/gfs_wind_500.jpg` |
| 1000 hPa wind | `https://raw.githubusercontent.com/marcoslor/WallManAssets/live-weather/gfs_wind_1000.jpg` | `https://www.gstatic.com/pixel/livewallpaper/windy/gfs_wind_1000.jpg` |
| Thunderstorms | `https://raw.githubusercontent.com/marcoslor/WallManAssets/live-weather/storm_locations` | `https://www.gstatic.com/pixel/livewallpaper/myworld/storm_locations` |
| Metadata | `https://raw.githubusercontent.com/marcoslor/WallManAssets/live-weather/meta.json` | (new: GFS cycle, generation time, checksums) |

Each file keeps the byte format the apps were built for. The wind JPEGs are
1440 x 721 with the unit wind direction in R/G and normalised speed in B, and the
storm file uses the same protobuf schema with about 90 points. The storm points
are a model-derived proxy (CAPE x convective precipitation), not observed
lightning.

**Source and licence:** NOAA Global Forecast System (GFS) 0.25 degree, read from
the NOAA Open Data Dissemination bucket `noaa-gfs-bdp-pds` on AWS. GFS output is
produced by NOAA/NCEP, a US Government agency, and is in the public domain. This
feed is not an official NOAA product and NOAA does not endorse it.
