# live-weather

Machine-generated weather feed for the ported Pixel live wallpapers. This branch
is rewritten as a single commit every six hours by the `live-weather` workflow
on the default branch; do not commit here.

| File | Replaces | Content |
| --- | --- | --- |
| `gfs_wind_500.jpg` | `gstatic.com/pixel/livewallpaper/windy/gfs_wind_500.jpg` | 500 hPa wind, 1440 x 721 JPEG |
| `gfs_wind_1000.jpg` | `gstatic.com/pixel/livewallpaper/windy/gfs_wind_1000.jpg` | 1000 hPa wind, 1440 x 721 JPEG |
| `storm_locations` | `gstatic.com/pixel/livewallpaper/myworld/storm_locations` | thunderstorm points, protobuf |
| `meta.json` | | GFS cycle, generation time, sizes, checksums |

**Source:** NOAA Global Forecast System (GFS) 0.25 degree, from the NOAA Open Data
Dissemination bucket `noaa-gfs-bdp-pds` on AWS. GFS output is a work of the US
Government and is in the public domain. Not an official NOAA product; NOAA does
not endorse it. The storm points are a model-derived proxy, not observed lightning.
