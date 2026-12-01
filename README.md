# Virtual Nadir and Oblique Camera from WMS

Generate a synthetic camera image from aerial imagery served through WMS. Given a camera position, altitude, orientation, field of view, and output resolution, the scripts retrieve the required orthophoto and render the view the camera would see.

The repository includes two renderers:

| Script | Terrain model | Use case |
| --- | --- | --- |
| `nadir_cam.py` | Flat ground plane | Fast nadir or oblique previews |
| `terrain_cam.py` | DEM retrieved through WCS | Terrain-aware views, especially in hilly areas |

## How it works

Both scripts:

1. Convert the input latitude and longitude to Web Mercator (`EPSG:3857`).
2. Build a pinhole camera from the image size and horizontal field of view.
3. Apply the specified roll, pitch, and yaw to the camera rays.
4. Retrieve the orthophoto that covers the projected ground footprint from a WMS server.
5. Render the resulting image.

`nadir_cam.py` intersects rays with a flat plane at `z = 0` and uses a perspective transform. `terrain_cam.py` also downloads elevation data through WCS and performs per-pixel ray/terrain intersections, so the terrain affects the result.

## Assumptions and coordinate conventions

The camera pose uses these conventions:

- Input altitude is **AGL** (above ground level), in metres.
- The camera and drone are assumed to occupy the same point.
- The local world frame is **ENU**: `x` east, `y` north, `z` up.
- The neutral pose looks straight down; the top of the image points north and the right side points east.
- `yaw = 0` points north; positive yaw turns clockwise.
- Angles are expressed in degrees.
- Orthophotos are requested in `EPSG:3857`.

The flat-ground renderer deliberately does not model terrain, buildings, lens distortion, the horizon, or the sky. The terrain-aware renderer accounts for the DEM but still does not model buildings, vegetation, or lens distortion.

## Requirements

Python 3.10 or later is recommended.

Install the project dependencies:

```bash
pip install -r requirements.txt
```

For `nadir_cam.py` alone, `rasterio` is not required, although installing the full requirements file is the simplest option.

## Quick start: flat-ground rendering

```bash
python nadir_cam.py \
  --wms-url "https://www.ign.es/wms-inspire/pnoa-ma" \
  --layer "OI.OrthoimageCoverage" \
  --lat 40.4168 \
  --lon -3.7038 \
  --alt 120 \
  --roll 0 \
  --pitch 0 \
  --yaw 30 \
  --hfov 70 \
  --width 1280 \
  --height 720 \
  --out frame.png
```

The script saves the rendered image to `frame.png` and prints the projected ground corners and WMS bounding box.

## Terrain-aware rendering

Use `terrain_cam.py` when elevation changes matter. It needs both an orthophoto WMS service and a DEM WCS service:

```bash
python terrain_cam.py \
  --ortho-wms-url "https://www.ign.es/wms-inspire/pnoa-ma" \
  --ortho-layer "OI.OrthoimageCoverage" \
  --dem-wcs-url "https://servicios.idee.es/wcs-inspire/mdt" \
  --dem-coverage "Elevacion4258_25" \
  --lat 41.593333 \
  --lon 1.837556 \
  --alt 500 \
  --roll 0 \
  --pitch 12 \
  --yaw 135 \
  --hfov 70 \
  --width 1280 \
  --height 720 \
  --src-width 1536 \
  --src-height 1536 \
  --out terrain-view.png
```

The supplied `example*.sh` and `example-*.bat` files provide additional runnable examples. Run a Bash example with, for example, `./example-madrid.sh` after activating your Python environment.

## Command-line options

### Shared camera options

| Option | Description |
| --- | --- |
| `--lat`, `--lon` | Camera latitude and longitude in degrees. |
| `--alt` | Camera altitude AGL, in metres. |
| `--roll`, `--pitch`, `--yaw` | Camera orientation in degrees. Defaults to `0`. |
| `--hfov` | Horizontal field of view in degrees. |
| `--width`, `--height` | Output image dimensions in pixels. |
| `--out` | Output image path. |
| `--timeout` | HTTP request timeout in seconds. |

### `nadir_cam.py`

| Option | Description |
| --- | --- |
| `--wms-url` | Base URL of the WMS service. |
| `--layer` | WMS layer to request. |
| `--wms-version` | WMS version; defaults to `1.3.0`. |
| `--format` | WMS image format; defaults to `image/png`. |
| `--margin` | Extra WMS bounding-box scale factor; defaults to `1.15`. |

### `terrain_cam.py`

| Option | Description |
| --- | --- |
| `--ortho-wms-url`, `--ortho-layer` | Orthophoto WMS endpoint and layer. |
| `--dem-wcs-url`, `--dem-coverage` | DEM WCS endpoint and coverage identifier. |
| `--ortho-wms-version`, `--ortho-format` | Orthophoto WMS version and format. |
| `--dem-wcs-version`, `--dem-format` | DEM WCS version and format. Defaults are `2.0.1` and `image/tiff`. |
| `--src-width`, `--src-height` | Resolution requested for the source orthophoto and DEM. |
| `--margin` | Extra footprint scale factor. |
| `--terrain-extra-m` | Additional terrain bounding-box padding in metres. |
| `--march-steps`, `--bisection-steps` | Accuracy controls for ray/terrain intersection. |
| `--chunk-size` | Pixels processed per rendering chunk. |

## Limitations

- `EPSG:3857` is convenient for web mapping but is not a locally exact projection for precision photogrammetry.
- Very oblique views can include rays that do not intersect the terrain as expected.
- Output quality depends on the coverage and resolution of the upstream WMS and WCS services.
- The terrain renderer supports IGN coverage identifiers beginning with `Elevacion4258_` or `Elevacion25830_`.
