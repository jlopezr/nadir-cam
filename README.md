# Virtual Nadir and Oblique Camera from WMS

Generate a synthetic camera image from aerial imagery served through WMS. Given a camera position, altitude, orientation, field of view, and output resolution, the scripts retrieve the required orthophoto and render the view the camera would see.

The repository includes two renderers:

| Script | Terrain model | Use case |
| --- | --- | --- |
| `nadir-render` | Flat ground plane | Fast nadir or oblique previews |
| `terrain-render` | DEM retrieved through WCS | Terrain-aware views, especially in hilly areas |

It also includes flight-planning and image-processing workflows:

| Module | Responsibility |
| --- | --- |
| `nadircam.planning.flight_plan` | Pure geometry: validates survey inputs and produces ordered photo centres plus each photo's four ground-footprint corners. It makes no network or image requests. |
| `nadircam.workflows.preview` | Presentation: fetches one orthophoto and renders either an overview or highlighted per-photo images from an existing `FlightPlan`. |

`nadircam.rendering.wms` is the shared WMS image client used by both camera renderers and
flight-plan previews. This keeps map retrieval independent of the planning and
visualisation logic.

Transient WMS errors are retried automatically: network failures and HTTP 429,
500, 502, 503, and 504 receive up to four retries with exponential backoff and
small jitter. A server-provided `Retry-After` delay is honoured (up to one
minute); invalid requests and other client errors fail immediately.

## Configure the default orthophoto

Edit [sources.py](src/nadircam/config/sources.py) to change the default WMS,
layer, version, and format for every command. For example, to use ICGC's
current Catalonia orthophoto:

```python
DEFAULT_ORTHOPHOTO_SOURCE = OrthophotoSource(
    wms_url="https://geoserveis.icgc.cat/servei/catalunya/orto-territorial/wms",
    layer="ortofoto_color_vigent",
)
```

Command-line options (`--wms-url` and `--layer`, or `--ortho-wms-url` and
`--ortho-layer`) still take precedence for a single invocation.

`flight-capture` combines the planner with either renderer, saving one
synthetic camera image for every waypoint in a flight plan.

## How it works

Both scripts:

1. Convert the input latitude and longitude to Web Mercator (`EPSG:3857`).
2. Build a pinhole camera from the image size and horizontal field of view.
3. Apply the specified roll, pitch, and yaw to the camera rays.
4. Retrieve the orthophoto that covers the projected ground footprint from a WMS server.
5. Render the resulting image.

`nadir-render` intersects rays with a flat plane at `z = 0` and uses a perspective transform. `terrain-render` also downloads elevation data through WCS and performs per-pixel ray/terrain intersections, so the terrain affects the result.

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

Create the managed environment and install the project dependencies:

```bash
uv sync
```

This installs the package from `src/` and its commands into the project
environment managed by `uv`.

Run the test suite with:

```bash
uv run python -m unittest discover -s tests -v
```

## Code layout

The main package lives in `src/nadircam/`:

```text
config/     default WMS providers
planning/   geometry and flight planning
rendering/  WMS client and nadir/terrain renderers
workflows/  batch capture, preview, stitching, reference, and evaluation
```

After installing the package, use the commands
`nadir-render`, `terrain-render`, `flight-plan`, `flight-capture`,
`flight-preview`, `flight-stitch`, `flight-reference` y `flight-evaluate`.

The suite includes a real WMS integration test in Barcelona. It automatically
checks that `yaw=0` makes the image top point north and `yaw=90` point east.
Running the full suite therefore requires network access and the ICGC WMS.

## Quick start: flat-ground rendering

```bash
uv run nadir-render \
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

The command saves `frame.png` and prints the projected ground corners and WMS bounding box.

## Terrain-aware rendering

Use `terrain-render` when elevation changes matter. It needs both an orthophoto WMS service and a DEM WCS service:

```bash
uv run terrain-render \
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

The supplied examples are in `examples/`. Run one from the repository root,
for example: `./examples/example-madrid.sh`.

## Planning a nadir photo grid

`flight-plan` produces the camera-centre coordinates required to cover a
rectangular area with overlapping straight-down photos. For an oriented
rectangle, use three adjacent corners: A is the shared corner, B is the end of
the cross-track/right edge, and C is the end of the along-track/top edge.
These must be in counter-clockwise order (A, B, C). Overlaps are fractions
(`0.7` is 70%), and altitude is AGL in metres.

If the requested spacing does not exactly divide the area, the planner spreads
the remainder evenly across the row or column. The plan therefore remains
symmetric, and the actual overlap is equal to or greater than requested.

```bash
uv run flight-plan \
  --corner-a 41.3840 2.1700 \
  --corner-b 41.3840 2.1750 \
  --corner-c 41.3860 2.1700 \
  --alt 120 \
  --horizontal-overlap 0.70 \
  --vertical-overlap 0.80 \
  --hfov 70 \
  --width 4000 --height 3000
```

It writes JSON containing footprint size and spacing in metres, ordered
waypoints, and the four geographic footprint corners for every waypoint. The
waypoints are arranged in a serpentine pattern to avoid empty return legs.
`--heading` is optional in two-corner mode and uses `0=north`, clockwise
positive; at non-zero headings some centres may lie just outside the requested
rectangle so the rotated camera footprints still cover it. This planner assumes
flat ground and a truly nadir camera.

To see the plan over a single orthophoto, run the companion preview program:

```bash
uv run flight-preview --out flight-plan-preview.png
```

It has sensible defaults for a small area in Barcelona. Use the same planning
arguments shown above to replace them. The output marks the defining corners
`A`, `B`, and `C` in yellow, every centre in red, and every expected camera
footprint in translucent blue. The three corners determine the camera heading;
the preview camera remains nadir (zero roll and pitch).

To create one image per planned photo, each with its own footprint highlighted,
add an output directory:

```bash
uv run flight-preview --individual-images highlighted-photos
```

This writes files such as `highlighted-photos/photo-001.png`. The highlighted
footprint is yellow with a red outline; all other planned footprints are shown
as faint grey outlines for context.

## Rendering every flight-plan photo

`flight-capture` plans the flight from three corners and renders every
planned photo into one directory. It also saves `flight-plan.json` there, so
each `photo-001.png`, `photo-002.png`, and so on can be matched to its centre
and footprint.

The default `--camera nadir` uses the flat-ground renderer:

```bash
uv run flight-capture \
  --corner-a 41.3840 2.1700 \
  --corner-b 41.3840 2.1750 \
  --corner-c 41.3860 2.1700 \
  --alt 120 \
  --horizontal-overlap 0.70 \
  --vertical-overlap 0.80 \
  --hfov 70 --width 4000 --height 3000 \
  --out-dir captured-photos
```

Use `--camera terrain` to invoke the terrain-aware renderer. Its WMS and DEM
options have the same names as `terrain-render`, including `--ortho-wms-url`,
`--ortho-layer`, `--dem-wcs-url`, and `--dem-coverage`. Every generated camera
is nadir: roll and pitch are fixed at zero, while yaw follows the heading
defined by corners A, B, and C. `--margin` has the selected renderer's usual
default (1.15 for `nadir`, 1.35 for `terrain`) unless you set it explicitly.

### Simulate capture errors

The ideal flight plan remains unchanged, but you can render each photo from a
perturbed pose to measure mosaic tolerance to navigation errors:

```bash
uv run flight-capture \
  --corner-a 41.3840 2.1700 \
  --corner-b 41.3840 2.1750 \
  --corner-c 41.3860 2.1700 \
  --out-dir ruido-1m \
  --position-noise-m 1.0 \
  --angle-noise-deg 0.25 \
  --seed 42
```

Both noise parameters are Gaussian standard deviations: position is perturbed
independently in east/north and angles in roll, pitch, and yaw. `--seed` makes
an experiment exactly reproducible. Alongside `flight-plan.json`, the output
directory contains `capture-poses.json` with the planned and simulated pose of
each photo. The defaults are zero, so normal capture behaviour is unchanged.

## Stitch an unreferenced photo mosaic

`flight-stitch` attempts to join overlapping photos in a directory without
using their coordinates or `flight-plan.json`. It uses visual image matches and
saves one mosaic; the result has no CRS, real scale, or geographic position.

```bash
uv run flight-stitch captured-photos-barcelona-2
```

By default it uses `photo-*.png`, downsamples every input to a maximum of
1600 px per side to limit memory, and saves `mosaic.png` in the same directory.
For a different output or resolution:

```bash
uv run flight-stitch captured-photos-barcelona-2 \
  --max-dimension 2500 \
  --out mosaico-barcelona.png
```

`scans` is the default mode and normally works best with nadir photos. If the
overlap contains too few visual features, OpenCV reports that it cannot
estimate the alignment.

## Evaluate a mosaic quantitatively

Create an orthorectified reference from the same WMS and the footprints stored
in `flight-plan.json`:

```bash
uv run flight-reference captured-photos-barcelona-2
```

This produces `reference.png`, representing the full area from above with no
stitching error. Then align the visual mosaic to that reference:

```bash
uv run flight-evaluate \
  captured-photos-barcelona-2/mosaic.png \
  captured-photos-barcelona-2/reference.png \
  --out captured-photos-barcelona-2/comparison.png \
  --metrics captured-photos-barcelona-2/comparison.json
```

The JSON report includes the number and ratio of valid matches, reprojection
error in pixels, reference coverage fraction, and mean RGB absolute error. A
low reprojection error and high inlier rate indicate good geometry; RGB error
is only comparable when both images come from the same WMS and date.
`comparison.png` blends the reference and aligned mosaic 50/50 for visual
inspection.

If a capture batch is interrupted, its mosaic and metrics are partial.
`reference_coverage_fraction` reports exactly how much of the reference is
covered; wait for every photo before treating the result as a final evaluation.

## Create an ODM orthophoto

`odm-orthophoto` prepares an [OpenDroneMap](https://www.opendronemap.org/)
project from a capture directory and runs ODM in Docker. It creates an
`images/` directory of relative links rather than copying the photos. By
default the ODM project is placed in `odm-datasets/<capture-directory-name>/`.
Docker must be installed and running.

```bash
uv run odm-orthophoto captured-photos-barcelona-noise-1m-025deg \
  --fast-orthophoto \
  --orthophoto-resolution 0.05
```

`--orthophoto-resolution` is expressed in cm/pixel. It is particularly useful
for these synthetic PNG images: without EXIF/GPS ODM cannot infer a real GSD,
so a coarse value can produce an orthophoto that is too small to evaluate.
Use `--project-dir` to override the output location, `--rerun-from
odm_orthophoto` to regenerate only the final stage, and `--dry-run` to inspect
the Docker command without running it.

For example, compare the resulting ODM orthophoto with the WMS reference:

```bash
uv run flight-evaluate \
  odm-datasets/captured-photos-barcelona-noise-1m-025deg/odm_orthophoto/odm_orthophoto.tif \
  captured-photos-barcelona-noise-1m-025deg/reference.png \
  --out odm-comparison.png \
  --metrics odm-comparison.json
```

### Shared parameter names

The planner and preview use the same command-line names as the camera
renderers wherever they represent the same quantity: `--alt` (AGL metres),
`--hfov` (degrees), `--width`, `--height`, `--wms-url`, and `--layer`. Flight
planning additionally needs `--horizontal-overlap`, `--vertical-overlap`, and
the three survey corners.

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

### `nadir-render`

| Option | Description |
| --- | --- |
| `--wms-url` | Base URL of the WMS service. |
| `--layer` | WMS layer to request. |
| `--wms-version` | WMS version; defaults to `1.3.0`. |
| `--format` | WMS image format; defaults to `image/png`. |
| `--margin` | Extra WMS bounding-box scale factor; defaults to `1.15`. |

### `terrain-render`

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
