#!/usr/bin/env bash
# Terrain-aware oblique view over the Montserrat Monastery area.
# Uses the PNOA orthophoto WMS and the IGN WCS 2.0.1 DEM.

set -euo pipefail

python terrain_cam.py \
  --ortho-wms-url "https://www.ign.es/wms-inspire/pnoa-ma" \
  --ortho-layer "OI.OrthoimageCoverage" \
  --dem-wcs-url "https://servicios.idee.es/wcs-inspire/mdt" \
  --dem-coverage "Elevacion4258_25" \
  --dem-wcs-version "2.0.1" \
  --dem-format "image/tiff" \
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
  --timeout 40 \
  --out "test_dem_montserrat.png"

echo "OK. Terrain-aware image generated: test_dem_montserrat.png"

# Flat-ground version of the same view, for comparison.
python nadir_cam.py \
  --wms-url "https://www.ign.es/wms-inspire/pnoa-ma" \
  --layer "OI.OrthoimageCoverage" \
  --lat 41.593333 \
  --lon 1.837556 \
  --alt 500 \
  --roll 0 \
  --pitch 12 \
  --yaw 135 \
  --hfov 70 \
  --width 1280 \
  --height 720 \
  --timeout 40 \
  --out "test_dem_montserrat-2.png"

echo "OK. Flat-ground image generated: test_dem_montserrat-2.png"
