#!/usr/bin/env bash
# Terrain-aware oblique view over the Pyrenees.
# Uses the PNOA orthophoto WMS and the IGN WCS 2.0.1 DEM.

set -euo pipefail

uv run terrain-render \
  --ortho-wms-url "https://www.ign.es/wms-inspire/pnoa-ma" \
  --ortho-layer "OI.OrthoimageCoverage" \
  --dem-wcs-url "https://servicios.idee.es/wcs-inspire/mdt" \
  --dem-coverage "Elevacion4258_25" \
  --dem-wcs-version "2.0.1" \
  --dem-format "image/tiff" \
  --lat 42.6330 \
  --lon 0.0000 \
  --alt 800 \
  --roll 0 \
  --pitch 20 \
  --yaw 110 \
  --hfov 70 \
  --width 1280 \
  --height 720 \
  --src-width 1536 \
  --src-height 1536 \
  --timeout 40 \
  --out "test_dem_pirineos.png"

echo "OK. Image generated: test_dem_pirineos.png"
