#!/usr/bin/env bash
# Simple terrain-aware nadir view over central Madrid.
# Uses the PNOA orthophoto WMS and the IGN WCS 2.0.1 DEM.

set -euo pipefail

python terrain_cam.py \
  --ortho-wms-url "https://www.ign.es/wms-inspire/pnoa-ma" \
  --ortho-layer "OI.OrthoimageCoverage" \
  --dem-wcs-url "https://servicios.idee.es/wcs-inspire/mdt" \
  --dem-coverage "Elevacion4258_25" \
  --dem-wcs-version "2.0.1" \
  --dem-format "image/tiff" \
  --lat 40.4168 \
  --lon -3.7038 \
  --alt 120 \
  --roll 0 \
  --pitch 0 \
  --yaw 0 \
  --hfov 70 \
  --width 1280 \
  --height 720 \
  --src-width 1024 \
  --src-height 1024 \
  --timeout 30 \
  --out "test_dem_madrid.png"

echo "OK. Image generated: test_dem_madrid.png"
