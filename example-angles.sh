#!/usr/bin/env bash
# Render a flat-ground angle sweep to compare yaw, pitch, and roll.

set -euo pipefail

run_case() {
  local axis="$1"
  local angle="$2"
  local output="$3"

  python nadir_cam.py \
    --wms-url "https://www.ign.es/wms-inspire/pnoa-ma" \
    --layer "OI.OrthoimageCoverage" \
    --lat 41.525242092699614 \
    --lon 0.061412513999926206 \
    --alt 1000 \
    --yaw 0 \
    --roll 0 \
    --pitch 0 \
    "--${axis}" "${angle}" \
    --hfov 70 \
    --width 1280 \
    --height 720 \
    --out "${output}"

  echo "Generated: ${output}"
}

run_case yaw 0 yaw00.png
run_case yaw 45 yaw45.png
run_case yaw 90 yaw90.png

run_case pitch 0 pitch00.png
run_case pitch 10 pitch10.png
run_case pitch 20 pitch20.png
run_case pitch 30 pitch30.png
run_case pitch 45 pitch45.png

run_case roll 0 roll00.png
run_case roll 10 roll10.png
run_case roll 20 roll20.png
run_case roll 30 roll30.png
run_case roll 45 roll45.png
