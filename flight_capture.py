#!/usr/bin/env python3
"""Generate a nadir flight plan and render one synthetic image per waypoint."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from flight_plan import Coordinate, FlightPlan, plan_nadir_photo_positions_from_three_corners
from map_sources import DEFAULT_ORTHOPHOTO_SOURCE


DEFAULT_DEM_WCS_URL = "https://servicios.idee.es/wcs-inspire/mdt"
DEFAULT_DEM_COVERAGE = "Elevacion4258_25"


def build_render_command(args: argparse.Namespace, waypoint, heading_deg: float, output_path: Path) -> list[str]:
    """Build the existing renderer command for one planned camera position."""
    root = Path(__file__).parent
    margin = args.margin if args.margin is not None else (1.15 if args.camera == "nadir" else 1.35)
    common = [
        "--lat", str(waypoint.lat_deg), "--lon", str(waypoint.lon_deg),
        "--alt", str(args.alt), "--roll", "0", "--pitch", "0", "--yaw", str(heading_deg),
        "--hfov", str(args.hfov), "--width", str(args.width), "--height", str(args.height),
        "--out", str(output_path), "--timeout", str(args.timeout),
    ]
    if args.camera == "nadir":
        return [
            sys.executable, str(root / "nadir_cam.py"),
            "--wms-url", args.wms_url, "--layer", args.layer,
            "--wms-version", args.wms_version, "--format", args.format,
            "--margin", str(margin),
            *common,
        ]
    return [
        sys.executable, str(root / "terrain_cam.py"),
        "--ortho-wms-url", args.ortho_wms_url, "--ortho-layer", args.ortho_layer,
        "--dem-wcs-url", args.dem_wcs_url, "--dem-coverage", args.dem_coverage,
        "--ortho-wms-version", args.ortho_wms_version, "--ortho-format", args.ortho_format,
        "--dem-wcs-version", args.dem_wcs_version, "--dem-format", args.dem_format,
        "--src-width", str(args.src_width), "--src-height", str(args.src_height),
        "--margin", str(margin), "--terrain-extra-m", str(args.terrain_extra_m),
        "--march-steps", str(args.march_steps), "--bisection-steps", str(args.bisection_steps),
        "--chunk-size", str(args.chunk_size),
        *common,
    ]


def capture_plan(args: argparse.Namespace, plan: FlightPlan, output_dir: Path) -> None:
    """Render every waypoint and retain the plan metadata beside the images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "flight-plan.json").write_text(json.dumps(asdict(plan), indent=2) + "\n", encoding="utf-8")
    for waypoint in plan.waypoints:
        output_path = output_dir / f"photo-{waypoint.index:03d}.png"
        command = build_render_command(args, waypoint, plan.heading_deg, output_path)
        print(f"[{waypoint.index}/{len(plan.waypoints)}] Rendering {output_path.name}", flush=True)
        subprocess.run(command, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan a rectangular nadir flight and render every planned photo.")
    parser.add_argument("--corner-a", nargs=2, type=float, metavar=("LAT", "LON"), required=True, help="Shared rectangle corner")
    parser.add_argument("--corner-b", nargs=2, type=float, metavar=("LAT", "LON"), required=True, help="Adjacent corner along image-right/cross-track")
    parser.add_argument("--corner-c", nargs=2, type=float, metavar=("LAT", "LON"), required=True, help="Adjacent corner along image-top/along-track")
    parser.add_argument("--camera", choices=("nadir", "terrain"), default="nadir", help="Renderer to use (default: nadir)")
    parser.add_argument("--alt", type=float, default=120, help="AGL altitude in metres")
    parser.add_argument("--horizontal-overlap", type=float, default=0.70)
    parser.add_argument("--vertical-overlap", type=float, default=0.80)
    parser.add_argument("--hfov", type=float, default=70)
    parser.add_argument("--width", type=int, default=4000, help="Camera image width in pixels")
    parser.add_argument("--height", type=int, default=3000, help="Camera image height in pixels")
    parser.add_argument("--out-dir", required=True, help="Directory for photo-001.png, flight-plan.json, etc.")
    parser.add_argument("--timeout", type=float, default=30.0)

    nadir = parser.add_argument_group("nadir camera options")
    nadir.add_argument("--wms-url", default=DEFAULT_ORTHOPHOTO_SOURCE.wms_url)
    nadir.add_argument("--layer", default=DEFAULT_ORTHOPHOTO_SOURCE.layer)
    nadir.add_argument("--wms-version", default=DEFAULT_ORTHOPHOTO_SOURCE.wms_version)
    nadir.add_argument("--format", default=DEFAULT_ORTHOPHOTO_SOURCE.image_format)
    nadir.add_argument("--margin", type=float, help="Extra footprint margin; defaults to the selected renderer's normal value")

    terrain = parser.add_argument_group("terrain camera options")
    terrain.add_argument("--ortho-wms-url", default=DEFAULT_ORTHOPHOTO_SOURCE.wms_url)
    terrain.add_argument("--ortho-layer", default=DEFAULT_ORTHOPHOTO_SOURCE.layer)
    terrain.add_argument("--ortho-wms-version", default=DEFAULT_ORTHOPHOTO_SOURCE.wms_version)
    terrain.add_argument("--ortho-format", default=DEFAULT_ORTHOPHOTO_SOURCE.image_format)
    terrain.add_argument("--dem-wcs-url", default=DEFAULT_DEM_WCS_URL)
    terrain.add_argument("--dem-coverage", default=DEFAULT_DEM_COVERAGE)
    terrain.add_argument("--dem-wcs-version", default="2.0.1")
    terrain.add_argument("--dem-format", default="image/tiff")
    terrain.add_argument("--src-width", type=int, default=2048)
    terrain.add_argument("--src-height", type=int, default=2048)
    terrain.add_argument("--terrain-extra-m", type=float, default=100.0)
    terrain.add_argument("--march-steps", type=int, default=64)
    terrain.add_argument("--bisection-steps", type=int, default=12)
    terrain.add_argument("--chunk-size", type=int, default=20000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    plan = plan_nadir_photo_positions_from_three_corners(
        Coordinate(*args.corner_a), Coordinate(*args.corner_b), Coordinate(*args.corner_c),
        args.alt, args.horizontal_overlap, args.vertical_overlap, args.hfov, args.width, args.height,
    )
    capture_plan(args, plan, Path(args.out_dir))
    print(f"Saved {len(plan.waypoints)} {args.camera} images to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
