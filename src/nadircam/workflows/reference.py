#!/usr/bin/env python3
"""Fetch an orthorectified WMS reference covering a saved flight plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyproj import Transformer

from nadircam.config.sources import DEFAULT_ORTHOPHOTO_SOURCE
from nadircam.rendering.wms import fetch_wms_image


def plan_bbox_3857(plan_data: dict) -> tuple[float, float, float, float]:
    """Return the Web-Mercator bounding box containing every photo footprint."""
    to_mercator = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    points = [
        to_mercator.transform(corner["lon_deg"], corner["lat_deg"])
        for footprint in plan_data["footprints"]
        for corner in footprint["corners"]
    ]
    if not points:
        raise ValueError("flight plan contains no footprints")
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def dimensions_for_bbox(bbox: tuple[float, float, float, float], max_dimension: int) -> tuple[int, int]:
    """Choose image dimensions with the same aspect ratio as the ground bbox."""
    if max_dimension < 1:
        raise ValueError("max_dimension must be positive")
    minx, miny, maxx, maxy = bbox
    width_m, height_m = maxx - minx, maxy - miny
    if width_m <= 0 or height_m <= 0:
        raise ValueError("bounding box must have positive size")
    if width_m >= height_m:
        return max_dimension, max(1, round(max_dimension * height_m / width_m))
    return max(1, round(max_dimension * width_m / height_m)), max_dimension


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a WMS reference image for a flight-plan.json file.")
    parser.add_argument("flight_dir", type=Path, help="Directory containing flight-plan.json")
    parser.add_argument("--out", type=Path, help="Output PNG; default is <flight_dir>/reference.png")
    parser.add_argument("--max-dimension", type=int, default=4000, help="Largest output dimension in pixels")
    parser.add_argument("--wms-url", default=DEFAULT_ORTHOPHOTO_SOURCE.wms_url)
    parser.add_argument("--layer", default=DEFAULT_ORTHOPHOTO_SOURCE.layer)
    parser.add_argument("--wms-version", default=DEFAULT_ORTHOPHOTO_SOURCE.wms_version)
    parser.add_argument("--format", default=DEFAULT_ORTHOPHOTO_SOURCE.image_format)
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    plan_path = args.flight_dir / "flight-plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    bbox = plan_bbox_3857(plan)
    width, height = dimensions_for_bbox(bbox, args.max_dimension)
    image = fetch_wms_image(args.wms_url, args.layer, bbox, width, height, args.format, args.wms_version, args.timeout)
    output_path = args.out or args.flight_dir / "reference.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    print(f"Saved {width}x{height} orthorectified reference to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
