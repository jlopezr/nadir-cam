#!/usr/bin/env python3
"""Render an orthophoto preview of a nadir-photo flight plan.

The generated PNG is a planning aid: translucent polygons are the expected
flat-ground footprint of each photo and numbered dots are their camera centres.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw
from pyproj import Transformer

from nadircam.config.sources import DEFAULT_ORTHOPHOTO_SOURCE
from nadircam.planning.flight_plan import (
    Coordinate,
    FlightPlan,
    plan_nadir_photo_positions_from_three_corners,
)
from nadircam.rendering.wms import fetch_wms_image


def footprint_polygons_3857(plan: FlightPlan) -> list[list[tuple[float, float]]]:
    """Project the footprint geometry already contained in ``plan`` to EPSG:3857."""
    to_mercator = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    return [
        [to_mercator.transform(corner.lon_deg, corner.lat_deg) for corner in footprint.corners]
        for footprint in plan.footprints
    ]


def _pixel(point: tuple[float, float], bbox: tuple[float, float, float, float], width: int, height: int) -> tuple[float, float]:
    minx, miny, maxx, maxy = bbox
    x, y = point
    return ((x - minx) * width / (maxx - minx), (maxy - y) * height / (maxy - miny))


def _prepare_preview_map(plan: FlightPlan, wms_url: str, layer: str, map_size_px: int) -> tuple[list[list[tuple[float, float]]], tuple[float, float, float, float], Image.Image]:
    """Fetch one shared orthophoto and calculate its common preview extent."""
    polygons = footprint_polygons_3857(plan)
    if not polygons:
        raise ValueError("flight plan contains no waypoints")
    xs = [x for polygon in polygons for x, _ in polygon]
    ys = [y for polygon in polygons for _, y in polygon]
    # A small margin makes edge footprints visible and provides a clean frame.
    padding = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.04
    bbox = (min(xs) - padding, min(ys) - padding, max(xs) + padding, max(ys) + padding)
    background = fetch_wms_image(wms_url, layer, bbox, map_size_px, map_size_px, "image/png", "1.3.0", 30).convert("RGBA")
    return polygons, bbox, background


def _draw_survey_corners(draw: ImageDraw.ImageDraw, bbox: tuple[float, float, float, float], size: tuple[int, int], survey_corners: tuple[Coordinate, Coordinate, Coordinate] | None) -> None:
    if not survey_corners:
        return
    to_mercator = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    for label, corner in zip("ABC", survey_corners):
        point = to_mercator.transform(corner.lon_deg, corner.lat_deg)
        x, y = _pixel(point, bbox, *size)
        radius = 9
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(255, 215, 0, 255), outline=(30, 30, 30, 255), width=2)
        draw.text((x + 11, y - 11), label, fill=(20, 20, 20, 255), stroke_width=2, stroke_fill=(255, 255, 255, 255))


def render_preview(plan: FlightPlan, wms_url: str, layer: str, out_path: str,
                   map_size_px: int = 1800,
                   survey_corners: tuple[Coordinate, Coordinate, Coordinate] | None = None,
                   prepared_map: tuple[list[list[tuple[float, float]]], tuple[float, float, float, float], Image.Image] | None = None) -> None:
    """Save an annotated overview using the plan's own footprint geometry."""
    polygons, bbox, background = prepared_map or _prepare_preview_map(plan, wms_url, layer, map_size_px)
    overlay = Image.new("RGBA", background.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for polygon in polygons:
        pixels = [_pixel(point, bbox, *background.size) for point in polygon]
        draw.polygon(pixels, fill=(30, 144, 255, 35), outline=(0, 90, 190, 190), width=2)

    # Draw centres after every filled polygon, otherwise overlapping later
    # footprints can hide earlier markers and their sequence numbers.
    for waypoint, polygon in zip(plan.waypoints, polygons):
        centre = _pixel((sum(x for x, _ in polygon) / 4, sum(y for _, y in polygon) / 4), bbox, *background.size)
        radius = 5
        draw.ellipse((centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius), fill=(220, 20, 60, 255), outline=(255, 255, 255, 255), width=1)
        draw.text((centre[0] + 7, centre[1] - 7), str(waypoint.index), fill=(20, 20, 20, 255), stroke_width=2, stroke_fill=(255, 255, 255, 230))

    _draw_survey_corners(draw, bbox, background.size, survey_corners)

    Image.alpha_composite(background, overlay).convert("RGB").save(out_path)


def render_individual_previews(plan: FlightPlan, wms_url: str, layer: str, output_dir: str,
                               map_size_px: int = 1800,
                               survey_corners: tuple[Coordinate, Coordinate, Coordinate] | None = None,
                               prepared_map: tuple[list[list[tuple[float, float]]], tuple[float, float, float, float], Image.Image] | None = None) -> None:
    """Save one preview per photo, highlighting its centre and footprint.

    The background orthophoto is downloaded once; every generated file shares
    the same extent, which makes them easy to compare or turn into an animation.
    """
    polygons, bbox, background = prepared_map or _prepare_preview_map(plan, wms_url, layer, map_size_px)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    pixel_polygons = [[_pixel(point, bbox, *background.size) for point in polygon] for polygon in polygons]
    for waypoint, polygon, pixels in zip(plan.waypoints, polygons, pixel_polygons):
        overlay = Image.new("RGBA", background.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for other_pixels in pixel_polygons:
            draw.line(other_pixels + [other_pixels[0]], fill=(60, 60, 60, 75), width=1)
        draw.polygon(pixels, fill=(255, 215, 0, 65), outline=(220, 20, 60, 255), width=4)
        centre = _pixel((sum(x for x, _ in polygon) / 4, sum(y for _, y in polygon) / 4), bbox, *background.size)
        radius = 10
        draw.ellipse((centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius), fill=(220, 20, 60, 255), outline=(255, 255, 255, 255), width=2)
        draw.text((centre[0] + 13, centre[1] - 13), str(waypoint.index), fill=(20, 20, 20, 255), stroke_width=2, stroke_fill=(255, 255, 255, 255))
        _draw_survey_corners(draw, bbox, background.size, survey_corners)
        Image.alpha_composite(background, overlay).convert("RGB").save(destination / f"photo-{waypoint.index:03d}.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render planned nadir-photo coverage over an orthophoto.")
    parser.add_argument("--corner-a", nargs=2, type=float, metavar=("LAT", "LON"), help="Shared rectangle corner")
    parser.add_argument("--corner-b", nargs=2, type=float, metavar=("LAT", "LON"), help="Adjacent corner along image-right/cross-track")
    parser.add_argument("--corner-c", nargs=2, type=float, metavar=("LAT", "LON"), help="Adjacent corner along image-top/along-track")
    parser.add_argument("--alt", type=float, default=120, help="AGL altitude in metres")
    parser.add_argument("--horizontal-overlap", type=float, default=0.70)
    parser.add_argument("--vertical-overlap", type=float, default=0.80)
    parser.add_argument("--hfov", type=float, default=70)
    parser.add_argument("--width", type=int, default=4000, help="Camera image width in pixels")
    parser.add_argument("--height", type=int, default=3000, help="Camera image height in pixels")
    parser.add_argument("--wms-url", default=DEFAULT_ORTHOPHOTO_SOURCE.wms_url)
    parser.add_argument("--layer", default=DEFAULT_ORTHOPHOTO_SOURCE.layer)
    parser.add_argument("--map-size", type=int, default=1800, help="Output PNG width and height")
    parser.add_argument("--out", default="flight-plan-preview.png")
    parser.add_argument("--individual-images", metavar="DIRECTORY", help="Also save one highlighted PNG per photo in this directory")
    args = parser.parse_args()
    specified = (args.corner_a, args.corner_b, args.corner_c)
    if not any(specified):
        # Default, north-aligned rectangle in central Barcelona.
        args.corner_a = (41.3840, 2.1700)
        args.corner_b = (41.3840, 2.1750)
        args.corner_c = (41.3860, 2.1700)
    elif not all(specified):
        parser.error("provide all three corners (--corner-a, --corner-b, and --corner-c)")
    return args


if __name__ == "__main__":
    args = parse_args()
    corners = (Coordinate(*args.corner_a), Coordinate(*args.corner_b), Coordinate(*args.corner_c))
    plan = plan_nadir_photo_positions_from_three_corners(
        *corners, args.alt, args.horizontal_overlap, args.vertical_overlap, args.hfov,
        args.width, args.height,
    )
    prepared_map = _prepare_preview_map(plan, args.wms_url, args.layer, args.map_size)
    render_preview(plan, args.wms_url, args.layer, args.out, args.map_size, corners, prepared_map)
    if args.individual_images:
        render_individual_previews(plan, args.wms_url, args.layer, args.individual_images,
                                   args.map_size, corners, prepared_map)
    print(f"Saved {args.out} with {len(plan.waypoints)} photo centres.")
    if args.individual_images:
        print(f"Saved {len(plan.waypoints)} highlighted photo previews in {args.individual_images}.")
