#!/usr/bin/env python3
"""Plan centres for overlapping, nadir-looking photographs.

The input corners are geographic coordinates (latitude, longitude).  Planning
is done in the local UTM zone so that footprint sizes and overlap are measured
in metres.  ``heading_deg`` uses the same convention as the renderers in this
repository: 0 is north and positive values turn clockwise.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from typing import Iterable

from pyproj import CRS, Transformer


@dataclass(frozen=True)
class Coordinate:
    lat_deg: float
    lon_deg: float


@dataclass(frozen=True)
class PhotoWaypoint(Coordinate):
    """A photo centre, numbered in the order the aircraft should fly it."""

    index: int
    row: int
    column: int


@dataclass(frozen=True)
class PhotoFootprint:
    """Four ground corners of one photo, clockwise from image top-left."""

    waypoint_index: int
    corners: tuple[Coordinate, Coordinate, Coordinate, Coordinate]


@dataclass(frozen=True)
class FlightPlan:
    waypoints: list[PhotoWaypoint]
    footprints: list[PhotoFootprint]
    footprint_width_m: float
    footprint_height_m: float
    horizontal_spacing_m: float
    vertical_spacing_m: float
    heading_deg: float


def _make_footprints(
    waypoints: list[PhotoWaypoint],
    footprint_width_m: float,
    footprint_height_m: float,
    heading_deg: float,
) -> list[PhotoFootprint]:
    """Return geographic footprint corners for every waypoint in a plan."""
    if not waypoints:
        return []
    first = waypoints[0]
    utm = _local_utm_crs(first.lat_deg, first.lon_deg)
    to_local = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    to_wgs84 = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)
    heading = math.radians(heading_deg)
    right = (math.cos(heading), -math.sin(heading))
    top = (math.sin(heading), math.cos(heading))
    half_width = footprint_width_m / 2.0
    half_height = footprint_height_m / 2.0
    footprints = []
    for waypoint in waypoints:
        x, y = to_local.transform(waypoint.lon_deg, waypoint.lat_deg)
        corners = []
        for right_sign, top_sign in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
            corner_x = x + right_sign * half_width * right[0] + top_sign * half_height * top[0]
            corner_y = y + right_sign * half_width * right[1] + top_sign * half_height * top[1]
            lon, lat = to_wgs84.transform(corner_x, corner_y)
            corners.append(Coordinate(lat, lon))
        footprints.append(PhotoFootprint(waypoint.index, tuple(corners)))
    return footprints


def _local_utm_crs(lat_deg: float, lon_deg: float) -> CRS:
    """Return the UTM CRS for a point (adequate for normal survey areas)."""
    zone = int((lon_deg + 180.0) / 6.0) + 1
    epsg = (32600 if lat_deg >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


def _axis_centres(minimum: float, maximum: float, footprint: float, spacing: float) -> list[float]:
    """Evenly spaced centres whose footprints cover a closed interval.

    The spacing is never larger than requested.  When the exact requested
    spacing does not divide the area, its remainder is spread over every gap
    rather than becoming one visibly shorter final gap.
    """
    length = maximum - minimum
    if length <= footprint:
        return [(minimum + maximum) / 2.0]

    # Keep the first and final footprint edges on the requested area.  Ceiling
    # ensures the recalculated equal spacing yields the requested overlap or
    # more (never less).
    gap_count = math.ceil((length - footprint) / spacing)
    actual_spacing = (length - footprint) / gap_count
    first = minimum + footprint / 2.0
    return [first + index * actual_spacing for index in range(gap_count + 1)]


def plan_nadir_photo_positions(
    corner_a: Coordinate,
    corner_b: Coordinate,
    altitude_agl_m: float,
    horizontal_overlap: float,
    vertical_overlap: float,
    hfov_deg: float,
    image_width_px: int,
    image_height_px: int,
    heading_deg: float = 0.0,
) -> FlightPlan:
    """Return a serpentine flight plan that covers the rectangle between corners.

    ``horizontal_overlap`` and ``vertical_overlap`` are fractions, not
    percentages (for example, ``0.7`` means 70%).  Horizontal means image
    left-to-right/cross-track and vertical means image top-to-bottom/along-track.
    The camera is assumed to look exactly down over flat ground at the supplied
    AGL altitude.  The supplied area is covered; waypoints can be just outside
    its boundary when a non-zero heading is used.
    """
    if altitude_agl_m <= 0:
        raise ValueError("altitude_agl_m must be positive")
    if not (0 <= horizontal_overlap < 1 and 0 <= vertical_overlap < 1):
        raise ValueError("overlaps must be fractions in the range [0, 1)")
    if not (0 < hfov_deg < 180):
        raise ValueError("hfov_deg must be between 0 and 180")
    if image_width_px <= 0 or image_height_px <= 0:
        raise ValueError("image dimensions must be positive")

    footprint_width = 2.0 * altitude_agl_m * math.tan(math.radians(hfov_deg) / 2.0)
    footprint_height = footprint_width * image_height_px / image_width_px
    horizontal_spacing = footprint_width * (1.0 - horizontal_overlap)
    vertical_spacing = footprint_height * (1.0 - vertical_overlap)

    centre_lat = (corner_a.lat_deg + corner_b.lat_deg) / 2.0
    centre_lon = (corner_a.lon_deg + corner_b.lon_deg) / 2.0
    utm = _local_utm_crs(centre_lat, centre_lon)
    to_local = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    to_wgs84 = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)

    # Project every geographic rectangle corner.  This also tolerates either
    # ordering of the two opposite input corners.
    geographic_corners = (
        (corner_a.lon_deg, corner_a.lat_deg),
        (corner_a.lon_deg, corner_b.lat_deg),
        (corner_b.lon_deg, corner_a.lat_deg),
        (corner_b.lon_deg, corner_b.lat_deg),
    )
    local_corners = [to_local.transform(lon, lat) for lon, lat in geographic_corners]
    origin_x = sum(x for x, _ in local_corners) / 4.0
    origin_y = sum(y for _, y in local_corners) / 4.0

    # x' is image-right/cross-track and y' is image-up/along-track.  Rotate
    # world EN coordinates clockwise by heading, so heading zero keeps y' north.
    heading = math.radians(heading_deg)
    sin_h, cos_h = math.sin(heading), math.cos(heading)
    def into_grid(x: float, y: float) -> tuple[float, float]:
        east, north = x - origin_x, y - origin_y
        return cos_h * east - sin_h * north, sin_h * east + cos_h * north
    def from_grid(x: float, y: float) -> tuple[float, float]:
        return origin_x + cos_h * x + sin_h * y, origin_y - sin_h * x + cos_h * y

    grid_corners = [into_grid(x, y) for x, y in local_corners]
    xs = _axis_centres(min(x for x, _ in grid_corners), max(x for x, _ in grid_corners), footprint_width, horizontal_spacing)
    ys = _axis_centres(min(y for _, y in grid_corners), max(y for _, y in grid_corners), footprint_height, vertical_spacing)

    waypoints: list[PhotoWaypoint] = []
    for row, y in enumerate(reversed(ys)):  # north/forward edge first
        row_xs: Iterable[float] = xs if row % 2 == 0 else reversed(xs)
        for column, x in enumerate(row_xs):
            local_x, local_y = from_grid(x, y)
            lon, lat = to_wgs84.transform(local_x, local_y)
            waypoints.append(PhotoWaypoint(lat, lon, len(waypoints) + 1, row, column))

    footprints = _make_footprints(waypoints, footprint_width, footprint_height, heading_deg)
    return FlightPlan(waypoints, footprints, footprint_width, footprint_height, horizontal_spacing, vertical_spacing, heading_deg)


def plan_nadir_photo_positions_from_three_corners(
    corner_a: Coordinate,
    corner_b: Coordinate,
    corner_c: Coordinate,
    altitude_agl_m: float,
    horizontal_overlap: float,
    vertical_overlap: float,
    hfov_deg: float,
    image_width_px: int,
    image_height_px: int,
) -> FlightPlan:
    """Plan an oriented rectangle from three adjacent corners.

    ``corner_a`` is the shared corner, ``corner_b`` is the end of the image
    right/cross-track edge, and ``corner_c`` is the end of the image
    top/along-track edge.  The latter must be on the left when travelling from
    A to B, so the input follows the camera's right-handed image axes.
    """
    # Use the existing validation and footprint calculation without relying on
    # its north-aligned waypoints.
    if altitude_agl_m <= 0:
        raise ValueError("altitude_agl_m must be positive")
    if not (0 <= horizontal_overlap < 1 and 0 <= vertical_overlap < 1):
        raise ValueError("overlaps must be fractions in the range [0, 1)")
    if not (0 < hfov_deg < 180):
        raise ValueError("hfov_deg must be between 0 and 180")
    if image_width_px <= 0 or image_height_px <= 0:
        raise ValueError("image dimensions must be positive")

    footprint_width = 2.0 * altitude_agl_m * math.tan(math.radians(hfov_deg) / 2.0)
    footprint_height = footprint_width * image_height_px / image_width_px
    horizontal_spacing = footprint_width * (1.0 - horizontal_overlap)
    vertical_spacing = footprint_height * (1.0 - vertical_overlap)
    utm = _local_utm_crs(corner_a.lat_deg, corner_a.lon_deg)
    to_local = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    to_wgs84 = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)
    ax, ay = to_local.transform(corner_a.lon_deg, corner_a.lat_deg)
    bx, by = to_local.transform(corner_b.lon_deg, corner_b.lat_deg)
    cx, cy = to_local.transform(corner_c.lon_deg, corner_c.lat_deg)
    right_x, right_y = bx - ax, by - ay
    top_x, top_y = cx - ax, cy - ay
    width = math.hypot(right_x, right_y)
    height = math.hypot(top_x, top_y)
    if width == 0 or height == 0:
        raise ValueError("three corners must be distinct")
    perpendicular_error = abs((right_x * top_x + right_y * top_y) / (width * height))
    if perpendicular_error > 0.02:
        raise ValueError("corner B and corner C must form a right angle at corner A")
    cross = right_x * top_y - right_y * top_x
    if cross <= 0:
        raise ValueError("corner C must be to the left of edge A→B (A, B, C are counter-clockwise)")
    right = (right_x / width, right_y / width)
    top = (top_x / height, top_y / height)
    heading_deg = math.degrees(math.atan2(top[0], top[1]))
    xs = _axis_centres(0, width, footprint_width, horizontal_spacing)
    ys = _axis_centres(0, height, footprint_height, vertical_spacing)
    waypoints: list[PhotoWaypoint] = []
    for row, y in enumerate(reversed(ys)):
        row_xs: Iterable[float] = xs if row % 2 == 0 else reversed(xs)
        for column, x in enumerate(row_xs):
            local_x = ax + x * right[0] + y * top[0]
            local_y = ay + x * right[1] + y * top[1]
            lon, lat = to_wgs84.transform(local_x, local_y)
            waypoints.append(PhotoWaypoint(lat, lon, len(waypoints) + 1, row, column))
    footprints = _make_footprints(waypoints, footprint_width, footprint_height, heading_deg)
    return FlightPlan(waypoints, footprints, footprint_width, footprint_height, horizontal_spacing, vertical_spacing, heading_deg)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate nadir-photo waypoints as JSON.")
    parser.add_argument("--corner-a", nargs=2, type=float, metavar=("LAT", "LON"), required=True)
    parser.add_argument("--corner-b", nargs=2, type=float, metavar=("LAT", "LON"), required=True)
    parser.add_argument("--corner-c", nargs=2, type=float, metavar=("LAT", "LON"), help="Third adjacent corner; with A/B defines an oriented rectangle")
    parser.add_argument("--alt", type=float, required=True, help="AGL altitude in metres")
    parser.add_argument("--horizontal-overlap", type=float, required=True, help="Fraction, e.g. 0.7")
    parser.add_argument("--vertical-overlap", type=float, required=True, help="Fraction, e.g. 0.8")
    parser.add_argument("--hfov", type=float, required=True, help="Horizontal FOV in degrees")
    parser.add_argument("--width", type=int, required=True, help="Image width in pixels")
    parser.add_argument("--height", type=int, required=True, help="Image height in pixels")
    parser.add_argument("--heading", type=float, default=0.0, help="0=north, clockwise positive (two-corner mode only)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.corner_c:
        plan = plan_nadir_photo_positions_from_three_corners(
            Coordinate(*args.corner_a), Coordinate(*args.corner_b), Coordinate(*args.corner_c),
            args.alt, args.horizontal_overlap, args.vertical_overlap, args.hfov, args.width, args.height,
        )
    else:
        plan = plan_nadir_photo_positions(
            Coordinate(*args.corner_a), Coordinate(*args.corner_b), args.alt,
            args.horizontal_overlap, args.vertical_overlap, args.hfov,
            args.width, args.height, args.heading,
        )
    print(json.dumps(asdict(plan), indent=2))
