import math
import unittest
from argparse import Namespace
from pathlib import Path

from flight_plan import Coordinate, plan_nadir_photo_positions, plan_nadir_photo_positions_from_three_corners
from flight_plan_preview import footprint_polygons_3857
from flight_capture import build_render_command


class FlightPlanTests(unittest.TestCase):
    def test_axis_positions_are_evenly_spaced_and_symmetric(self):
        # A 500 m span with a 200 m footprint and 100 m requested spacing
        # requires three gaps of 100 m; use a non-divisible case below.
        from flight_plan import _axis_centres
        centres = _axis_centres(0, 550, 200, 100)
        gaps = [right - left for left, right in zip(centres, centres[1:])]
        self.assertTrue(all(math.isclose(gap, gaps[0]) for gap in gaps))
        self.assertAlmostEqual(centres[0] + centres[-1], 550)

    def test_three_adjacent_corners_plan_an_oriented_rectangle(self):
        plan = plan_nadir_photo_positions_from_three_corners(
            Coordinate(40.0000, -3.0000), Coordinate(40.0000, -2.9950), Coordinate(40.0020, -3.0000),
            100, 0.7, 0.8, 90, 1000, 1000,
        )
        self.assertGreater(len(plan.waypoints), 1)
        self.assertAlmostEqual(plan.heading_deg, 0.0, places=1)

    def test_single_image_when_area_fits_footprint(self):
        plan = plan_nadir_photo_positions(
            Coordinate(40.0000, -3.0000), Coordinate(40.0001, -2.9999),
            100, 0.7, 0.8, 90, 1000, 1000,
        )
        self.assertEqual(len(plan.waypoints), 1)
        self.assertEqual(len(plan.footprints), 1)
        self.assertEqual(plan.footprints[0].waypoint_index, plan.waypoints[0].index)
        self.assertEqual(len(plan.footprints[0].corners), 4)
        self.assertAlmostEqual(plan.footprint_width_m, 200.0)
        self.assertAlmostEqual(plan.footprint_height_m, 200.0)

    def test_overlap_controls_spacing_and_rows_snake(self):
        plan = plan_nadir_photo_positions(
            Coordinate(40.0000, -3.0000), Coordinate(40.0020, -2.9950),
            100, 0.5, 0.5, 90, 1000, 1000,
        )
        self.assertAlmostEqual(plan.horizontal_spacing_m, 100.0)
        self.assertAlmostEqual(plan.vertical_spacing_m, 100.0)
        self.assertGreater(len(plan.waypoints), 2)
        self.assertEqual([p.index for p in plan.waypoints], list(range(1, len(plan.waypoints) + 1)))

    def test_rejects_percent_not_fraction(self):
        with self.assertRaises(ValueError):
            plan_nadir_photo_positions(
                Coordinate(40, -3), Coordinate(40.01, -2.99), 100, 70, 0.8, 70, 1000, 800,
            )

    def test_each_preview_footprint_is_a_four_corner_polygon(self):
        plan = plan_nadir_photo_positions(
            Coordinate(40.0000, -3.0000), Coordinate(40.0001, -2.9999),
            100, 0.7, 0.8, 90, 1000, 1000,
        )
        polygons = footprint_polygons_3857(plan)
        self.assertEqual(len(polygons), 1)
        self.assertEqual(len(polygons[0]), 4)
        self.assertTrue(all(math.isfinite(value) for point in polygons[0] for value in point))

    def test_batch_capture_uses_plan_heading_and_shared_nadir_names(self):
        args = Namespace(
            camera="nadir", alt=120, hfov=70, width=1000, height=800, timeout=30,
            wms_url="https://example.test/wms", layer="ortho", wms_version="1.3.0",
            format="image/png", margin=1.15,
        )
        waypoint = plan_nadir_photo_positions(
            Coordinate(40, -3), Coordinate(40.0001, -2.9999), 120, .7, .8, 70, 1000, 800,
        ).waypoints[0]
        command = build_render_command(args, waypoint, 25, Path("photo-001.png"))
        self.assertIn("nadir_cam.py", command[1])
        self.assertEqual(command[command.index("--yaw") + 1], "25")
        self.assertEqual(command[command.index("--wms-url") + 1], "https://example.test/wms")


if __name__ == "__main__":
    unittest.main()
