import math
import unittest

import numpy as np

from nadircam.rendering.nadir import (
    CameraSpec,
    camera_to_world_rotation,
    intersect_ray_with_ground,
    pixel_to_camera_ray,
)
from nadircam.rendering.terrain import camera_to_world_rotation as terrain_camera_to_world_rotation


class CameraOrientationTests(unittest.TestCase):
    def setUp(self):
        self.camera = CameraSpec(width_px=1000, height_px=1000, hfov_deg=70)

    def top_ray(self, yaw_deg: float) -> np.ndarray:
        ray_camera = pixel_to_camera_ray(self.camera.cx, 0, self.camera)
        return camera_to_world_rotation(0, 0, yaw_deg) @ ray_camera

    def test_yaw_zero_keeps_image_top_pointing_north(self):
        ray = self.top_ray(0)
        self.assertGreater(ray[1], 0.0)  # ENU north
        self.assertAlmostEqual(ray[0], 0.0, places=12)  # no east/west component
        self.assertLess(ray[2], 0.0)  # camera still looks down

    def test_positive_yaw_rotates_image_top_clockwise_to_east(self):
        ray = self.top_ray(90)
        self.assertGreater(ray[0], 0.0)  # ENU east
        self.assertAlmostEqual(ray[1], 0.0, places=12)
        self.assertLess(ray[2], 0.0)

    def test_yaw_180_rotates_image_top_to_south(self):
        ray = self.top_ray(180)
        self.assertLess(ray[1], 0.0)  # ENU south
        self.assertAlmostEqual(ray[0], 0.0, places=12)

    def test_roll_tilts_the_optical_axis_but_yaw_does_not(self):
        centre_ray = pixel_to_camera_ray(self.camera.cx, self.camera.cy, self.camera)
        camera_position = np.array([0.0, 0.0, 120.0])
        neutral_hit = intersect_ray_with_ground(camera_position, camera_to_world_rotation(0, 0, 0) @ centre_ray)
        roll_hit = intersect_ray_with_ground(camera_position, camera_to_world_rotation(10, 0, 0) @ centre_ray)
        yaw_hit = intersect_ray_with_ground(camera_position, camera_to_world_rotation(0, 0, 10) @ centre_ray)

        np.testing.assert_allclose(neutral_hit[:2], (0.0, 0.0), atol=1e-12)
        self.assertGreater(abs(roll_hit[0]), 1.0)  # roll moves the centre laterally
        self.assertAlmostEqual(roll_hit[1], 0.0, places=12)
        np.testing.assert_allclose(yaw_hit[:2], (0.0, 0.0), atol=1e-12)  # yaw only rotates around nadir

    def test_flat_and_terrain_renderers_share_the_same_convention(self):
        for roll, pitch, yaw in ((0, 0, 0), (10, -5, 30), (-7, 12, 270)):
            np.testing.assert_allclose(
                camera_to_world_rotation(roll, pitch, yaw),
                terrain_camera_to_world_rotation(roll, pitch, yaw),
                atol=1e-12,
            )
