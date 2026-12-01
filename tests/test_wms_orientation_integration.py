"""Network integration test for the real WMS → render → orientation pipeline."""

import unittest

import cv2
import numpy as np

from nadircam.rendering.nadir import (
    CameraSpec,
    camera_to_world_rotation,
    intersect_ray_with_ground,
    latlon_to_webmercator,
    pil_to_cv,
    pixel_to_camera_ray,
    world_to_bbox,
    world_xy_to_image_px,
)
from nadircam.rendering.wms import fetch_wms_image


# Sagrada Família: rich, stable visual features and inside ICGC ortho coverage.
WMS_URL = "https://geoserveis.icgc.cat/servei/catalunya/orto-territorial/wms"
LAYER = "ortofoto_color_vigent"
LAT_DEG = 41.4036
LON_DEG = 2.1744
ALT_AGL_M = 120.0


def ground_corners(camera: CameraSpec, center_x: float, center_y: float, yaw_deg: float) -> np.ndarray:
    rotation = camera_to_world_rotation(0.0, 0.0, yaw_deg)
    camera_position = np.array([center_x, center_y, ALT_AGL_M], dtype=np.float64)
    image_corners = ((0, 0), (camera.width_px - 1, 0), (camera.width_px - 1, camera.height_px - 1), (0, camera.height_px - 1))
    return np.array([
        intersect_ray_with_ground(camera_position, rotation @ pixel_to_camera_ray(u, v, camera))[:2]
        for u, v in image_corners
    ])


def render_wms_frame(camera: CameraSpec, center_x: float, center_y: float, yaw_deg: float) -> np.ndarray:
    corners = ground_corners(camera, center_x, center_y, yaw_deg)
    bbox = world_to_bbox(corners, margin=1.10)
    source = pil_to_cv(fetch_wms_image(WMS_URL, LAYER, bbox, camera.width_px, camera.height_px, "image/png", "1.3.0", 30))
    source_corners = world_xy_to_image_px(corners, bbox, camera.width_px, camera.height_px)
    target_corners = np.array(((0, 0), (camera.width_px - 1, 0), (camera.width_px - 1, camera.height_px - 1), (0, camera.height_px - 1)), dtype=np.float32)
    return cv2.warpPerspective(source, cv2.getPerspectiveTransform(source_corners, target_corners), (camera.width_px, camera.height_px))


def homography_to_reference(image: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, int]:
    detector = cv2.ORB_create(nfeatures=12_000)
    keypoints_image, descriptors_image = detector.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
    keypoints_reference, descriptors_reference = detector.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None)
    if descriptors_image is None or descriptors_reference is None:
        raise AssertionError("WMS imagery did not contain enough visual features")
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors_image, descriptors_reference, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    source = np.float32([keypoints_image[match.queryIdx].pt for match in matches]).reshape(-1, 1, 2)
    target = np.float32([keypoints_reference[match.trainIdx].pt for match in matches]).reshape(-1, 1, 2)
    homography, inliers = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
    if homography is None or inliers is None:
        raise AssertionError("Could not align rendered image to its WMS reference")
    return homography, int(np.count_nonzero(inliers))


class WmsOrientationIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.camera = CameraSpec(width_px=700, height_px=700, hfov_deg=70)
        cls.center_x, cls.center_y = latlon_to_webmercator(LAT_DEG, LON_DEG)
        corners = np.vstack((
            ground_corners(cls.camera, cls.center_x, cls.center_y, 0),
            ground_corners(cls.camera, cls.center_x, cls.center_y, 90),
        ))
        cls.reference_bbox = world_to_bbox(corners, margin=1.15)
        cls.reference = pil_to_cv(fetch_wms_image(WMS_URL, LAYER, cls.reference_bbox, 1400, 1400, "image/png", "1.3.0", 30))

    def top_direction_in_reference(self, yaw_deg: float) -> tuple[float, float, int]:
        frame = render_wms_frame(self.camera, self.center_x, self.center_y, yaw_deg)
        homography, inliers = homography_to_reference(frame, self.reference)
        centre = np.float32([[[self.camera.cx, self.camera.cy]]])
        top = np.float32([[[self.camera.cx, 0]]])
        centre_reference = cv2.perspectiveTransform(centre, homography)[0, 0]
        top_reference = cv2.perspectiveTransform(top, homography)[0, 0]
        direction = top_reference - centre_reference
        return float(direction[0]), float(direction[1]), inliers

    def test_real_wms_yaw_zero_and_yaw_90_have_expected_directions(self):
        east_0, north_image_0, inliers_0 = self.top_direction_in_reference(0)
        east_90, north_image_90, inliers_90 = self.top_direction_in_reference(90)

        self.assertGreaterEqual(inliers_0, 40)
        self.assertGreaterEqual(inliers_90, 40)
        # Reference pixels are north-up: decreasing image y means geographic north.
        self.assertLess(north_image_0, -3.0 * abs(east_0))
        self.assertGreater(east_90, 3.0 * abs(north_image_90))
