import unittest

from nadircam.workflows.reference import dimensions_for_bbox


class ReferenceMosaicTests(unittest.TestCase):
    def test_reference_dimensions_preserve_bbox_aspect_ratio(self):
        self.assertEqual(dimensions_for_bbox((0, 0, 400, 100), 1000), (1000, 250))
        self.assertEqual(dimensions_for_bbox((0, 0, 100, 400), 1000), (250, 1000))

    def test_reference_dimensions_reject_invalid_limit(self):
        with self.assertRaises(ValueError):
            dimensions_for_bbox((0, 0, 1, 1), 0)
