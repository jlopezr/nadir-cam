from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nadircam.workflows.stitch import input_images


class StitchImageTests(unittest.TestCase):
    def test_orders_photo_inputs_and_excludes_output(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in ("photo-010.png", "photo-002.png", "photo-001.png", "mosaic.png"):
                (folder / name).touch()
            paths = input_images(folder, "*.png", folder / "mosaic.png")
        self.assertEqual([path.name for path in paths], ["photo-001.png", "photo-002.png", "photo-010.png"])

    def test_requires_two_images(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "photo-001.png").touch()
            with self.assertRaises(ValueError):
                input_images(folder, "photo-*.png", folder / "mosaic.png")
