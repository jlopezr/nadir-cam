import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nadircam.workflows.odm_orthophoto import capture_images, docker_command, prepare_project


class OdmOrthophotoTests(unittest.TestCase):
    def test_prepare_project_creates_relative_links_for_capture_images(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            capture = workspace / "captured-photos"
            capture.mkdir()
            (capture / "photo-002.png").touch()
            (capture / "photo-001.png").touch()
            (capture / "flight-plan.json").write_text("{}")
            project = workspace / "odm-datasets" / "captured-photos"

            images = prepare_project(capture, project)

            self.assertEqual([image.name for image in images], ["photo-001.png", "photo-002.png"])
            link = project / "images" / "photo-001.png"
            self.assertTrue(link.is_symlink())
            self.assertEqual(link.resolve(), (capture / "photo-001.png").resolve())

    def test_docker_command_uses_project_parent_and_optional_flags(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            project = workspace / "odm-datasets" / "capture-a"
            args = argparse.Namespace(
                docker="docker", image="opendronemap/odm:latest",
                fast_orthophoto=True, orthophoto_resolution=0.05,
                rerun_from="odm_orthophoto",
            )

            command = docker_command(workspace, project, args)

            self.assertEqual(command[-6:], [
                "capture-a", "--fast-orthophoto", "--orthophoto-resolution", "0.05",
                "--rerun-from", "odm_orthophoto",
            ])
            self.assertIn("--project-path", command)
            self.assertIn("/datasets/odm-datasets", command)
