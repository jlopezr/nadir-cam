"""Prepare an OpenDroneMap project from a captured-photo directory."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
ODM_RERUN_STAGES = (
    "dataset", "split", "merge", "opensfm", "openmvs", "odm_filterpoints",
    "odm_meshing", "mvs_texturing", "odm_georeferencing", "odm_dem",
    "odm_orthophoto", "odm_report", "odm_postprocess",
)


def capture_images(capture_dir: Path) -> list[Path]:
    """Return supported images directly contained in a capture directory."""
    return sorted(
        (path for path in capture_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: path.name,
    )


def prepare_project(capture_dir: Path, project_dir: Path) -> list[Path]:
    """Create ODM's ``images`` directory with relative links to captured photos."""
    if not capture_dir.is_dir():
        raise ValueError(f"capture directory does not exist: {capture_dir}")
    images = capture_images(capture_dir)
    if not images:
        raise ValueError(f"no supported images found in capture directory: {capture_dir}")

    project_dir.mkdir(parents=True, exist_ok=True)
    images_dir = project_dir / "images"
    if images_dir.exists() and not images_dir.is_dir():
        raise ValueError(f"ODM images path is not a directory: {images_dir}")
    images_dir.mkdir(exist_ok=True)

    for source in images:
        link = images_dir / source.name
        target = Path(os.path.relpath(source.resolve(), images_dir.resolve()))
        if link.is_symlink():
            if link.resolve() != source.resolve():
                raise ValueError(f"existing image link points elsewhere: {link}")
        elif link.exists():
            raise ValueError(f"ODM image already exists and is not a link: {link}")
        else:
            link.symlink_to(target)
    return images


def docker_command(workspace: Path, project_dir: Path, args: argparse.Namespace) -> list[str]:
    """Build the Docker invocation for an ODM dataset inside ``workspace``."""
    try:
        project_relative = project_dir.resolve().relative_to(workspace.resolve())
    except ValueError as error:
        raise ValueError(f"project directory must be inside the workspace ({workspace})") from error
    if len(project_relative.parts) < 2:
        raise ValueError("project directory must have a parent directory inside the workspace")

    project_parent = project_relative.parent.as_posix()
    command = [
        args.docker, "run", "--rm", "-ti",
        "-v", f"{workspace.resolve()}:/datasets",
        args.image,
        "--project-path", f"/datasets/{project_parent}",
        project_relative.name,
    ]
    if args.fast_orthophoto:
        command.append("--fast-orthophoto")
    if args.orthophoto_resolution is not None:
        command.extend(("--orthophoto-resolution", str(args.orthophoto_resolution)))
    if args.rerun_from:
        command.extend(("--rerun-from", args.rerun_from))
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an ODM orthophoto from a captured-photo directory using Docker.")
    parser.add_argument("capture_dir", type=Path, help="Directory containing the captured photo files")
    parser.add_argument("--project-dir", type=Path, help="ODM project directory (default: odm-datasets/<capture-dir-name>)")
    parser.add_argument("--image", default="opendronemap/odm", help="ODM Docker image")
    parser.add_argument("--docker", default="docker", help="Docker executable")
    parser.add_argument("--fast-orthophoto", action="store_true", help="Generate the orthophoto from the sparse reconstruction")
    parser.add_argument("--orthophoto-resolution", type=float, help="Orthophoto resolution in cm/pixel")
    parser.add_argument("--rerun-from", choices=ODM_RERUN_STAGES, help="Resume ODM processing from this stage")
    parser.add_argument("--dry-run", action="store_true", help="Prepare the project and print the Docker command without executing it")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.orthophoto_resolution is not None and args.orthophoto_resolution <= 0:
        raise ValueError("--orthophoto-resolution must be positive")

    workspace = Path.cwd().resolve()
    capture_dir = args.capture_dir.resolve()
    if args.project_dir is None:
        project_dir = workspace / "odm-datasets" / capture_dir.name
    else:
        project_dir = args.project_dir.resolve()
    try:
        capture_dir.relative_to(workspace)
        project_dir.relative_to(workspace)
    except ValueError as error:
        raise ValueError(f"capture and project directories must be inside the workspace ({workspace})") from error

    images = prepare_project(capture_dir, project_dir)
    command = docker_command(workspace, project_dir, args)
    print(f"Prepared ODM project {project_dir} with {len(images)} images.")
    print("Docker command:", " ".join(command))
    if not args.dry_run:
        subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
