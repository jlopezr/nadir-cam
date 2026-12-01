#!/usr/bin/env python3
"""Create an unreferenced visual mosaic from overlapping flight-plan photos."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def input_images(input_dir: Path, pattern: str, output_path: Path) -> list[Path]:
    """Return sorted image inputs, excluding the requested output if it exists."""
    output_resolved = output_path.resolve()
    paths = sorted(path for path in input_dir.glob(pattern) if path.is_file() and path.resolve() != output_resolved)
    if len(paths) < 2:
        raise ValueError(f"Need at least two images matching {pattern!r} in {input_dir}")
    return paths


def read_images(paths: list[Path], max_dimension: int) -> list[np.ndarray]:
    """Load images, optionally downsampling each one to bound stitcher memory."""
    if max_dimension < 1:
        raise ValueError("max_dimension must be positive")
    images = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {path}")
        height, width = image.shape[:2]
        scale = min(1.0, max_dimension / max(width, height))
        if scale < 1.0:
            image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        images.append(image)
    return images


def stitch(images: list[np.ndarray], mode: str) -> np.ndarray:
    """Estimate image alignment and return one panorama without map coordinates."""
    stitcher_mode = cv2.Stitcher_SCANS if mode == "scans" else cv2.Stitcher_PANORAMA
    stitcher = cv2.Stitcher_create(stitcher_mode)
    status, mosaic = stitcher.stitch(images)
    if status != cv2.Stitcher_OK:
        names = {
            cv2.Stitcher_ERR_NEED_MORE_IMGS: "not enough matching image features",
            cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "could not estimate image alignment",
            cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "could not refine camera parameters",
        }
        raise RuntimeError(f"Stitching failed: {names.get(status, f'OpenCV status {status}')}")
    return mosaic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stitch overlapping photos into one unreferenced mosaic.")
    parser.add_argument("input_dir", type=Path, help="Directory containing photo-001.png, photo-002.png, etc.")
    parser.add_argument("--pattern", default="photo-*.png", help="Input glob pattern (default: photo-*.png)")
    parser.add_argument("--out", type=Path, help="Output PNG; default is <input_dir>/mosaic.png")
    parser.add_argument("--max-dimension", type=int, default=1600, help="Maximum width or height of each input while stitching")
    parser.add_argument("--mode", choices=("scans", "panorama"), default="scans", help="scans is recommended for nadir flight photos")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = args.out or args.input_dir / "mosaic.png"
    paths = input_images(args.input_dir, args.pattern, output_path)
    print(f"Loading {len(paths)} images (max dimension: {args.max_dimension}px)")
    mosaic = stitch(read_images(paths, args.max_dimension), args.mode)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), mosaic):
        raise RuntimeError(f"Could not write output: {output_path}")
    print(f"Saved unreferenced mosaic to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
