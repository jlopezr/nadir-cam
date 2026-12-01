#!/usr/bin/env python3
"""Align an unreferenced stitched mosaic to a WMS reference and measure it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def resize_to_max(image: np.ndarray, max_dimension: int) -> np.ndarray:
    if max_dimension < 1:
        raise ValueError("max_dimension must be positive")
    height, width = image.shape[:2]
    scale = min(1.0, max_dimension / max(width, height))
    if scale == 1.0:
        return image
    return cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)


def align_and_measure(mosaic: np.ndarray, reference: np.ndarray) -> tuple[dict, np.ndarray]:
    """Find a feature-based homography from mosaic to reference and score it."""
    detector = cv2.ORB_create(nfeatures=12_000)
    mosaic_gray = cv2.cvtColor(mosaic, cv2.COLOR_BGR2GRAY)
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    keypoints_a, descriptors_a = detector.detectAndCompute(mosaic_gray, None)
    keypoints_b, descriptors_b = detector.detectAndCompute(reference_gray, None)
    if descriptors_a is None or descriptors_b is None:
        raise RuntimeError("Could not find enough visual features to compare the images")
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors_a, descriptors_b, k=2)
    good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    if len(good) < 4:
        raise RuntimeError(f"Only {len(good)} reliable matches found; need at least 4")
    source = np.float32([keypoints_a[match.queryIdx].pt for match in good]).reshape(-1, 1, 2)
    target = np.float32([keypoints_b[match.trainIdx].pt for match in good]).reshape(-1, 1, 2)
    homography, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
    if homography is None or inlier_mask is None:
        raise RuntimeError("Could not estimate an image alignment homography")
    inliers = inlier_mask.ravel().astype(bool)
    projected = cv2.perspectiveTransform(source[inliers], homography)
    rmse = float(np.sqrt(np.mean(np.sum((projected - target[inliers]) ** 2, axis=2))))
    height, width = reference.shape[:2]
    warped = cv2.warpPerspective(mosaic, homography, (width, height))
    valid_mask = cv2.warpPerspective(np.full(mosaic.shape[:2], 255, dtype=np.uint8), homography, (width, height)) > 0
    if not np.any(valid_mask):
        raise RuntimeError("Alignment produced no overlap with the reference")
    mae = float(np.mean(np.abs(warped[valid_mask].astype(np.float32) - reference[valid_mask].astype(np.float32))))
    coverage = float(np.count_nonzero(valid_mask) / valid_mask.size)
    comparison = reference.copy()
    comparison[valid_mask] = cv2.addWeighted(reference[valid_mask], 0.5, warped[valid_mask], 0.5, 0.0)
    metrics = {
        "candidate_matches": len(good),
        "inlier_matches": int(np.count_nonzero(inliers)),
        "inlier_rate": float(np.mean(inliers)),
        "reprojection_rmse_px": rmse,
        "reference_coverage_fraction": coverage,
        "mean_absolute_error_rgb": mae,
    }
    return metrics, comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare an unreferenced mosaic with an orthorectified reference.")
    parser.add_argument("mosaic", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--max-dimension", type=int, default=2500, help="Largest dimension used during evaluation")
    parser.add_argument("--out", type=Path, default=Path("comparison.png"), help="Half-reference/half-aligned-mosaic preview")
    parser.add_argument("--metrics", type=Path, default=Path("comparison.json"), help="Output metrics JSON")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mosaic = cv2.imread(str(args.mosaic), cv2.IMREAD_COLOR)
    reference = cv2.imread(str(args.reference), cv2.IMREAD_COLOR)
    if mosaic is None or reference is None:
        raise ValueError("Could not read mosaic or reference image")
    metrics, comparison = align_and_measure(resize_to_max(mosaic, args.max_dimension), resize_to_max(reference, args.max_dimension))
    if not cv2.imwrite(str(args.out), comparison):
        raise RuntimeError(f"Could not write {args.out}")
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved visual comparison to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
