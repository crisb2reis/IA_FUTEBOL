"""Projection of image-space bounding boxes into 2D surface coordinates (meters)."""

from __future__ import annotations

import cv2
import numpy as np

from pitchvision.sports.base import SportSurfaceSpec


def bbox_foot_point(xyxy: tuple[float, float, float, float]) -> tuple[float, float]:
    """Return bottom-center pixel point of a bounding box."""
    x1, _, x2, y2 = xyxy
    return (0.5 * (x1 + x2), float(y2))


def bbox_center_point(xyxy: tuple[float, float, float, float]) -> tuple[float, float]:
    """Return geometric center pixel point of a bounding box."""
    x1, y1, x2, y2 = xyxy
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def project_point_to_surface(
    point_px: tuple[float, float],
    homography: np.ndarray | None,
    surface: SportSurfaceSpec,
) -> tuple[float | None, float | None, bool]:
    """Transform a single pixel coordinate to (x_m, y_m, in_bounds)."""
    if homography is None:
        return None, None, False
    pts = np.array([[[point_px[0], point_px[1]]]], dtype=np.float32)
    projected = cv2.perspectiveTransform(pts, homography.astype(np.float64))
    x_m = float(projected[0, 0, 0])
    y_m = float(projected[0, 0, 1])
    if not np.isfinite(x_m) or not np.isfinite(y_m):
        return None, None, False
    return x_m, y_m, surface.is_in_bounds(x_m, y_m)


def compute_projection_error_m(
    projected_pts_m: list[tuple[float, float]] | np.ndarray,
    gt_pts_m: list[tuple[float, float]] | np.ndarray,
) -> dict[str, float | int]:
    """Compute Euclidean projection error statistics in meters against ground truth."""
    proj = np.asarray(projected_pts_m, dtype=np.float64).reshape(-1, 2)
    gt = np.asarray(gt_pts_m, dtype=np.float64).reshape(-1, 2)
    if len(proj) != len(gt):
        raise ValueError("projected_pts_m and gt_pts_m must have the same length")
    if len(proj) == 0:
        return {
            "count": 0,
            "mean_error_m": 0.0,
            "median_error_m": 0.0,
            "max_error_m": 0.0,
            "rmse_m": 0.0,
        }

    valid = np.all(np.isfinite(proj), axis=1) & np.all(np.isfinite(gt), axis=1)
    if not np.any(valid):
        return {
            "count": 0,
            "mean_error_m": float("inf"),
            "median_error_m": float("inf"),
            "max_error_m": float("inf"),
            "rmse_m": float("inf"),
        }

    errors = np.linalg.norm(proj[valid] - gt[valid], axis=1)
    return {
        "count": int(errors.size),
        "mean_error_m": round(float(np.mean(errors)), 4),
        "median_error_m": round(float(np.median(errors)), 4),
        "max_error_m": round(float(np.max(errors)), 4),
        "rmse_m": round(float(np.sqrt(np.mean(errors * errors))), 4),
    }
