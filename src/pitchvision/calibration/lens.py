"""Optional OpenCV lens distortion rectification applied before homography estimation."""

from __future__ import annotations

import cv2
import numpy as np


class LensUndistorter:
    """Caches OpenCV remap grids for fast frame undistortion when a lens profile is given."""

    def __init__(
        self,
        camera_matrix: list[list[float]] | np.ndarray | None = None,
        dist_coeffs: list[float] | np.ndarray | None = None,
        alpha: float = 0.0,
    ) -> None:
        self.alpha = float(alpha)
        self._map_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

        if camera_matrix is None or dist_coeffs is None:
            self.camera_matrix: np.ndarray | None = None
            self.dist_coeffs: np.ndarray | None = None
            self.enabled = False
            return

        mat = np.asarray(camera_matrix, dtype=np.float64)
        coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        if mat.shape != (3, 3) or coeffs.size < 4:
            raise ValueError("camera_matrix must be 3x3 and dist_coeffs must have at least 4 values")

        self.camera_matrix = mat
        self.dist_coeffs = coeffs
        self.enabled = bool(np.any(np.abs(coeffs) > 1e-12))

    def undistort_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return rectified frame when enabled, otherwise return the original frame unchanged."""
        if not self.enabled or self.camera_matrix is None or self.dist_coeffs is None:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        key = (w, h)
        if key not in self._map_cache:
            new_cam, _ = cv2.getOptimalNewCameraMatrix(
                self.camera_matrix,
                self.dist_coeffs,
                (w, h),
                self.alpha,
                (w, h),
            )
            map_x, map_y = cv2.initUndistortRectifyMap(
                self.camera_matrix,
                self.dist_coeffs,
                None,
                new_cam,
                (w, h),
                cv2.CV_32FC1,
            )
            self._map_cache[key] = (map_x, map_y)

        map_x, map_y = self._map_cache[key]
        return cv2.remap(frame_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR)
