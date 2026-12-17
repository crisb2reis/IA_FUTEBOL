"""Pitch calibration and homography estimation (frame pixels -> pitch meters)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

from pitchvision.config import CalibrationConfig
from pitchvision.sports.base import SportSurfaceSpec


@dataclass
class HomographyEstimate:
    """Result of calibrating a frame onto the 2D playing surface."""

    matrix: np.ndarray | None
    is_valid: bool
    num_inliers: int = 0
    reprojection_error_px: float | None = None
    source: str = "none"


class PitchCalibrator(ABC):
    """Base contract for surface calibration backends."""

    @abstractmethod
    def estimate(self, frame_bgr: np.ndarray) -> HomographyEstimate:
        """Estimate 3x3 homography mapping frame pixels -> surface meters."""

    def reset(self) -> None:
        """Reset any temporal state across scene cuts."""


class NullCalibrator(PitchCalibrator):
    """Explicit no-op calibrator when neither keypoints nor anchors are configured."""

    def estimate(self, frame_bgr: np.ndarray) -> HomographyEstimate:
        return HomographyEstimate(matrix=None, is_valid=False, source="none")


def solve_homography_ransac(
    pixel_points: np.ndarray,
    surface_points_m: np.ndarray,
    reproj_thresh_px: float = 12.0,
    min_points: int = 4,
) -> HomographyEstimate:
    """Compute a 3x3 homography from pixel -> meter point correspondences."""
    if len(pixel_points) < min_points or len(surface_points_m) < min_points:
        return HomographyEstimate(matrix=None, is_valid=False, source="insufficient_points")

    src = np.asarray(pixel_points, dtype=np.float32).reshape(-1, 1, 2)
    dst = np.asarray(surface_points_m, dtype=np.float32).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=reproj_thresh_px)
    if H is None or mask is None:
        return HomographyEstimate(matrix=None, is_valid=False, source="ransac_failed")

    inliers = int(np.sum(mask))
    if inliers < min_points or abs(np.linalg.det(H)) < 1e-8:
        return HomographyEstimate(matrix=None, is_valid=False, num_inliers=inliers, source="degenerate")

    # Compute mean reprojection error in pixel space using inverse H
    try:
        H_inv = np.linalg.inv(H)
        reproj = cv2.perspectiveTransform(dst, H_inv).reshape(-1, 2)
        inlier_mask = mask.ravel().astype(bool)
        err = float(np.mean(np.linalg.norm(reproj[inlier_mask] - src.reshape(-1, 2)[inlier_mask], axis=1)))
    except np.linalg.LinAlgError:
        return HomographyEstimate(matrix=None, is_valid=False, num_inliers=inliers, source="singular")

    return HomographyEstimate(
        matrix=H.astype(np.float64),
        is_valid=True,
        num_inliers=inliers,
        reprojection_error_px=err,
        source="ransac",
    )


class ManualAnchorCalibrator(PitchCalibrator):
    """Static homography calibrator built from user-supplied 4+ anchor correspondences."""

    def __init__(self, config: CalibrationConfig) -> None:
        anchors = config.manual_anchors or []
        if len(anchors) < config.min_keypoints:
            self._estimate = HomographyEstimate(matrix=None, is_valid=False, source="manual_anchors")
            return
        px_pts = np.array([a.pixel for a in anchors], dtype=np.float32)
        m_pts = np.array([a.pitch_m for a in anchors], dtype=np.float32)
        est = solve_homography_ransac(
            px_pts,
            m_pts,
            reproj_thresh_px=config.ransac_reproj_thresh_px,
            min_points=config.min_keypoints,
        )
        est.source = "manual_anchors"
        self._estimate = est

    def estimate(self, frame_bgr: np.ndarray) -> HomographyEstimate:
        return self._estimate


class KeypointHomographyCalibrator(PitchCalibrator):
    """Per-frame homography estimator driven by a YOLO-pose pitch keypoint model."""

    def __init__(
        self,
        surface: SportSurfaceSpec,
        config: CalibrationConfig,
        device: str = "cpu",
    ) -> None:
        if not config.keypoints_model_path:
            raise ValueError("keypoints_model_path must be set for KeypointHomographyCalibrator")
        self.surface = surface
        self.cfg = config
        self.device = device
        self.model = YOLO(config.keypoints_model_path)
        self._canonical_pts = {kp.index: (kp.x_m, kp.y_m) for kp in surface.keypoints()}
        self._ema_matrix: np.ndarray | None = None

    def reset(self) -> None:
        self._ema_matrix = None

    def estimate(self, frame_bgr: np.ndarray) -> HomographyEstimate:
        results = self.model.predict(source=frame_bgr, device=self.device, verbose=False)
        if not results or results[0].keypoints is None:
            return self._fallback_previous()

        kps = results[0].keypoints
        if kps.xy is None or len(kps.xy) == 0:
            return self._fallback_previous()

        xy = kps.xy[0].cpu().numpy()
        conf = (
            kps.conf[0].cpu().numpy()
            if kps.conf is not None
            else np.ones((len(xy),), dtype=np.float32)
        )

        px_list: list[tuple[float, float]] = []
        m_list: list[tuple[float, float]] = []
        for idx, ((px, py), c) in enumerate(zip(xy, conf)):
            if idx not in self._canonical_pts:
                continue
            if float(c) >= self.cfg.keypoints_conf and px > 0 and py > 0:
                px_list.append((float(px), float(py)))
                m_list.append(self._canonical_pts[idx])

        if len(px_list) < self.cfg.min_keypoints:
            return self._fallback_previous()

        est = solve_homography_ransac(
            np.array(px_list, dtype=np.float32),
            np.array(m_list, dtype=np.float32),
            reproj_thresh_px=self.cfg.ransac_reproj_thresh_px,
            min_points=self.cfg.min_keypoints,
        )
        if not est.is_valid or est.matrix is None:
            return self._fallback_previous()

        if self._ema_matrix is None:
            smoothed = est.matrix
        else:
            alpha = self.cfg.ema_alpha
            smoothed = alpha * est.matrix + (1.0 - alpha) * self._ema_matrix
            if abs(smoothed[2, 2]) > 1e-8:
                smoothed = smoothed / smoothed[2, 2]
        self._ema_matrix = smoothed
        est.matrix = smoothed
        est.source = "keypoints"
        return est

    def _fallback_previous(self) -> HomographyEstimate:
        if self._ema_matrix is None:
            return HomographyEstimate(matrix=None, is_valid=False, source="keypoints_missing")
        return HomographyEstimate(
            matrix=self._ema_matrix,
            is_valid=True,
            num_inliers=0,
            source="keypoints_cached",
        )


def build_calibrator(
    surface: SportSurfaceSpec,
    config: CalibrationConfig,
    device: str = "cpu",
) -> PitchCalibrator:
    """Factory that selects the appropriate calibrator backend from configuration."""
    if config.mode == "none":
        return NullCalibrator()
    if config.mode == "manual_anchors" or (
        config.mode == "auto" and config.manual_anchors and not config.keypoints_model_path
    ):
        return ManualAnchorCalibrator(config)
    if config.keypoints_model_path and config.mode in ("auto", "keypoints"):
        return KeypointHomographyCalibrator(surface=surface, config=config, device=device)
    return NullCalibrator()
