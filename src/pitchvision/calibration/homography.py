"""Pitch calibration and homography estimation (frame pixels -> pitch meters)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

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


def is_homography_plausible(
    matrix: np.ndarray | None,
    inlier_pixel_pts: np.ndarray | None = None,
    min_det: float = 1e-8,
    max_cond: float = 1e7,
    min_spread_px: float = 0.0,
) -> bool:
    """Validate numerical stability and geometric spread of a 3x3 homography."""
    if matrix is None or matrix.shape != (3, 3):
        return False
    h = np.asarray(matrix, dtype=np.float64)
    if not np.all(np.isfinite(h)):
        return False
    if abs(float(np.linalg.det(h))) < min_det:
        return False
    try:
        cond = float(np.linalg.cond(h))
    except np.linalg.LinAlgError:
        return False
    if not np.isfinite(cond) or cond > max_cond:
        return False

    if inlier_pixel_pts is not None and min_spread_px > 0.0 and len(inlier_pixel_pts) >= 3:
        pts = np.asarray(inlier_pixel_pts, dtype=np.float64).reshape(-1, 2)
        centered = pts - np.mean(pts, axis=0)
        cov = centered.T @ centered / float(len(pts))
        eigvals = np.linalg.eigvalsh(cov)
        # Smallest eigenvalue std reflects collinearity across the image plane
        if float(np.sqrt(max(0.0, eigvals[0]))) < min_spread_px:
            return False

    return True


def smooth_homography_matrix(
    current: np.ndarray,
    previous: np.ndarray | None,
    alpha: float = 0.35,
) -> np.ndarray:
    """Apply normalized EMA smoothing to consecutive homography matrices."""
    cur = np.asarray(current, dtype=np.float64)
    if abs(cur[2, 2]) > 1e-8:
        cur = cur / cur[2, 2]
    if previous is None:
        return cur
    prev = np.asarray(previous, dtype=np.float64)
    if abs(prev[2, 2]) > 1e-8:
        prev = prev / prev[2, 2]
    smoothed = alpha * cur + (1.0 - alpha) * prev
    if abs(smoothed[2, 2]) > 1e-8:
        smoothed = smoothed / smoothed[2, 2]
    if not np.all(np.isfinite(smoothed)) or abs(float(np.linalg.det(smoothed))) < 1e-8:
        return cur
    return smoothed


def solve_homography_ransac(
    pixel_points: np.ndarray,
    surface_points_m: np.ndarray,
    reproj_thresh_px: float = 12.0,
    min_points: int = 4,
    max_reproj_error_px: float | None = None,
    min_inlier_spread_px: float = 0.0,
    max_cond: float = 1e7,
) -> HomographyEstimate:
    """Compute and validate a 3x3 homography from pixel -> meter correspondences."""
    if len(pixel_points) < min_points or len(surface_points_m) < min_points:
        return HomographyEstimate(matrix=None, is_valid=False, source="insufficient_points")

    src = np.asarray(pixel_points, dtype=np.float32).reshape(-1, 1, 2)
    dst = np.asarray(surface_points_m, dtype=np.float32).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=reproj_thresh_px)
    if H is None or mask is None:
        return HomographyEstimate(matrix=None, is_valid=False, source="ransac_failed")

    inliers = int(np.sum(mask))
    inlier_mask = mask.ravel().astype(bool)
    inlier_src = src.reshape(-1, 2)[inlier_mask]
    if inliers < min_points or not is_homography_plausible(
        H,
        inlier_pixel_pts=inlier_src,
        max_cond=max_cond,
        min_spread_px=min_inlier_spread_px,
    ):
        return HomographyEstimate(matrix=None, is_valid=False, num_inliers=inliers, source="degenerate")

    # Compute mean reprojection error in pixel space using inverse H
    try:
        H_inv = np.linalg.inv(H)
        reproj = cv2.perspectiveTransform(dst, H_inv).reshape(-1, 2)
        err = float(np.mean(np.linalg.norm(reproj[inlier_mask] - inlier_src, axis=1)))
    except np.linalg.LinAlgError:
        return HomographyEstimate(matrix=None, is_valid=False, num_inliers=inliers, source="singular")

    if not np.isfinite(err) or (max_reproj_error_px is not None and err > max_reproj_error_px):
        return HomographyEstimate(
            matrix=None,
            is_valid=False,
            num_inliers=inliers,
            reprojection_error_px=err if np.isfinite(err) else None,
            source="high_reproj_error",
        )

    H_norm = H.astype(np.float64)
    if abs(H_norm[2, 2]) > 1e-8:
        H_norm = H_norm / H_norm[2, 2]

    return HomographyEstimate(
        matrix=H_norm,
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
            max_reproj_error_px=config.max_reproj_error_px,
            min_inlier_spread_px=config.min_inlier_spread_px,
            max_cond=config.max_homography_cond,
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
        from pitchvision.calibration.pitch_layouts import canonical_positions_m

        surface_points = {kp.index: (kp.x_m, kp.y_m) for kp in surface.keypoints()}
        self._canonical_pts = canonical_positions_m(
            config.keypoint_layout, surface_points, surface.length_m, surface.width_m
        )
        self._ema_matrix: np.ndarray | None = None
        self._cached_age: int = 0

    def reset(self) -> None:
        """Reset temporal homography state across scene cuts."""
        self._ema_matrix = None
        self._cached_age = 0

    def estimate_from_keypoints(
        self,
        xy: np.ndarray,
        conf: np.ndarray | None = None,
    ) -> HomographyEstimate:
        """Estimate and temporally smooth homography from extracted keypoints."""
        weights = conf if conf is not None else np.ones((len(xy),), dtype=np.float32)
        px_list: list[tuple[float, float]] = []
        m_list: list[tuple[float, float]] = []
        for idx, ((px, py), c) in enumerate(zip(xy, weights)):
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
            max_reproj_error_px=self.cfg.max_reproj_error_px,
            min_inlier_spread_px=self.cfg.min_inlier_spread_px,
            max_cond=self.cfg.max_homography_cond,
        )
        if not est.is_valid or est.matrix is None:
            return self._fallback_previous()

        smoothed = smooth_homography_matrix(est.matrix, self._ema_matrix, alpha=self.cfg.ema_alpha)
        self._ema_matrix = smoothed
        self._cached_age = 0
        est.matrix = smoothed
        est.source = "keypoints"
        return est

    def estimate(self, frame_bgr: np.ndarray) -> HomographyEstimate:
        results = self.model.predict(source=frame_bgr, device=self.device, verbose=False)
        if not results or results[0].keypoints is None:
            return self._fallback_previous()

        kps = results[0].keypoints
        if kps.xy is None or len(kps.xy) == 0:
            return self._fallback_previous()

        xy = kps.xy[0].cpu().numpy()
        conf = kps.conf[0].cpu().numpy() if kps.conf is not None else None
        return self.estimate_from_keypoints(xy, conf)

    def _fallback_previous(self) -> HomographyEstimate:
        if self._ema_matrix is None or self._cached_age >= self.cfg.max_cached_frames:
            return HomographyEstimate(matrix=None, is_valid=False, source="keypoints_missing")
        self._cached_age += 1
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
        if not Path(config.keypoints_model_path).is_file():
            raise FileNotFoundError(
                f"Pesos de keypoints do campo não encontrados em '{config.keypoints_model_path}'. "
                "Coloque o arquivo nesse caminho ou ajuste calibration.keypoints_model_path."
            )
        return KeypointHomographyCalibrator(surface=surface, config=config, device=device)
    return NullCalibrator()
