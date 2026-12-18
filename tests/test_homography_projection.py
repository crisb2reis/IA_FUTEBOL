"""Tests for homography estimation and 2D pitch projection."""

import numpy as np

from pitchvision.calibration.homography import (
    KeypointHomographyCalibrator,
    ManualAnchorCalibrator,
    is_homography_plausible,
    smooth_homography_matrix,
    solve_homography_ransac,
)
from pitchvision.calibration.projection import compute_projection_error_m, project_point_to_surface
from pitchvision.config import AnchorPointConfig, CalibrationConfig
from pitchvision.sports.football import FootballPitchSpec


def test_homography_and_projection_accuracy_on_synthetic_camera() -> None:
    # Arrange: define a synthetic perspective transform from pitch meters -> pixels
    pitch = FootballPitchSpec()
    pitch_pts = np.array(
        [
            [0.0, 0.0],
            [105.0, 0.0],
            [105.0, 68.0],
            [0.0, 68.0],
            [52.5, 34.0],
            [16.5, 13.84],
        ],
        dtype=np.float32,
    )
    pixel_pts = np.array(
        [
            [220.0, 180.0],
            [1060.0, 180.0],
            [1220.0, 620.0],
            [60.0, 620.0],
            [640.0, 355.0],
            [268.0, 240.0],
        ],
        dtype=np.float32,
    )

    # Act
    est = solve_homography_ransac(pixel_pts, pitch_pts, reproj_thresh_px=15.0, min_points=4)
    center_x, center_y, in_bounds = project_point_to_surface((640.0, 355.0), est.matrix, pitch)

    # Assert
    assert est.is_valid is True
    assert est.matrix is not None
    assert center_x is not None and center_y is not None
    assert in_bounds is True
    assert abs(center_x - 52.5) < 5.0
    assert abs(center_y - 34.0) < 5.0


def test_manual_anchor_calibrator_projects_exact_corners() -> None:
    # Arrange
    pitch = FootballPitchSpec()
    cfg = CalibrationConfig(
        mode="manual_anchors",
        manual_anchors=[
            AnchorPointConfig(pixel=(100.0, 100.0), pitch_m=(0.0, 0.0)),
            AnchorPointConfig(pixel=(1150.0, 100.0), pitch_m=(105.0, 0.0)),
            AnchorPointConfig(pixel=(1150.0, 780.0), pitch_m=(105.0, 68.0)),
            AnchorPointConfig(pixel=(100.0, 780.0), pitch_m=(0.0, 68.0)),
        ],
    )
    calibrator = ManualAnchorCalibrator(cfg)
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # Act
    est = calibrator.estimate(dummy_frame)
    x_m, y_m, in_bounds = project_point_to_surface((625.0, 440.0), est.matrix, pitch)

    # Assert
    assert est.is_valid is True
    assert in_bounds is True
    assert x_m is not None and y_m is not None
    assert abs(x_m - 52.5) < 0.2
    assert abs(y_m - 34.0) < 0.2


def test_homography_rejects_collinear_and_high_reprojection_error() -> None:
    # Collinear points should be rejected when min_inlier_spread_px > 0
    collinear_px = np.array([[100.0, 200.0], [200.0, 200.0], [300.0, 200.0], [400.0, 200.0]], dtype=np.float32)
    pitch_pts = np.array([[0.0, 0.0], [30.0, 0.0], [60.0, 0.0], [90.0, 0.0]], dtype=np.float32)
    est_col = solve_homography_ransac(collinear_px, pitch_pts, min_inlier_spread_px=10.0)
    assert est_col.is_valid is False
    assert is_homography_plausible(np.zeros((3, 3))) is False

    # Contradictory correspondences exceed tight max_reproj_error_px
    src = np.array([[0, 0], [100, 0], [100, 100], [0, 100], [50, 50]], dtype=np.float32)
    dst = np.array([[0, 0], [105, 0], [105, 68], [0, 68], [90, 10]], dtype=np.float32)
    est_err = solve_homography_ransac(src, dst, reproj_thresh_px=100.0, max_reproj_error_px=1.0)
    assert est_err.is_valid is False
    assert est_err.source == "high_reproj_error"


def test_temporal_smoothing_and_cached_fallback_respect_ttl_and_reset() -> None:
    pitch = FootballPitchSpec()
    base = np.eye(3, dtype=np.float64)
    noisy = base.copy()
    noisy[0, 2] = 10.0
    smoothed = smooth_homography_matrix(noisy, base, alpha=0.3)
    assert abs(smoothed[0, 2] - 3.0) < 1e-6

    # Build calibrator without loading YOLO weights to test pure temporal state logic
    cal = object.__new__(KeypointHomographyCalibrator)
    cal.surface = pitch
    cal.cfg = CalibrationConfig(max_cached_frames=2, ema_alpha=0.5, min_inlier_spread_px=10.0)
    cal._canonical_pts = {kp.index: (kp.x_m, kp.y_m) for kp in pitch.keypoints()}
    cal._ema_matrix = None
    cal._cached_age = 0

    kps = np.zeros((29, 2), dtype=np.float32)
    confs = np.zeros((29,), dtype=np.float32)
    # 4 pitch corners (indices 0, 5, 23, 28 in FootballPitchSpec)
    corner_map = {
        0: (100.0, 100.0),
        5: (100.0, 600.0),
        23: (1100.0, 100.0),
        28: (1100.0, 600.0),
    }
    for idx, pt in corner_map.items():
        kps[idx] = pt
        confs[idx] = 0.9

    est_ok = cal.estimate_from_keypoints(kps, confs)
    assert est_ok.is_valid is True
    assert est_ok.source == "keypoints"

    # Simulate partial/close-up frames without keypoints: cached for max_cached_frames=2
    empty_kps = np.zeros((29, 2), dtype=np.float32)
    empty_confs = np.zeros((29,), dtype=np.float32)
    assert cal.estimate_from_keypoints(empty_kps, empty_confs).source == "keypoints_cached"
    assert cal.estimate_from_keypoints(empty_kps, empty_confs).source == "keypoints_cached"
    assert cal.estimate_from_keypoints(empty_kps, empty_confs).is_valid is False

    # Reset simulates scene cut: cached matrix is immediately cleared
    cal.estimate_from_keypoints(kps, confs)
    cal.reset()
    assert cal.estimate_from_keypoints(empty_kps, empty_confs).is_valid is False


def test_projection_error_in_meters_on_fifa_reference_points() -> None:
    pitch = FootballPitchSpec()
    ref_pitch = np.array(
        [[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0], [52.5, 34.0], [16.5, 13.84]],
        dtype=np.float32,
    )
    # Exact affine-like pixel mapping: x_px = 100 + 10*x_m, y_px = 50 + 8*y_m
    ref_px = np.column_stack([100.0 + 10.0 * ref_pitch[:, 0], 50.0 + 8.0 * ref_pitch[:, 1]]).astype(np.float32)
    est = solve_homography_ransac(ref_px, ref_pitch, min_points=4)
    assert est.is_valid is True

    projected = []
    for px, py in ref_px:
        xm, ym, in_bounds = project_point_to_surface((float(px), float(py)), est.matrix, pitch)
        assert xm is not None and ym is not None
        assert in_bounds is True
        projected.append((xm, ym))

    metrics = compute_projection_error_m(projected, ref_pitch)
    assert metrics["count"] == len(ref_pitch)
    assert metrics["mean_error_m"] < 0.05
    assert metrics["max_error_m"] < 0.1

    _, _, out_bounds = project_point_to_surface((50.0, 50.0), est.matrix, pitch)
    assert out_bounds is False
