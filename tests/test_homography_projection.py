"""Tests for homography estimation and 2D pitch projection."""

import numpy as np

from pitchvision.calibration.homography import ManualAnchorCalibrator, solve_homography_ransac
from pitchvision.calibration.projection import project_point_to_surface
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
