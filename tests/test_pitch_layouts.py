"""Tests for the external 32-point keypoint layout (Football-PitchVision, MIT)."""

from __future__ import annotations

import numpy as np
import pytest

from pitchvision.calibration.homography import solve_homography_ransac
from pitchvision.calibration.pitch_layouts import (
    LAYOUT_PITCHVISION32,
    LAYOUT_SURFACE,
    canonical_positions_m,
    pitchvision32_positions_m,
)
from pitchvision.config import CalibrationConfig


def test_layout_has_32_points_inside_pitch() -> None:
    pts = pitchvision32_positions_m(105.0, 68.0)
    assert sorted(pts) == list(range(1, 33))
    for x, y in pts.values():
        assert 0.0 <= x <= 105.0 and 0.0 <= y <= 68.0


def test_corners_and_centre_map_to_pitch_corners() -> None:
    pts = pitchvision32_positions_m(105.0, 68.0)
    assert pts[1] == pytest.approx((0.0, 0.0))          # top-left corner
    assert pts[6] == pytest.approx((0.0, 68.0))         # bottom-left corner
    assert pts[30] == pytest.approx((105.0, 68.0))      # bottom-right corner
    assert pts[14] == pytest.approx((52.5, 0.0))        # halfway line, top touchline
    assert pts[31][1] == pytest.approx(34.0)            # centre circle, left point on the centre line


def test_layout_is_scaled_to_surface_size() -> None:
    small = pitchvision32_positions_m(52.5, 34.0)
    big = pitchvision32_positions_m(105.0, 68.0)
    for idx in big:
        assert small[idx][0] == pytest.approx(big[idx][0] / 2)
        assert small[idx][1] == pytest.approx(big[idx][1] / 2)


def test_surface_layout_passes_through_unchanged() -> None:
    surface = {1: (0.0, 0.0), 2: (105.0, 68.0)}
    assert canonical_positions_m(LAYOUT_SURFACE, surface, 105.0, 68.0) == surface


def test_unknown_layout_is_rejected() -> None:
    with pytest.raises(ValueError):
        canonical_positions_m("nope", {}, 105.0, 68.0)


def test_homography_recovers_synthetic_projection() -> None:
    # Known camera homography from pitch metres to pixels; the model keypoints are its projections.
    pitch = pitchvision32_positions_m(105.0, 68.0)
    H_true = np.array([[12.0, 1.5, 300.0], [0.4, 9.0, 120.0], [0.0004, 0.0002, 1.0]])
    idxs = sorted(pitch)
    m = np.array([pitch[i] for i in idxs], dtype=np.float32)
    px = []
    for x, y in m:
        p = H_true @ np.array([x, y, 1.0])
        px.append((p[0] / p[2], p[1] / p[2]))
    est = solve_homography_ransac(
        np.array(px, dtype=np.float32), m,
        reproj_thresh_px=2.0, min_points=4, max_reproj_error_px=2.0, min_inlier_spread_px=1.0,
        max_cond=1e9,
    )
    assert est.is_valid
    assert est.reprojection_error_px is not None and est.reprojection_error_px < 1e-2


def test_calibration_config_defaults_to_surface_layout() -> None:
    assert CalibrationConfig().keypoint_layout == LAYOUT_SURFACE
    assert CalibrationConfig(keypoint_layout=LAYOUT_PITCHVISION32).keypoint_layout == LAYOUT_PITCHVISION32


def test_default_config_enables_keypoint_calibration() -> None:
    from pitchvision.config import load_config

    cfg = load_config()
    assert cfg.calibration.mode == "auto"
    assert cfg.calibration.keypoints_model_path == "weights/pitch_keypoints.pt"
    assert cfg.calibration.keypoint_layout == LAYOUT_PITCHVISION32


def test_missing_keypoint_weights_fail_with_clear_message(tmp_path) -> None:
    from pitchvision.calibration.homography import build_calibrator
    from pitchvision.sports.football import FootballPitchSpec

    cfg = CalibrationConfig(mode="auto", keypoints_model_path=str(tmp_path / "nao_existe.pt"))
    with pytest.raises(FileNotFoundError, match="Pesos de keypoints"):
        build_calibrator(FootballPitchSpec(), cfg)
