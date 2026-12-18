"""Tests for video technical quality gate, lens undistortion, and framing warnings."""

from __future__ import annotations

import numpy as np
import pytest

from pitchvision.calibration import LensUndistorter
from pitchvision.config import CameraGateConfig
from pitchvision.ingestion import classify_framing_warnings, evaluate_video_gate


def test_video_gate_pass_warn_and_strict() -> None:
    ok_res = evaluate_video_gate(1920, 1080, 30.0, CameraGateConfig(mode="strict"))
    assert ok_res.passed is True
    assert ok_res.warnings == []
    assert ok_res.estimated_px_per_m > 18.0

    warn_res = evaluate_video_gate(640, 360, 15.0, CameraGateConfig(mode="warn"))
    assert warn_res.passed is False
    assert len(warn_res.warnings) >= 3

    with pytest.raises(ValueError, match="strict"):
        evaluate_video_gate(640, 360, 15.0, CameraGateConfig(mode="strict"))


def test_framing_warnings_distinguish_tv_cuts_and_panoramic() -> None:
    gate_tv = evaluate_video_gate(1280, 720, 25.0, CameraGateConfig(mode="warn"))
    framing_tv, warns_tv = classify_framing_warnings(
        total_segments=4, wide_segments=2, gate_result=gate_tv, framing_source="auto"
    )
    assert framing_tv == "tv_broadcast_cuts"
    assert any("tv_broadcast_cuts" in w for w in warns_tv)

    gate_pan = evaluate_video_gate(1920, 1080, 30.0, CameraGateConfig(mode="warn"))
    framing_pan, _ = classify_framing_warnings(
        total_segments=1, wide_segments=1, gate_result=gate_pan, framing_source="auto"
    )
    assert framing_pan == "panoramic_fixed"


def test_lens_undistorter_neutral_and_active() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[20:100, 40:120] = 255

    # Neutral fallback when no camera profile is provided
    noop = LensUndistorter()
    assert noop.enabled is False
    assert noop.undistort_frame(frame) is frame

    # Active undistortion modifies pixels when non-zero distortion coefficients are given
    cam_mat = [[120.0, 0.0, 80.0], [0.0, 120.0, 60.0], [0.0, 0.0, 1.0]]
    dist = [-0.35, 0.12, 0.0, 0.0, 0.0]
    active = LensUndistorter(camera_matrix=cam_mat, dist_coeffs=dist)
    assert active.enabled is True
    rectified = active.undistort_frame(frame)
    assert rectified.shape == frame.shape
    assert not np.array_equal(rectified, frame)
