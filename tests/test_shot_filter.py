"""Tests for scene cut detection and wide-shot pitch filtering."""

from pathlib import Path

import cv2
import numpy as np

from pitchvision.config import SegmentationConfig
from pitchvision.segmentation.shot_filter import (
    build_pitch_mask,
    compute_grass_ratio,
    detect_wide_shots,
    is_point_in_mask,
)


def _write_synthetic_broadcast(path: Path, fps: int = 10) -> None:
    """Create a 3-shot synthetic video: green wide -> dark closeup -> green wide."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 180))

    green_frame = np.full((180, 320, 3), (40, 140, 45), dtype=np.uint8)
    dark_frame = np.full((180, 320, 3), (15, 15, 25), dtype=np.uint8)

    for _ in range(25):  # 2.5s green wide shot
        writer.write(green_frame)
    for _ in range(20):  # 2.0s non-pitch cut
        writer.write(dark_frame)
    for _ in range(25):  # 2.5s green wide shot
        writer.write(green_frame)
    writer.release()


def test_compute_grass_ratio_separates_green_and_dark() -> None:
    # Arrange
    green = np.full((64, 64, 3), (40, 140, 45), dtype=np.uint8)
    dark = np.full((64, 64, 3), (15, 15, 25), dtype=np.uint8)

    # Act
    green_ratio = compute_grass_ratio(green)
    dark_ratio = compute_grass_ratio(dark)

    # Assert
    assert green_ratio > 0.90
    assert dark_ratio < 0.05


def test_detect_wide_shots_filters_non_pitch_cuts(tmp_path: Path) -> None:
    # Arrange
    video_path = tmp_path / "broadcast.mp4"
    _write_synthetic_broadcast(video_path)
    cfg = SegmentationConfig(
        scene_threshold=20.0,
        min_segment_duration_s=1.0,
        sample_fps=2.0,
        min_grass_ratio=0.35,
    )

    # Act
    segments = detect_wide_shots(video_path, cfg)
    wide = [s for s in segments if s.is_wide_shot]

    # Assert
    assert len(segments) >= 3
    assert len(wide) == 2
    assert all(s.grass_ratio >= 0.85 for s in wide)


def test_build_pitch_mask_excludes_stands_and_sideline() -> None:
    # Arrange: top 30% dark stands, bottom 70% green pitch
    frame = np.full((200, 320, 3), (15, 15, 25), dtype=np.uint8)
    frame[60:, :] = (40, 140, 45)

    # Act
    mask = build_pitch_mask(frame)

    # Assert
    assert mask is not None
    assert is_point_in_mask(mask, 160, 140) is True
    assert is_point_in_mask(mask, 160, 20) is False
