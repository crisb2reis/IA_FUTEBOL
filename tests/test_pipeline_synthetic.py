"""End-to-end synthetic integration test for PitchVisionPipeline."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pitchvision.config import (
    AnchorPointConfig,
    AppConfig,
    CalibrationConfig,
    SegmentationConfig,
    TeamsConfig,
)
from pitchvision.pipeline import PitchVisionPipeline
from pitchvision.tracking.detector import FrameDetections


class _StubMovingPlayerDetector:
    """Deterministic stub detector simulating two teams + moving ball across frames."""

    def __init__(self) -> None:
        self._frame_idx = 0

    def detect_frame(self, frame_bgr: np.ndarray) -> FrameDetections:
        dx = (self._frame_idx % 20) * 4.0
        self._frame_idx += 1

        # Player A (left, moving right), Player B (right, moving left), Ball in middle
        boxes = np.array(
            [
                [100.0 + dx, 100.0, 150.0 + dx, 220.0],
                [420.0 - dx, 110.0, 470.0 - dx, 230.0],
                [270.0 + dx * 0.5, 195.0, 286.0 + dx * 0.5, 211.0],
            ],
            dtype=np.float32,
        )
        conf = np.array([0.92, 0.90, 0.78], dtype=np.float32)
        cls_id = np.array([0, 0, 32], dtype=np.int32)
        roles = ["player", "player", "ball"]
        return FrameDetections(xyxy=boxes, confidence=conf, class_id=cls_id, roles=roles)


def _create_synthetic_match_clip(path: Path, num_frames: int = 25, fps: int = 10) -> None:
    """Write a synthetic green pitch video with two colored players moving."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (640, 360))
    for idx in range(num_frames):
        frame = np.full((360, 640, 3), (38, 138, 42), dtype=np.uint8)
        dx = int((idx % 20) * 4)
        # Red jersey player
        cv2.rectangle(frame, (100 + dx, 100), (150 + dx, 220), (30, 30, 225), -1)
        # Blue jersey player
        cv2.rectangle(frame, (420 - dx, 110), (470 - dx, 230), (225, 70, 30), -1)
        # White ball
        cv2.circle(frame, (278 + int(dx * 0.5), 203), 7, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_pipeline_process_video_synthetic_end_to_end(tmp_path: Path) -> None:
    # Arrange
    clip_path = tmp_path / "synthetic_match.mp4"
    out_dir = tmp_path / "outputs"
    _create_synthetic_match_clip(clip_path)

    cfg = AppConfig(
        segmentation=SegmentationConfig(
            scene_threshold=27.0,
            min_segment_duration_s=1.0,
            sample_fps=2.0,
            min_grass_ratio=0.30,
        ),
        teams=TeamsConfig(min_samples_for_fit=6),
        calibration=CalibrationConfig(
            mode="manual_anchors",
            manual_anchors=[
                AnchorPointConfig(pixel=(0.0, 0.0), pitch_m=(0.0, 0.0)),
                AnchorPointConfig(pixel=(640.0, 0.0), pitch_m=(105.0, 0.0)),
                AnchorPointConfig(pixel=(640.0, 360.0), pitch_m=(105.0, 68.0)),
                AnchorPointConfig(pixel=(0.0, 360.0), pitch_m=(0.0, 68.0)),
            ],
        ),
    )

    pipeline = PitchVisionPipeline(config=cfg, detector=_StubMovingPlayerDetector())

    # Act
    result = pipeline.process_video(clip_path, output_dir=out_dir)

    # Assert
    assert result.parquet_path is not None and result.parquet_path.exists()
    assert result.summary_path is not None and result.summary_path.exists()
    assert result.annotated_video_path is not None and result.annotated_video_path.exists()

    df = pd.read_parquet(result.parquet_path)
    assert len(df) > 0
    assert {"player", "ball"}.issubset(set(df["role"].unique()))
    assert df["homography_valid"].all()
    assert result.summary["wide_shot_segments"] == 1
    assert result.summary["team_0_tracks"] >= 1
    assert result.summary["team_1_tracks"] >= 1
