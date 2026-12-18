"""Integration and schema integrity tests for telemetry, tracking isolation, and export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pitchvision.calibration import project_point_to_surface, solve_homography_ransac
from pitchvision.config import AnalyticsConfig
from pitchvision.export import (
    TrackRecord,
    compute_summary_metrics,
    write_summary_json,
    write_tracks_parquet,
)
from pitchvision.sports import FootballPitchSpec
from pitchvision.teams import smooth_track_teams_by_segment
from pitchvision.telemetry import PipelineTelemetry
from pitchvision.tracking import SegmentTracker
from pitchvision.tracking.detector import FrameDetections

REQUIRED_PARQUET_COLUMNS = {
    "segment_id",
    "frame_id",
    "timestamp_s",
    "track_id",
    "role",
    "team_id",
    "confidence",
    "is_interpolated",
    "x1",
    "y1",
    "x2",
    "y2",
    "x_2d",
    "y_2d",
    "homography_valid",
    "in_bounds",
}

REQUIRED_SUMMARY_KEYS = {
    "total_segments",
    "wide_shot_segments",
    "processed_frames",
    "total_records",
    "unique_player_tracks",
    "raw_player_tracks",
    "ball_detection_rate",
    "homography_valid_rate",
    "team_possession_proxy_pct",
}


def test_telemetry_collects_stages_fps_and_resource_info() -> None:
    tel = PipelineTelemetry()
    with tel.stage("segmentation"):
        _ = sum(range(1000))
    tel.record_stage("tracking", 0.25)

    report = tel.build_report(processed_frames=50, device="cpu")
    assert report["processed_frames"] == 50
    assert report["fps_effective"] > 0.0
    assert "segmentation" in report["stages_seconds"]
    assert report["stages_seconds"]["tracking"] >= 0.25
    assert "cpu_count" in report["cpu_memory"]
    assert "available" in report["gpu"]


def test_schemas_and_cross_segment_isolation_end_to_end(tmp_path: Path) -> None:
    # 1. Track ID isolation across scene cuts
    t0 = SegmentTracker(fps=25.0, id_offset=0)
    t1 = SegmentTracker(fps=25.0, id_offset=10)
    frame = np.full((180, 320, 3), 80, dtype=np.uint8)
    det = FrameDetections(
        xyxy=np.array([[30.0, 40.0, 60.0, 100.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0], dtype=np.int32),
        roles=["player"],
    )
    e0 = t0.update(det, frame_bgr=frame)
    e1 = t1.update(det, frame_bgr=frame)
    assert e0[0].track_id != e1[0].track_id

    # 2. Majority-vote teams strictly per segment
    resolved = smooth_track_teams_by_segment([(0, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)])
    assert resolved == {(0, 1): 0, (1, 1): 1}

    # 3. Homography projection into 105m x 68m FIFA pitch
    pitch = FootballPitchSpec()
    dst = np.array([[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0]], dtype=np.float32)
    src = np.array([[100.0, 100.0], [1150.0, 100.0], [1150.0, 780.0], [100.0, 780.0]], dtype=np.float32)
    est = solve_homography_ransac(src, dst)
    xm, ym, ok = project_point_to_surface((625.0, 440.0), est.matrix, pitch)
    assert est.is_valid and ok and xm is not None and ym is not None
    assert abs(xm - 52.5) < 0.2 and abs(ym - 34.0) < 0.2

    # 4. Parquet & summary.json schema integrity
    records = [
        TrackRecord(
            segment_id=0, frame_id=0, timestamp_s=0.0, track_id=e0[0].track_id, role="player",
            team_id=0, confidence=0.9, is_interpolated=False,
            x1=30.0, y1=40.0, x2=60.0, y2=100.0, x_2d=xm, y_2d=ym,
            homography_valid=True, in_bounds=True,
        ),
        TrackRecord(
            segment_id=1, frame_id=10, timestamp_s=0.4, track_id=e1[0].track_id, role="player",
            team_id=1, confidence=0.9, is_interpolated=False,
            x1=30.0, y1=40.0, x2=60.0, y2=100.0, x_2d=70.0, y_2d=34.0,
            homography_valid=True, in_bounds=True,
        ),
    ]
    pq_path = write_tracks_parquet(records, tmp_path / "tracks.parquet")
    df = pd.read_parquet(pq_path)
    assert REQUIRED_PARQUET_COLUMNS.issubset(set(df.columns))
    assert len(df) == 2

    summary = compute_summary_metrics(
        records=records,
        total_segments=2,
        wide_segments=2,
        processed_frames=2,
        min_track_frames=1,
        analytics_config=AnalyticsConfig(),
    )
    summary["telemetry"] = PipelineTelemetry().build_report(processed_frames=2, device="cpu")
    s_path = write_summary_json(summary, tmp_path / "summary.json")
    loaded = json.loads(s_path.read_text(encoding="utf-8"))
    assert REQUIRED_SUMMARY_KEYS.issubset(set(loaded.keys()))
    assert "analytics" in loaded
    assert "telemetry" in loaded
