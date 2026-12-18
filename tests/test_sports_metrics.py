"""Tests for physical and tactical football analytics (Issue #5)."""

from __future__ import annotations

from pitchvision.config import AnalyticsConfig
from pitchvision.export import TrackRecord, compute_summary_metrics
from pitchvision.sports import (
    PHYSICAL_ACCURACY_DISCLAIMER,
    compute_physical_metrics,
    compute_pitch_control,
    compute_shape_and_zones,
    compute_xt_metrics,
)


def _rec(
    frame_id: int,
    timestamp_s: float,
    track_id: int,
    team_id: int,
    x_2d: float,
    y_2d: float,
    role: str = "player",
    segment_id: int = 0,
) -> TrackRecord:
    return TrackRecord(
        segment_id=segment_id,
        frame_id=frame_id,
        timestamp_s=timestamp_s,
        track_id=track_id,
        role=role,
        team_id=team_id,
        confidence=0.9,
        is_interpolated=False,
        x1=10.0,
        y1=20.0,
        x2=40.0,
        y2=90.0,
        x_2d=x_2d,
        y_2d=y_2d,
        homography_valid=True,
        in_bounds=True,
    )


def test_physical_metrics_computes_sprint_and_filters_teleport_outlier() -> None:
    # Arrange: player runs at 8 m/s (sprint) for 3 steps (2.4m total at 10Hz), then teleports +50m
    recs = [
        _rec(0, 0.0, 1, 0, 20.0, 30.0),
        _rec(1, 0.1, 1, 0, 20.8, 30.0),
        _rec(2, 0.2, 1, 0, 21.6, 30.0),
        _rec(3, 0.3, 1, 0, 22.4, 30.0),
        _rec(4, 0.4, 1, 0, 72.4, 30.0),  # 500 m/s outlier -> ignored
    ]
    cfg = AnalyticsConfig(sprint_threshold_mps=7.0, max_speed_mps=12.5)

    # Act
    out = compute_physical_metrics(recs, config=cfg)

    # Assert
    assert out["disclaimer"] == PHYSICAL_ACCURACY_DISCLAIMER
    assert abs(out["total_distance_m"] - 2.4) < 0.05
    assert abs(out["max_speed_mps"] - 8.0) < 0.1
    assert out["players"][0]["sprint_count"] == 1
    assert abs(out["players"][0]["sprint_distance_m"] - 2.4) < 0.05


def test_pitch_control_shape_and_xt_on_synthetic_match() -> None:
    # Arrange: Team 0 dominates left half, Team 1 sits far right; ball progresses toward right goal
    recs: list[TrackRecord] = []
    for f in range(5):
        t = f * 0.2
        recs.extend(
            [
                _rec(f, t, 1, 0, 20.0, 20.0),
                _rec(f, t, 2, 0, 35.0 + f * 4.0, 48.0),
                _rec(f, t, 10, 1, 80.0, 25.0),
                _rec(f, t, 11, 1, 90.0, 45.0),
                _rec(f, t, -1, -1, 35.0 + f * 4.0, 48.0, role="ball"),
            ]
        )

    # Act
    pc = compute_pitch_control(recs, grid_shape=(10, 6))
    shape = compute_shape_and_zones(recs)
    xt = compute_xt_metrics(recs, grid_shape=(12, 8))
    summary = compute_summary_metrics(
        records=recs,
        total_segments=1,
        wide_segments=1,
        processed_frames=5,
        min_track_frames=2,
        analytics_config=AnalyticsConfig(),
    )

    # Assert
    assert pc is not None
    assert abs((pc["team_0_pct"] + pc["team_1_pct"]) - 100.0) < 0.2
    assert pc["team_0_pct"] > pc["team_1_pct"]  # Team 0 controls more space behind 60m

    assert abs(shape["team_0"]["avg_length_m"] - 23.0) < 0.1
    assert abs(shape["team_0"]["avg_width_m"] - 28.0) < 0.1
    assert shape["team_0"]["thirds_pct"]["x_0_35"] == 50.0
    assert shape["team_1"]["thirds_pct"]["x_70_105"] == 100.0

    assert xt is not None
    assert xt["team_0"]["xt_positive_gain"] > 0.0
    assert "analytics" in summary
    # Existing summary keys remain intact
    assert summary["unique_player_tracks"] == 4
    assert summary["homography_valid_rate"] == 1.0
