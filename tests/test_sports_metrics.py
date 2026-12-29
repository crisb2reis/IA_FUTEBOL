"""Tests for physical and tactical football analytics (Issue #5)."""

from __future__ import annotations

import pytest

from pitchvision.config import AnalyticsConfig
from pitchvision.export import TrackRecord, compute_summary_metrics
from pitchvision.sports import (
    PHYSICAL_ACCURACY_DISCLAIMER,
    compute_physical_metrics,
    compute_pitch_control,
    compute_shape_and_zones,
    compute_xt_metrics,
)
from pitchvision.sports.metrics import _estimate_velocities, _records_to_df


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


def _track(xs: list[float], ts: list[float], track_id: int = 1) -> list[TrackRecord]:
    return [_rec(i, ts[i], track_id, 0, x, 30.0) for i, x in enumerate(xs)]


def test_acceleration_spike_step_is_discarded_from_distance_and_speed() -> None:
    # Speed 2 m/s for 3 steps (0.1 s each), then a step at 6 m/s: 40 m/s^2 against 2 m/s,
    # above max_accel_mps2 = 10, so that step is removed. The next step (6 m/s after 6 m/s)
    # has no acceleration and is kept.
    xs = [0.0, 0.2, 0.4, 0.6, 1.2, 1.8]
    ts = [0.1 * i for i in range(len(xs))]
    out = compute_physical_metrics(_track(xs, ts), config=AnalyticsConfig())

    # Rule: 0.2 + 0.2 + 0.2 + 0.6 = 1.2 m (the 0.6 m spike step is excluded).
    assert out["total_distance_m"] == pytest.approx(1.2, abs=0.01)
    assert out["players"][0]["distance_m"] == pytest.approx(1.2, abs=0.01)
    assert out["max_speed_mps"] == pytest.approx(6.0, abs=0.01)
    assert out["max_accel_mps2"] == pytest.approx(0.0, abs=0.01)


def test_discarded_step_between_two_sprints_splits_the_sprint_block() -> None:
    # Three sprint steps at 8 m/s, a 50 m/s teleport step (discarded), then three more sprint steps.
    # The discarded step breaks the block: two sprint bouts, not one.
    xs = [20.0, 20.8, 21.6, 22.4, 27.4, 28.2, 29.0, 29.8]
    ts = [0.1 * i for i in range(len(xs))]
    out = compute_physical_metrics(_track(xs, ts), config=AnalyticsConfig(sprint_threshold_mps=7.0))

    player = out["players"][0]
    assert player["sprint_count"] == 2
    assert player["sprint_distance_m"] == pytest.approx(4.8, abs=0.01)
    assert player["distance_m"] == pytest.approx(4.8, abs=0.01)


def test_max_speed_from_config_discards_faster_steps() -> None:
    # The same 8 m/s run: kept with the default limit (12.5), discarded when the config limit is 7.5.
    xs = [20.0, 20.8, 21.6, 22.4]
    ts = [0.1 * i for i in range(len(xs))]
    recs = _track(xs, ts)

    assert compute_physical_metrics(recs, config=AnalyticsConfig())["total_distance_m"] > 0.0
    strict = compute_physical_metrics(recs, config=AnalyticsConfig(max_speed_mps=7.5))
    assert strict["total_distance_m"] == 0.0
    assert strict["players"] == []

    df = _records_to_df(recs)
    assert (_estimate_velocities(df, AnalyticsConfig())["speed_mps"] > 0.0).any()
    assert (_estimate_velocities(df, AnalyticsConfig(max_speed_mps=7.5))["speed_mps"] == 0.0).all()


def test_max_step_gap_from_config_controls_long_tracking_gaps() -> None:
    # One 1.5 s gap between two frames: dropped with the default 1.0 s limit, kept with 2.0 s.
    recs = _track([20.0, 21.0], [0.0, 1.5])

    assert compute_physical_metrics(recs, config=AnalyticsConfig())["total_distance_m"] == 0.0
    relaxed = compute_physical_metrics(recs, config=AnalyticsConfig(max_step_gap_s=2.0))
    assert relaxed["total_distance_m"] == pytest.approx(1.0, abs=0.01)
