"""Tests for temporal event detection, passing network, PPDA, and experimental xG/xA."""

from __future__ import annotations

from pitchvision.config import EventsConfig
from pitchvision.events import (
    compute_passing_network,
    compute_ppda,
    detect_match_events,
    estimate_experimental_xg_xa,
)
from pitchvision.export import TrackRecord, compute_summary_metrics


def _r(
    frame_id: int,
    t: float,
    tid: int,
    team: int,
    x: float,
    y: float,
    role: str = "player",
    seg: int = 0,
) -> TrackRecord:
    return TrackRecord(
        segment_id=seg, frame_id=frame_id, timestamp_s=t, track_id=tid, role=role,
        team_id=team, confidence=0.9, is_interpolated=False,
        x1=10.0, y1=20.0, x2=40.0, y2=90.0, x_2d=x, y_2d=y,
        homography_valid=True, in_bounds=True,
    )


def test_detects_progressive_pass_turnover_recovery_and_shot() -> None:
    # Arrange:
    # f0: Team 0 player 1 controls ball at (40, 34)
    # f1: Team 0 player 2 receives progressive pass at (55, 34)
    # f2: Team 1 player 10 recovers ball at (57, 34)
    # f3..f4: Team 0 shoots ball fast toward right goal from (88, 34) to (105, 34)
    recs = [
        _r(0, 0.0, 1, 0, 40.0, 34.0),
        _r(0, 0.0, -1, -1, 40.5, 34.0, role="ball"),
        _r(1, 0.5, 2, 0, 55.0, 34.0),
        _r(1, 0.5, -1, -1, 55.5, 34.0, role="ball"),
        _r(2, 1.0, 10, 1, 57.0, 34.0),
        _r(2, 1.0, -1, -1, 57.5, 34.0, role="ball"),
        _r(3, 1.5, 3, 0, 88.0, 34.0),
        _r(3, 1.5, -1, -1, 88.5, 34.0, role="ball"),
        _r(4, 2.0, 3, 0, 90.0, 34.0),
        _r(4, 2.0, -1, -1, 105.0, 34.0, role="ball"),
    ]
    cfg = EventsConfig(enable_events=True, enable_experimental_xg_xa=True, min_shot_speed_mps=14.0)

    # Act
    events = detect_match_events(recs, config=cfg)
    types = [e.event_type for e in events]
    net = compute_passing_network(events)
    ppda = compute_ppda(events)
    xg_xa = estimate_experimental_xg_xa(events)
    summary = compute_summary_metrics(
        records=recs,
        total_segments=1,
        wide_segments=1,
        processed_frames=5,
        min_track_frames=1,
        events_config=cfg,
    )

    # Assert
    assert "pass" in types
    assert "turnover" in types
    assert "recovery" in types
    assert "goal" in types or "shot" in types
    assert all(e.review_status == "unreviewed" for e in events)

    pass_ev = next(e for e in events if e.event_type == "pass")
    assert pass_ev.actor_track_id == 1
    assert pass_ev.target_track_id == 2
    assert pass_ev.metadata["progressive"] is True

    assert net["team_0"]["total_passes"] == 1
    assert net["team_0"]["edges"][0] == {"from_track_id": 1, "to_track_id": 2, "count": 1}
    assert ppda["team_1"]["defensive_actions"] == 1
    assert ppda["team_1"]["ppda"] == 1.0

    assert xg_xa["experimental"] is True
    assert xg_xa["status"] == "experimental"
    assert xg_xa["team_0"]["xg"] > 0.0
    assert summary["events"]["experimental_xg_xa"]["experimental"] is True
    assert "unique_player_tracks" in summary
