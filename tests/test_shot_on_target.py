"""Tests for shots on target (T7): goal-mouth crossing and per-team shot summary."""

from __future__ import annotations

from pitchvision.config import EventsConfig
from pitchvision.events import detect_match_events
from pitchvision.events.analytics import compute_shot_summary
from pitchvision.events.detector import shot_on_target
from pitchvision.export import TrackRecord


def test_shot_inside_goal_mouth_is_on_target() -> None:
    # Team 0 attacks x=105; ball path from (90, 34) to (100, 35) crosses x=105 at y~35.5
    assert shot_on_target((90.0, 34.0), (100.0, 35.0), team_id=0) is True


def test_shot_wide_of_posts_is_off_target() -> None:
    # Path from (90, 34) to (100, 10) crosses x=105 far outside the posts (y~-2)
    assert shot_on_target((90.0, 34.0), (100.0, 10.0), team_id=0) is False


def test_shot_direction_away_from_goal_has_no_verdict() -> None:
    # Team 0 shoots towards x=105, but the ball moves back towards own goal
    assert shot_on_target((90.0, 34.0), (80.0, 34.0), team_id=0) is None


def test_team_1_attacks_towards_x_zero() -> None:
    assert shot_on_target((15.0, 34.0), (5.0, 34.0), team_id=1) is True
    assert shot_on_target((15.0, 34.0), (5.0, 5.0), team_id=1) is False


def _r(frame_id: int, t: float, tid: int, team: int, x: float, y: float, role: str = "player") -> TrackRecord:
    return TrackRecord(
        segment_id=0, frame_id=frame_id, timestamp_s=t, track_id=tid, role=role,
        team_id=team, confidence=0.9, is_interpolated=False,
        x1=10.0, y1=20.0, x2=40.0, y2=90.0, x_2d=x, y_2d=y,
        homography_valid=True, in_bounds=True,
    )


def test_shot_summary_counts_on_and_off_target_per_team() -> None:
    # Team 0 strikes the ball from the edge of the box in one fast step into the goal mouth
    recs = [
        _r(0, 0.0, 3, 0, 88.0, 34.0),
        _r(0, 0.0, -1, -1, 88.5, 34.0, role="ball"),
        _r(1, 0.5, 3, 0, 90.0, 34.0),
        _r(1, 0.5, -1, -1, 105.0, 34.0, role="ball"),
    ]
    cfg = EventsConfig(enable_events=True, min_shot_speed_mps=10.0)
    events = detect_match_events(recs, config=cfg)
    summary = compute_shot_summary(events)

    assert summary["team_0"]["shots"] == 1
    assert summary["team_0"]["on_target"] == 1
    assert summary["team_0"]["off_target"] == 0
    assert summary["team_0"]["goals"] == 1
    assert summary["team_1"] == {"shots": 0, "on_target": 0, "off_target": 0, "unclassified": 0, "goals": 0}


def test_unclassified_shot_is_not_counted_as_on_or_off_target() -> None:
    from pitchvision.events.detector import MatchEvent

    events = [
        MatchEvent(
            event_id=1, segment_id=0, frame_id=1, timestamp_s=0.5, event_type="shot", team_id=1,
            actor_track_id=None, target_track_id=None, position_m={"x": 20.0, "y": 34.0},
            confidence=0.5, metadata={"on_target": None},
        )
    ]
    summary = compute_shot_summary(events)
    assert summary["team_1"]["shots"] == 1
    assert summary["team_1"]["unclassified"] == 1
    assert summary["team_1"]["on_target"] == 0
    assert summary["team_1"]["off_target"] == 0
