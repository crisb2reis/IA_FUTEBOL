"""Tests for entries into the attacking final third (T1)."""

from __future__ import annotations

from pitchvision.config import EventsConfig
from pitchvision.events import detect_match_events
from pitchvision.events.final_third import compute_final_third_entries
from pitchvision.export import TrackRecord


def _r(
    frame_id: int,
    t: float,
    tid: int,
    team: int,
    x: float,
    y: float = 34.0,
    role: str = "player",
    seg: int = 0,
) -> TrackRecord:
    return TrackRecord(
        segment_id=seg, frame_id=frame_id, timestamp_s=t, track_id=tid, role=role,
        team_id=team, confidence=0.9, is_interpolated=False,
        x1=10.0, y1=20.0, x2=40.0, y2=90.0, x_2d=x, y_2d=y,
        homography_valid=True, in_bounds=True,
    )


def _run(recs: list[TrackRecord]) -> dict:
    cfg = EventsConfig(enable_events=True)
    events = detect_match_events(recs, config=cfg)
    import pandas as pd

    df = pd.DataFrame([r.__dict__ for r in recs])
    return compute_final_third_entries(df, events, config=cfg)


def test_pass_into_final_third_is_counted_as_pass_entry() -> None:
    # Team 0 player 1 holds the ball at x=50, passes to player 2 at x=55, who carries it to x=75
    recs = [
        _r(0, 0.0, 1, 0, 50.0),
        _r(0, 0.0, -1, -1, 50.0, role="ball"),
        _r(1, 0.5, 2, 0, 55.0),
        _r(1, 0.5, -1, -1, 55.0, role="ball"),
        _r(2, 1.0, 2, 0, 75.0),
        _r(2, 1.0, -1, -1, 75.0, role="ball"),
    ]
    result = _run(recs)

    assert result["team_0"]["entries"] == 1
    assert result["team_0"]["by_type"]["pass"] == 1
    assert result["team_1"]["entries"] == 0
    assert result["entries"][0]["track_id"] == 2


def test_carry_after_pass_window_is_classified_as_carry() -> None:
    # Pass happens at t=0.5 outside the third; the ball enters the third at t=5.0 by dribbling,
    # which is beyond the default 3s possession window
    recs = [
        _r(0, 0.0, 1, 0, 40.0),
        _r(0, 0.0, -1, -1, 40.0, role="ball"),
        _r(1, 0.5, 2, 0, 50.0),
        _r(1, 0.5, -1, -1, 50.0, role="ball"),
        _r(2, 2.0, 2, 0, 60.0),
        _r(2, 2.0, -1, -1, 60.0, role="ball"),
        _r(3, 5.0, 2, 0, 72.0),
        _r(3, 5.0, -1, -1, 72.0, role="ball"),
    ]
    result = _run(recs)

    assert result["team_0"]["entries"] == 1
    assert result["team_0"]["by_type"]["carry"] == 1
    assert result["entries"][0]["track_id"] == 2


def test_recovery_inside_final_third_is_classified_as_recovery() -> None:
    # Team 1 holds the ball at x=60, then team 0 player 1 wins it at x=72 (inside team 0's final third)
    recs = [
        _r(0, 0.0, 10, 1, 60.0),
        _r(0, 0.0, -1, -1, 60.0, role="ball"),
        _r(1, 0.5, 1, 0, 72.0),
        _r(1, 0.5, -1, -1, 72.0, role="ball"),
    ]
    result = _run(recs)

    assert result["team_0"]["entries"] == 1
    assert result["team_0"]["by_type"]["recovery"] == 1


def test_ball_staying_inside_third_is_counted_once() -> None:
    recs = [
        _r(0, 0.0, 1, 0, 40.0),
        _r(0, 0.0, -1, -1, 40.0, role="ball"),
        _r(1, 0.5, 2, 0, 50.0),
        _r(1, 0.5, -1, -1, 50.0, role="ball"),
        _r(2, 1.0, 2, 0, 75.0),
        _r(2, 1.0, -1, -1, 75.0, role="ball"),
        _r(3, 1.5, 2, 0, 80.0),
        _r(3, 1.5, -1, -1, 80.0, role="ball"),
        _r(4, 2.0, 2, 0, 85.0),
        _r(4, 2.0, -1, -1, 85.0, role="ball"),
    ]
    result = _run(recs)

    assert result["team_0"]["entries"] == 1


def test_loose_ball_in_third_produces_no_entry() -> None:
    # No pass or recovery happens, so nobody is shown to have possession
    recs = [
        _r(0, 0.0, -1, -1, 40.0, role="ball"),
        _r(1, 1.0, -1, -1, 75.0, role="ball"),
    ]
    result = _run(recs)

    assert result["team_0"]["entries"] == 0
    assert result["team_1"]["entries"] == 0
    assert result["entries"] == []


def test_team_1_entry_uses_mirrored_third() -> None:
    # Team 1 attacks towards x=0, so the final third for team 1 is x <= 35
    recs = [
        _r(0, 0.0, 11, 1, 60.0),
        _r(0, 0.0, -1, -1, 60.0, role="ball"),
        _r(1, 0.5, 12, 1, 55.0),
        _r(1, 0.5, -1, -1, 55.0, role="ball"),
        _r(2, 1.0, 12, 1, 30.0),
        _r(2, 1.0, -1, -1, 30.0, role="ball"),
    ]
    result = _run(recs)

    assert result["team_1"]["entries"] == 1
    assert result["team_1"]["by_type"]["pass"] == 1


def test_summary_bundle_includes_final_third_entries() -> None:
    from pitchvision.events.analytics import summarize_events

    recs = [
        _r(0, 0.0, 1, 0, 50.0),
        _r(0, 0.0, -1, -1, 50.0, role="ball"),
        _r(1, 0.5, 2, 0, 55.0),
        _r(1, 0.5, -1, -1, 55.0, role="ball"),
        _r(2, 1.0, 2, 0, 75.0),
        _r(2, 1.0, -1, -1, 75.0, role="ball"),
    ]
    bundle = summarize_events(recs, config=EventsConfig(enable_events=True))
    assert bundle["final_third_entries"]["team_0"]["entries"] == 1


def test_momentum_series_favours_team_with_possession_and_entries() -> None:
    from pitchvision.events.analytics import summarize_events

    recs = [
        _r(0, 0.0, 1, 0, 50.0),
        _r(0, 0.0, -1, -1, 50.0, role="ball"),
        _r(1, 0.5, 2, 0, 55.0),
        _r(1, 0.5, -1, -1, 55.0, role="ball"),
        _r(2, 1.0, 2, 0, 75.0),
        _r(2, 1.0, -1, -1, 75.0, role="ball"),
        _r(3, 9.0, 2, 0, 75.0),
        _r(3, 9.0, -1, -1, 75.0, role="ball"),
    ]
    bundle = summarize_events(recs, config=EventsConfig(enable_events=True, momentum_step_s=5.0))
    series = bundle["momentum"]["series"]

    assert bundle["momentum"]["experimental"] is True
    assert series[0]["timestamp_s"] == 0.0
    assert series[0]["momentum"] == 0.0  # no signal yet at t=0
    last = series[-1]
    assert last["momentum"] > 0.0  # team 0 owns the ball and enters the third
    assert last["team_1_score"] == 0.0
