"""Tests for the desarmes (ball wins) count per team (M5)."""

from __future__ import annotations

from pitchvision.events.analytics import compute_defensive_summary, summarize_events
from pitchvision.events.detector import MatchEvent


def _ev(i: int, kind: str, team: int) -> MatchEvent:
    return MatchEvent(
        event_id=i, segment_id=0, frame_id=i, timestamp_s=float(i), event_type=kind,  # type: ignore[arg-type]
        team_id=team, actor_track_id=1, target_track_id=None,
        position_m={"x": 50.0, "y": 34.0}, confidence=0.9,
    )


def test_desarmes_count_recoveries_per_team() -> None:
    events = [
        _ev(0, "recovery", 0), _ev(1, "recovery", 0), _ev(2, "recovery", 1),
        _ev(3, "turnover", 0),   # loss of possession is not a desarme
        _ev(4, "pass", 1),
    ]
    result = compute_defensive_summary(events)
    assert result == {"team_0": {"desarmes": 2}, "team_1": {"desarmes": 1}}


def test_no_events_gives_zero() -> None:
    assert compute_defensive_summary([]) == {"team_0": {"desarmes": 0}, "team_1": {"desarmes": 0}}


def test_summary_bundle_includes_defensive_summary() -> None:
    assert summarize_events([])["defensive_summary"]["team_1"]["desarmes"] == 0
