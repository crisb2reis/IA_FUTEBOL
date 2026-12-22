"""Tests for completed/incomplete passes per team (M4)."""

from __future__ import annotations

from pitchvision.events.analytics import compute_pass_summary, summarize_events
from pitchvision.events.detector import MatchEvent


def _ev(i: int, kind: str, team: int) -> MatchEvent:
    return MatchEvent(
        event_id=i, segment_id=0, frame_id=i, timestamp_s=float(i), event_type=kind,  # type: ignore[arg-type]
        team_id=team, actor_track_id=1, target_track_id=None,
        position_m={"x": 50.0, "y": 34.0}, confidence=0.9,
    )


def test_counts_and_accuracy_per_team() -> None:
    events = [
        _ev(0, "pass", 0), _ev(1, "pass", 0), _ev(2, "pass", 0), _ev(3, "pass_incomplete", 0),
        _ev(4, "pass", 1), _ev(5, "pass_incomplete", 1), _ev(6, "pass_incomplete", 1),
        _ev(7, "shot", 0),  # not a pass
    ]
    result = compute_pass_summary(events)
    assert result["team_0"] == {"completed": 3, "incomplete": 1, "total": 4, "accuracy_pct": 75.0}
    assert result["team_1"] == {"completed": 1, "incomplete": 2, "total": 3, "accuracy_pct": 33.3}


def test_team_without_passes_has_no_accuracy() -> None:
    result = compute_pass_summary([_ev(0, "shot", 0)])
    assert result["team_0"] == {"completed": 0, "incomplete": 0, "total": 0, "accuracy_pct": None}
    assert result["team_1"]["accuracy_pct"] is None


def test_summary_bundle_includes_pass_summary() -> None:
    bundle = summarize_events([])
    assert bundle["pass_summary"]["team_0"]["total"] == 0
    assert bundle["pass_summary"]["team_1"]["accuracy_pct"] is None
