"""Tests for question-driven report profiles (T4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pitchvision.events.detector import MatchEvent
from pitchvision.export.report_profiles import (
    load_report_profile,
    rows_to_csv,
    run_profile_on_events,
)

PROFILE_PATH = Path(__file__).resolve().parents[1] / "configs" / "report_profiles" / "perdas_terco_final.yaml"


def _ev(event_type: str, actor: int, team: int, x: float) -> MatchEvent:
    return MatchEvent(
        event_id=1, segment_id=0, frame_id=0, timestamp_s=0.0, event_type=event_type,  # type: ignore[arg-type]
        team_id=team, actor_track_id=actor, target_track_id=None,
        position_m={"x": x, "y": 34.0}, confidence=0.8,
    )


def test_example_profile_loads_and_is_valid() -> None:
    profile = load_report_profile(PROFILE_PATH)
    assert profile.team_id == 0
    assert profile.metrics == ["turnovers", "recoveries"]
    assert profile.region is not None and profile.region.min_x_m == 70.0


def test_unknown_metric_fails_with_clear_message(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "name: x\nquestion: y\nmetrics:\n  - metrica_inexistente\n", encoding="utf-8"
    )
    with pytest.raises(ValueError) as exc:
        load_report_profile(bad)
    message = str(exc.value)
    assert "metrica_inexistente" in message
    assert "Available:" in message


def test_region_and_team_filters_apply_to_counts() -> None:
    profile = load_report_profile(PROFILE_PATH)
    events = [
        _ev("turnover", actor=5, team=0, x=80.0),   # counted: team A, in final third
        _ev("turnover", actor=5, team=0, x=40.0),   # outside region
        _ev("turnover", actor=9, team=1, x=80.0),   # other team
        _ev("recovery", actor=6, team=0, x=75.0),   # counted
    ]
    rows = run_profile_on_events(events, profile)

    assert rows == [
        {"track_id": 5, "team_id": 0, "turnovers": 1, "recoveries": 0},
        {"track_id": 6, "team_id": 0, "turnovers": 0, "recoveries": 1},
    ]


def test_rows_are_written_as_csv_with_profile_columns(tmp_path: Path) -> None:
    profile = load_report_profile(PROFILE_PATH)
    rows = run_profile_on_events([_ev("turnover", actor=5, team=0, x=80.0)], profile)
    out = rows_to_csv(rows, profile, tmp_path / "perfil.csv")

    header = out.read_text(encoding="utf-8").splitlines()[0]
    assert header == "track_id,team_id,turnovers,recoveries"
