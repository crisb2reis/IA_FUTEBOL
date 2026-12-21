"""Tests for the weekly per-player summary across matches (T5)."""

from __future__ import annotations

from datetime import date

import pytest

from pitchvision.export.weekly_summary import (
    STATUS_NO_DATA,
    STATUS_WITH_DATA,
    build_weekly_summary,
)


def _summary(players: list[dict], load_players: list[dict] | None = None) -> dict:
    out: dict = {"analytics": {"physical": {"players": players}}}
    if load_players is not None:
        out["analytics"]["load"] = {"situations": [{"label": "match", "players": load_players}]}
    return out


def _match(match_id: str, day: str, summary: dict, names: dict[int, str]) -> dict:
    return {"match_id": match_id, "date": day, "summary": summary, "player_names": names}


def test_same_player_is_summed_across_matches_in_the_week() -> None:
    m1 = _match(
        "m1", "2026-12-14",
        _summary(
            players=[{"track_id": 3, "distance_m": 9000.0, "sprint_count": 10}],
            load_players=[{"track_id": 3, "distance_by_band_m": {"high_intensity": 800.0, "sprint": 200.0}}],
        ),
        {3: "Ana"},
    )
    m2 = _match(
        "m2", "2026-12-18",
        _summary(
            players=[{"track_id": 8, "distance_m": 7000.0, "sprint_count": 4}],
            load_players=[{"track_id": 8, "distance_by_band_m": {"high_intensity": 500.0, "sprint": 0.0}}],
        ),
        {8: "Ana"},
    )
    summary = build_weekly_summary(
        [m1, m2], roster=["Ana"], week_start=date(2026, 12, 14), week_end=date(2026, 12, 20)
    )

    ana = summary["players"][0]
    assert ana["status"] == STATUS_WITH_DATA
    assert ana["matches"] == 2
    assert ana["distance_m"] == pytest.approx(16000.0)
    assert ana["sprint_count"] == 14
    assert ana["high_intensity_m"] == pytest.approx(1500.0)


def test_roster_player_without_matches_is_no_data_not_zero() -> None:
    m1 = _match("m1", "2026-12-15", _summary(players=[{"track_id": 1, "distance_m": 100.0}]), {1: "Ana"})
    summary = build_weekly_summary(
        [m1], roster=["Ana", "Bruno"], week_start=date(2026, 12, 14), week_end=date(2026, 12, 20)
    )

    bruno = next(p for p in summary["players"] if p["player"] == "Bruno")
    assert bruno["status"] == STATUS_NO_DATA
    assert bruno["distance_m"] is None
    assert bruno["matches"] == 0


def test_matches_outside_the_period_are_ignored() -> None:
    old = _match("old", "2026-12-01", _summary(players=[{"track_id": 1, "distance_m": 999.0}]), {1: "Ana"})
    summary = build_weekly_summary(
        [old], roster=["Ana"], week_start=date(2026, 12, 14), week_end=date(2026, 12, 20)
    )
    assert summary["matches_in_period"] == 0
    assert summary["players"][0]["status"] == STATUS_NO_DATA


def test_unnamed_tracks_are_reported_as_unidentified() -> None:
    m1 = _match(
        "m1", "2026-12-15",
        _summary(players=[{"track_id": 1, "distance_m": 100.0}, {"track_id": 2, "distance_m": 50.0}]),
        {1: "Ana"},
    )
    summary = build_weekly_summary(
        [m1], roster=["Ana"], week_start=date(2026, 12, 14), week_end=date(2026, 12, 20)
    )
    assert summary["unidentified_tracks"] == 1
    assert summary["players"][0]["distance_m"] == pytest.approx(100.0)


def test_high_intensity_is_unknown_when_load_breakdown_is_missing() -> None:
    m1 = _match("m1", "2026-12-15", _summary(players=[{"track_id": 1, "distance_m": 100.0}]), {1: "Ana"})
    summary = build_weekly_summary(
        [m1], roster=["Ana"], week_start=date(2026, 12, 14), week_end=date(2026, 12, 20)
    )
    assert summary["players"][0]["high_intensity_m"] is None


def test_invalid_period_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_weekly_summary([], roster=["Ana"], week_start=date(2026, 12, 20), week_end=date(2026, 12, 14))
