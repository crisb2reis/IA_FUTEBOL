"""Tests for physical load by speed band and by marked situation (T3)."""

from __future__ import annotations

import pytest

from pitchvision.config import AnalyticsConfig
from pitchvision.export import TrackRecord
from pitchvision.sports.load import classify_speed_band, compute_load_by_situation

EDGES = (2.0, 4.0, 5.5, 7.0)


def test_speed_band_boundaries() -> None:
    assert classify_speed_band(1.0, EDGES) == "walk"
    assert classify_speed_band(2.0, EDGES) == "jog"      # lower edge belongs to the next band
    assert classify_speed_band(4.5, EDGES) == "run"
    assert classify_speed_band(6.0, EDGES) == "high_intensity"
    assert classify_speed_band(8.0, EDGES) == "sprint"


def _player(frame_id: int, t: float, x: float, tid: int = 7, team: int = 0) -> TrackRecord:
    return TrackRecord(
        segment_id=0, frame_id=frame_id, timestamp_s=t, track_id=tid, role="player",
        team_id=team, confidence=0.9, is_interpolated=False,
        x1=0.0, y1=0.0, x2=1.0, y2=1.0, x_2d=x, y_2d=34.0,
        homography_valid=True, in_bounds=True,
    )


def _two_phase_records() -> list[TrackRecord]:
    # Seconds 0..5: walk 1 m/s (x grows by 1 m per second)
    # Seconds 5..10: sprint 6 m/s (x grows by 6 m per second)
    recs = []
    for i in range(11):
        x = float(i) if i <= 5 else 5.0 + 6.0 * (i - 5)
        recs.append(_player(i, float(i), x))
    return recs


def test_match_total_splits_distance_by_band() -> None:
    result = compute_load_by_situation(_two_phase_records(), config=AnalyticsConfig())

    match = result["situations"][0]
    assert match["label"] == "match"
    player = match["players"][0]
    assert player["track_id"] == 7
    assert player["distance_by_band_m"]["walk"] == pytest.approx(5.0)
    assert player["distance_by_band_m"]["high_intensity"] == pytest.approx(30.0)
    assert player["total_distance_m"] == pytest.approx(35.0)


def test_marked_situation_only_counts_its_time_window() -> None:
    situations = [{"label": "transicao", "segment_id": 0, "start_s": 5.0, "end_s": 10.0}]
    result = compute_load_by_situation(_two_phase_records(), situations=situations, config=AnalyticsConfig())

    situation = result["situations"][0]
    assert situation["label"] == "transicao"
    player = situation["players"][0]
    assert player["distance_by_band_m"]["walk"] == pytest.approx(0.0)
    assert player["distance_by_band_m"]["high_intensity"] == pytest.approx(30.0)


def test_time_by_band_is_reported_in_seconds() -> None:
    situations = [{"label": "transicao", "segment_id": 0, "start_s": 5.0, "end_s": 10.0}]
    result = compute_load_by_situation(_two_phase_records(), situations=situations, config=AnalyticsConfig())

    times = result["situations"][0]["players"][0]["time_by_band_s"]
    assert times["high_intensity"] == pytest.approx(5.0)
    assert times["walk"] == pytest.approx(0.0)


def test_invalid_situation_window_is_rejected() -> None:
    bad = [{"label": "erro", "segment_id": 0, "start_s": 10.0, "end_s": 5.0}]
    with pytest.raises(ValueError):
        compute_load_by_situation(_two_phase_records(), situations=bad)


def test_empty_input_returns_empty_players() -> None:
    result = compute_load_by_situation([], config=AnalyticsConfig())
    assert result["situations"][0]["players"] == []


def test_load_applies_the_same_acceleration_rule_as_physical_metrics() -> None:
    # Speed 2 m/s for 3 steps, then a 6 m/s step (40 m/s^2 against 2 m/s, discarded), then 6 m/s.
    # Load must exclude the same step as compute_physical_metrics: 1.2 m in total.
    from pitchvision.sports.metrics import compute_physical_metrics

    xs = [0.0, 0.2, 0.4, 0.6, 1.2, 1.8]
    recs = [_player(i, 0.1 * i, x) for i, x in enumerate(xs)]
    load = compute_load_by_situation(recs, config=AnalyticsConfig())
    physical = compute_physical_metrics(recs, config=AnalyticsConfig())

    assert load["situations"][0]["players"][0]["total_distance_m"] == pytest.approx(1.2, abs=0.01)
    assert load["situations"][0]["players"][0]["total_distance_m"] == pytest.approx(
        physical["total_distance_m"], abs=0.01
    )
