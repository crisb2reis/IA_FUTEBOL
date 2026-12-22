"""Tests for the occupancy heatmap (M3)."""

from __future__ import annotations

from pitchvision.export import TrackRecord
from pitchvision.sports.heatmap import HEATMAP_CELL_M, compute_heatmap


def _rec(frame_id: int, x: float, y: float, tid: int = 1, team: int = 0, valid: bool = True, role: str = "player") -> TrackRecord:
    return TrackRecord(
        segment_id=0, frame_id=frame_id, timestamp_s=frame_id / 25.0, track_id=tid, role=role,
        team_id=team, confidence=0.9, is_interpolated=False,
        x1=0.0, y1=0.0, x2=1.0, y2=1.0, x_2d=x, y_2d=y,
        homography_valid=valid, in_bounds=True,
    )


def test_no_projected_players_reports_no_data() -> None:
    result = compute_heatmap([_rec(0, 10.0, 10.0, valid=False)])
    assert result["status"] == "sem dados"
    assert result["players"] == []
    assert result["teams"] == {"team_0": None, "team_1": None}


def test_grid_shape_and_cell_counts() -> None:
    records = [
        _rec(0, 2.0, 2.0),      # cell row 0, col 0
        _rec(1, 2.5, 2.5),      # same cell
        _rec(2, 52.5, 34.0),    # centre: row 6, col 10
    ]
    result = compute_heatmap(records)
    assert result["status"] == "ok"
    assert result["cell_m"] == HEATMAP_CELL_M
    ny, nx = result["grid_shape"]
    assert (ny, nx) == (14, 21)
    grid = result["teams"]["team_0"]
    assert len(grid) == ny and len(grid[0]) == nx
    assert grid[0][0] == 2
    assert grid[6][10] == 1
    assert sum(sum(row) for row in grid) == 3


def test_team_total_equals_sum_of_players() -> None:
    records = [
        _rec(0, 10.0, 10.0, tid=1, team=0),
        _rec(1, 20.0, 30.0, tid=2, team=0),
        _rec(0, 80.0, 50.0, tid=3, team=1),
    ]
    result = compute_heatmap(records)
    team0 = result["teams"]["team_0"]
    assert sum(sum(r) for r in team0) == 2
    per_player = sum(sum(sum(r) for r in p["grid"]) for p in result["players"] if p["team_id"] == 0)
    assert per_player == 2
    assert result["players"][0]["frames"] >= result["players"][-1]["frames"]


def test_points_outside_pitch_and_goalkeepers_ignored() -> None:
    records = [
        _rec(0, 120.0, 10.0),            # outside the length
        _rec(1, 10.0, -3.0),             # outside the width
        _rec(2, 10.0, 10.0, role="ball"),
        _rec(3, 10.0, 10.0),
    ]
    result = compute_heatmap(records)
    assert sum(sum(r) for r in result["teams"]["team_0"]) == 1
