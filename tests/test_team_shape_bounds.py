"""Team shape metrics must ignore players projected outside the pitch (UX task U1)."""

from __future__ import annotations

from pitchvision.export import TrackRecord
from pitchvision.sports.metrics import compute_shape_and_zones


def _p(frame: int, tid: int, x: float, y: float, team: int = 0) -> TrackRecord:
    return TrackRecord(
        segment_id=0, frame_id=frame, timestamp_s=frame / 25.0, track_id=tid, role="player",
        team_id=team, confidence=0.9, is_interpolated=False,
        x1=0.0, y1=0.0, x2=1.0, y2=1.0, x_2d=x, y_2d=y,
        homography_valid=True, in_bounds=True,
    )


def test_outlier_outside_pitch_does_not_stretch_the_block() -> None:
    records = [
        _p(0, 1, 40.0, 30.0), _p(0, 2, 50.0, 40.0), _p(0, 3, 45.0, 35.0),
        _p(0, 4, 900.0, 900.0),  # projected far outside: must be ignored
    ]
    team0 = compute_shape_and_zones(records)["team_0"]
    assert team0["avg_length_m"] <= 105.0
    assert team0["avg_width_m"] <= 68.0
    assert team0["avg_compactness_area_m2"] <= 105.0 * 68.0


def test_on_pitch_shape_is_unchanged() -> None:
    records = [_p(0, 1, 40.0, 30.0), _p(0, 2, 50.0, 40.0)]
    team0 = compute_shape_and_zones(records)["team_0"]
    assert team0["avg_length_m"] == 10.0
    assert team0["avg_width_m"] == 10.0
