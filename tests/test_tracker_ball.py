"""Tests for ball outlier filtering and short-gap interpolation."""

from pitchvision.tracking.tracker import (
    TrackedEntity,
    filter_ball_outliers,
    interpolate_ball_tracks,
)


def test_filter_ball_outliers_drops_isolated_far_spike() -> None:
    # Arrange: ball moves smoothly around x=200..230, with an isolated low-conf jump to x=900
    frames = [
        [TrackedEntity(track_id=-1, role="ball", xyxy=(195.0, 200.0, 205.0, 210.0), confidence=0.6)],
        [TrackedEntity(track_id=-1, role="ball", xyxy=(205.0, 200.0, 215.0, 210.0), confidence=0.6)],
        [TrackedEntity(track_id=-1, role="ball", xyxy=(895.0, 650.0, 905.0, 660.0), confidence=0.2)],
        [TrackedEntity(track_id=-1, role="ball", xyxy=(225.0, 200.0, 235.0, 210.0), confidence=0.6)],
    ]

    # Act
    filtered = filter_ball_outliers(frames, max_jump_px_per_frame=80.0, isolated_min_conf=0.45)

    # Assert
    assert len(filtered[2]) == 0
    assert len(filtered[0]) == 1
    assert len(filtered[3]) == 1


def test_interpolate_ball_tracks_fills_short_gap() -> None:
    # Arrange
    frames = [
        [TrackedEntity(track_id=-1, role="ball", xyxy=(100.0, 100.0, 110.0, 110.0), confidence=0.8)],
        [],
        [TrackedEntity(track_id=-1, role="ball", xyxy=(120.0, 100.0, 130.0, 110.0), confidence=0.8)],
    ]

    # Act
    out = interpolate_ball_tracks(frames, max_gap=4)

    # Assert
    assert len(out[1]) == 1
    assert out[1][0].is_interpolated is True
    assert abs(out[1][0].xyxy[0] - 110.0) < 1e-3
