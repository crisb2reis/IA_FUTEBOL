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


def test_interpolate_ball_tracks_blocks_gap_above_max_gap() -> None:
    # Arrange: 4 missing frames > max_gap=2
    frames = [
        [TrackedEntity(track_id=-1, role="ball", xyxy=(100.0, 100.0, 110.0, 110.0), confidence=0.8)],
        [],
        [],
        [],
        [],
        [TrackedEntity(track_id=-1, role="ball", xyxy=(120.0, 100.0, 130.0, 110.0), confidence=0.8)],
    ]

    # Act
    out = interpolate_ball_tracks(frames, max_gap=2)

    # Assert
    assert all(len(out[i]) == 0 for i in range(1, 5))


def test_interpolate_ball_tracks_blocks_speed_and_total_dist_limits() -> None:
    # Arrange: ball jumps 400 px across a 1-frame gap (200 px/frame)
    frames_speed = [
        [TrackedEntity(track_id=-1, role="ball", xyxy=(100.0, 100.0, 110.0, 110.0), confidence=0.8)],
        [],
        [TrackedEntity(track_id=-1, role="ball", xyxy=(500.0, 100.0, 510.0, 110.0), confidence=0.8)],
    ]
    # Ball moves 60 px/frame (allowed by speed), but total dist 180 px > max_total_dist_px=150
    frames_total = [
        [TrackedEntity(track_id=-1, role="ball", xyxy=(100.0, 100.0, 110.0, 110.0), confidence=0.8)],
        [],
        [],
        [TrackedEntity(track_id=-1, role="ball", xyxy=(280.0, 100.0, 290.0, 110.0), confidence=0.8)],
    ]

    # Act
    out_speed = interpolate_ball_tracks(frames_speed, max_gap=4, max_jump_px_per_frame=95.0)
    out_total = interpolate_ball_tracks(
        frames_total,
        max_gap=4,
        max_jump_px_per_frame=95.0,
        max_total_dist_px=150.0,
    )

    # Assert
    assert len(out_speed[1]) == 0
    assert len(out_total[1]) == 0
    assert len(out_total[2]) == 0


def test_ball_filtering_and_interpolation_do_not_cross_segment_boundaries() -> None:
    # Arrange: frame 0 in segment 0, frames 1-2 in segment 1
    ball_seg0 = TrackedEntity(
        track_id=-1, role="ball", xyxy=(100.0, 100.0, 110.0, 110.0), confidence=0.3
    )
    ball_seg1 = TrackedEntity(
        track_id=-1, role="ball", xyxy=(108.0, 100.0, 118.0, 110.0), confidence=0.8
    )
    frames = [[ball_seg0], [], [ball_seg1]]
    segment_ids = [0, 1, 1]

    # Act
    interpolated = interpolate_ball_tracks(
        frames,
        max_gap=4,
        max_jump_px_per_frame=95.0,
        segment_ids=segment_ids,
    )
    filtered = filter_ball_outliers(
        [[ball_seg0], [ball_seg1]],
        max_jump_px_per_frame=95.0,
        isolated_min_conf=0.45,
        segment_ids=[0, 1],
    )

    # Assert: no interpolation across segments; seg0 low-conf ball has no same-segment neighbor
    assert len(interpolated[1]) == 0
    assert len(filtered[0]) == 0
    assert len(filtered[1]) == 1
