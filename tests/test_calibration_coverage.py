"""Calibration coverage: share of frames with a valid homography, total and per segment."""

from __future__ import annotations

from pitchvision.export import TrackRecord, compute_summary_metrics


def _rec(segment_id: int, frame_id: int, valid: bool) -> TrackRecord:
    return TrackRecord(
        segment_id=segment_id,
        frame_id=frame_id,
        timestamp_s=frame_id / 25.0,
        track_id=1,
        role="player",
        team_id=0,
        confidence=0.9,
        is_interpolated=False,
        x1=10.0,
        y1=10.0,
        x2=30.0,
        y2=50.0,
        x_2d=10.0 if valid else None,
        y_2d=20.0 if valid else None,
        homography_valid=valid,
        in_bounds=valid,
    )


def test_coverage_total_and_per_segment() -> None:
    # Segment 0: frames 0..3, valid on 0 and 1 -> 50%
    # Segment 1: frames 10..11, valid on both -> 100%
    recs = [_rec(0, f, valid=f < 2) for f in range(4)]
    recs += [_rec(1, f, valid=True) for f in (10, 11)]

    summary = compute_summary_metrics(
        records=recs,
        total_segments=2,
        wide_segments=2,
        processed_frames=6,
        min_track_frames=1,
    )

    cov = summary["calibration_coverage"]
    assert cov["total"] == {"frames": 6, "valid_frames": 4, "coverage": 0.6667}
    assert cov["segments"] == [
        {"segment_id": 0, "frames": 4, "valid_frames": 2, "coverage": 0.5},
        {"segment_id": 1, "frames": 2, "valid_frames": 2, "coverage": 1.0},
    ]
    assert cov["warn_threshold"] == 0.5
    assert cov["low"] is False


def test_low_coverage_is_flagged_with_configured_threshold() -> None:
    recs = [_rec(0, f, valid=f == 0) for f in range(4)]  # 25% valid

    default = compute_summary_metrics(
        records=recs, total_segments=1, wide_segments=1, processed_frames=4, min_track_frames=1
    )
    assert default["calibration_coverage"]["low"] is True

    relaxed = compute_summary_metrics(
        records=recs,
        total_segments=1,
        wide_segments=1,
        processed_frames=4,
        min_track_frames=1,
        calibration_warn_threshold=0.2,
    )
    assert relaxed["calibration_coverage"]["low"] is False
    assert relaxed["calibration_coverage"]["warn_threshold"] == 0.2


def test_no_data_reports_none_not_zero() -> None:
    summary = compute_summary_metrics(
        records=[], total_segments=0, wide_segments=0, processed_frames=0
    )
    cov = summary["calibration_coverage"]
    assert cov["total"]["coverage"] is None
    assert cov["total"]["frames"] == 0
    assert cov["segments"] == []
    assert cov["low"] is False
