"""Calibration coverage: share of processed frames with a valid homography, total and per segment."""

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


def test_coverage_total_and_per_segment_with_processed_counts() -> None:
    # Segment 0: frames 0..3 processed, valid on 0 and 1 -> 50%
    # Segment 1: frames 10..11 processed, valid on both -> 100%
    recs = [_rec(0, f, valid=f < 2) for f in range(4)]
    recs += [_rec(1, f, valid=True) for f in (10, 11)]

    summary = compute_summary_metrics(
        records=recs,
        total_segments=2,
        wide_segments=2,
        processed_frames=6,
        min_track_frames=1,
        frames_per_segment={0: 4, 1: 2},
    )

    cov = summary["calibration_coverage"]
    assert cov["total"] == {
        "frames_processed": 6,
        "valid_frames": 4,
        "coverage": 0.6667,
        "status": "ok",
    }
    assert cov["segments"] == [
        {"segment_id": 0, "frames_processed": 4, "valid_frames": 2, "coverage": 0.5, "status": "ok"},
        {"segment_id": 1, "frames_processed": 2, "valid_frames": 2, "coverage": 1.0, "status": "ok"},
    ]
    assert cov["warn_threshold"] == 0.5
    assert cov["low"] is False


def test_frames_without_detections_count_in_denominator() -> None:
    # Segment 0 processed 10 frames, but only frames 0..1 wrote rows (both valid).
    # Frames 2..9 had no detected entity: they must reduce coverage to 20%, not 100%.
    recs = [_rec(0, f, valid=True) for f in range(2)]

    without_counts = compute_summary_metrics(
        records=recs, total_segments=1, wide_segments=1, processed_frames=10, min_track_frames=1
    )
    assert without_counts["calibration_coverage"]["total"]["coverage"] is None

    with_counts = compute_summary_metrics(
        records=recs,
        total_segments=1,
        wide_segments=1,
        processed_frames=10,
        min_track_frames=1,
        frames_per_segment={0: 10},
    )
    cov = with_counts["calibration_coverage"]
    assert cov["total"]["frames_processed"] == 10
    assert cov["total"]["valid_frames"] == 2
    assert cov["total"]["coverage"] == 0.2
    assert cov["segments"][0]["coverage"] == 0.2


def test_segment_without_any_rows_is_zero_when_counted() -> None:
    # Segment 1 was processed (5 frames) but no entity was ever detected there.
    recs = [_rec(0, 0, valid=True)]
    summary = compute_summary_metrics(
        records=recs,
        total_segments=2,
        wide_segments=2,
        processed_frames=6,
        min_track_frames=1,
        frames_per_segment={0: 1, 1: 5},
    )
    cov = summary["calibration_coverage"]
    assert cov["segments"][1] == {
        "segment_id": 1,
        "frames_processed": 5,
        "valid_frames": 0,
        "coverage": 0.0,
        "status": "ok",
    }
    assert cov["total"]["coverage"] == round(1 / 6, 4)


def test_missing_counts_report_sem_dados_not_inflated_coverage() -> None:
    recs = [_rec(0, f, valid=True) for f in range(3)]
    summary = compute_summary_metrics(
        records=recs, total_segments=1, wide_segments=1, processed_frames=3, min_track_frames=1
    )
    cov = summary["calibration_coverage"]
    assert cov["total"]["coverage"] is None
    assert cov["total"]["frames_processed"] is None
    assert cov["total"]["status"] == "sem dados"
    assert cov["segments"][0]["coverage"] is None
    assert cov["segments"][0]["status"] == "sem dados"
    assert cov["low"] is False


def test_low_coverage_is_flagged_with_configured_threshold() -> None:
    recs = [_rec(0, f, valid=f == 0) for f in range(4)]  # 1 of 4 processed frames valid = 25%

    default = compute_summary_metrics(
        records=recs,
        total_segments=1,
        wide_segments=1,
        processed_frames=4,
        min_track_frames=1,
        frames_per_segment={0: 4},
    )
    assert default["calibration_coverage"]["low"] is True

    relaxed = compute_summary_metrics(
        records=recs,
        total_segments=1,
        wide_segments=1,
        processed_frames=4,
        min_track_frames=1,
        calibration_warn_threshold=0.2,
        frames_per_segment={0: 4},
    )
    assert relaxed["calibration_coverage"]["low"] is False
    assert relaxed["calibration_coverage"]["warn_threshold"] == 0.2


def test_low_flag_is_false_when_coverage_unknown() -> None:
    recs = [_rec(0, 0, valid=False)]
    summary = compute_summary_metrics(
        records=recs,
        total_segments=1,
        wide_segments=1,
        processed_frames=1,
        min_track_frames=1,
        calibration_warn_threshold=0.9,
    )
    assert summary["calibration_coverage"]["low"] is False


def test_no_data_reports_none_not_zero() -> None:
    summary = compute_summary_metrics(
        records=[], total_segments=0, wide_segments=0, processed_frames=0
    )
    cov = summary["calibration_coverage"]
    assert cov["total"]["coverage"] is None
    assert cov["total"]["frames_processed"] is None
    assert cov["total"]["status"] == "sem dados"
    assert cov["segments"] == []
    assert cov["low"] is False


def test_no_records_with_counts_is_still_sem_dados() -> None:
    summary = compute_summary_metrics(
        records=[],
        total_segments=1,
        wide_segments=1,
        processed_frames=0,
        frames_per_segment={},
    )
    cov = summary["calibration_coverage"]
    assert cov["total"]["coverage"] is None
    assert cov["total"]["status"] == "sem dados"
