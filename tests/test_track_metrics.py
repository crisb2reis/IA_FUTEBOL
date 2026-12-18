"""Tests for track stitching, multi-segment uniqueness, and player count metrics."""

from __future__ import annotations

import numpy as np

from pitchvision.config import TrackingConfig
from pitchvision.export import TrackRecord, compute_summary_metrics
from pitchvision.tracking import SegmentTracker, TrackedEntity, stitch_player_tracks
from pitchvision.tracking.detector import FrameDetections


def _make_record(
    segment_id: int,
    frame_id: int,
    track_id: int,
    team_id: int = 0,
) -> TrackRecord:
    return TrackRecord(
        segment_id=segment_id,
        frame_id=frame_id,
        timestamp_s=frame_id * 0.04,
        track_id=track_id,
        role="player",
        team_id=team_id,
        confidence=0.9,
        is_interpolated=False,
        x1=10.0,
        y1=20.0,
        x2=40.0,
        y2=90.0,
        x_2d=None,
        y_2d=None,
        homography_valid=False,
        in_bounds=False,
    )


def test_compute_summary_metrics_filters_short_tracks_and_avoids_segment_collisions() -> None:
    records: list[TrackRecord] = []
    # Segment 0: track 1 (15 frames, team 0), track 2 (15 frames, team 1), track 3 (3 frames noise)
    for f in range(15):
        records.append(_make_record(0, f, 1, team_id=0))
        records.append(_make_record(0, f, 2, team_id=1))
    for f in range(3):
        records.append(_make_record(0, f, 3, team_id=0))

    # Segment 1: also uses track_id=1 (same numeric ID, different segment!) for 15 frames
    for f in range(20, 35):
        records.append(_make_record(1, f, 1, team_id=1))

    summary = compute_summary_metrics(
        records=records,
        total_segments=2,
        wide_segments=2,
        processed_frames=30,
        min_track_frames=10,
    )

    assert summary["raw_player_tracks"] == 4
    assert summary["unique_player_tracks"] == 3
    assert summary["team_0_tracks"] == 1
    assert summary["team_1_tracks"] == 2
    assert summary["median_players_per_frame"] == 1.5
    assert summary["max_players_per_frame"] == 3


def test_stitch_player_tracks_merges_compatible_fragment_and_respects_jersey_color() -> None:
    # Track 1 appears in frames 0..4 moving right; disappears for 4 frames; Track 2 continues in 9..13.
    # Track 3 appears in 9..13 nearby too, but has opposite team LAB color.
    frame_indices = list(range(14))
    frames_entities: list[list[TrackedEntity]] = [[] for _ in frame_indices]
    torso_features: dict[tuple[int, int], np.ndarray] = {}

    red_lab = np.array([50.0, 175.0, 155.0], dtype=np.float32)
    blue_lab = np.array([45.0, 125.0, 95.0], dtype=np.float32)

    for f in range(5):
        x = 100.0 + f * 6.0
        frames_entities[f].append(
            TrackedEntity(track_id=1, role="player", xyxy=(x, 100.0, x + 30.0, 190.0), confidence=0.9)
        )
        torso_features[(f, 1)] = red_lab

    for f in range(9, 14):
        x_match = 100.0 + f * 6.0
        frames_entities[f].append(
            TrackedEntity(
                track_id=2,
                role="player",
                xyxy=(x_match, 100.0, x_match + 30.0, 190.0),
                confidence=0.9,
            )
        )
        torso_features[(f, 2)] = red_lab

        # Wrong jersey color very close by
        frames_entities[f].append(
            TrackedEntity(
                track_id=3,
                role="player",
                xyxy=(x_match + 4.0, 102.0, x_match + 34.0, 192.0),
                confidence=0.9,
            )
        )
        torso_features[(f, 3)] = blue_lab

    remap = stitch_player_tracks(
        frames_entities,
        frame_indices,
        torso_features=torso_features,
        max_gap_frames=10,
        max_dist_px=80.0,
        max_lab_dist=25.0,
    )

    assert remap == {2: 1}
    assert frames_entities[10][0].track_id == 1
    assert frames_entities[10][1].track_id == 3
    assert (10, 1) in torso_features


def test_segment_tracker_botsort_applies_id_offset() -> None:
    cfg = TrackingConfig(tracker_type="botsort", gmc_method="sparseOptFlow")
    tracker = SegmentTracker(fps=25.0, config=cfg, id_offset=100)
    frame = np.full((180, 320, 3), 80, dtype=np.uint8)
    det = FrameDetections(
        xyxy=np.array([[40.0, 40.0, 70.0, 110.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0], dtype=np.int32),
        roles=["player"],
    )
    ents = tracker.update(det, frame_bgr=frame)
    assert len(ents) == 1
    assert ents[0].track_id >= 101


def test_segment_tracker_bytetrack_preserves_roles_and_isolates_segments() -> None:
    # Arrange
    cfg = TrackingConfig(tracker_type="bytetrack", with_reid=False)
    frame = np.full((180, 320, 3), 80, dtype=np.uint8)
    det = FrameDetections(
        xyxy=np.array(
            [
                [40.0, 40.0, 70.0, 110.0],
                [120.0, 40.0, 150.0, 110.0],
                [200.0, 40.0, 230.0, 110.0],
                [160.0, 90.0, 170.0, 100.0],
            ],
            dtype=np.float32,
        ),
        confidence=np.array([0.9, 0.88, 0.85, 0.75], dtype=np.float32),
        class_id=np.array([0, 1, 2, 3], dtype=np.int32),
        roles=["player", "goalkeeper", "referee", "ball"],
    )

    # Act: simulate two separate camera segments with offset IDs
    seg0_tracker = SegmentTracker(fps=25.0, config=cfg, id_offset=0)
    seg0_ents = seg0_tracker.update(det, frame_bgr=frame)
    max_seg0_id = max(e.track_id for e in seg0_ents if e.role != "ball")

    seg1_tracker = SegmentTracker(fps=25.0, config=cfg, id_offset=max_seg0_id)
    seg1_ents = seg1_tracker.update(det, frame_bgr=frame)

    # Assert: roles preserved, ball kept at track_id=-1, and no ID overlap across segments
    assert {e.role for e in seg0_ents} == {"player", "goalkeeper", "referee", "ball"}
    assert [e.track_id for e in seg0_ents if e.role == "ball"] == [-1]
    assert [e.track_id for e in seg1_ents if e.role == "ball"] == [-1]
    seg0_person_ids = {e.track_id for e in seg0_ents if e.role != "ball"}
    seg1_person_ids = {e.track_id for e in seg1_ents if e.role != "ball"}
    assert seg0_person_ids.isdisjoint(seg1_person_ids)


def test_stitch_player_tracks_does_not_merge_goalkeeper_or_referee_with_player() -> None:
    # Arrange
    frame_indices = list(range(10))
    frames_entities: list[list[TrackedEntity]] = [[] for _ in frame_indices]
    for f in range(4):
        frames_entities[f].append(
            TrackedEntity(track_id=1, role="player", xyxy=(100.0, 100.0, 130.0, 190.0), confidence=0.9)
        )
    for f in range(6, 10):
        frames_entities[f].append(
            TrackedEntity(
                track_id=2, role="goalkeeper", xyxy=(102.0, 100.0, 132.0, 190.0), confidence=0.9
            )
        )
        frames_entities[f].append(
            TrackedEntity(
                track_id=3, role="referee", xyxy=(103.0, 100.0, 133.0, 190.0), confidence=0.9
            )
        )

    # Act
    remap = stitch_player_tracks(
        frames_entities,
        frame_indices,
        max_gap_frames=10,
        max_dist_px=80.0,
        respect_role=True,
    )

    # Assert
    assert remap == {}
