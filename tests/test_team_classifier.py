"""Tests for CIELAB jersey color extraction and K-Means team separation."""

import numpy as np

from pitchvision.config import TeamsConfig
from pitchvision.teams.classifier import (
    TeamClassifier,
    extract_torso_lab_color,
    smooth_track_teams,
)


def _make_player_frame(jersey_bgr: tuple[int, int, int]) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Render a synthetic player box on a green grass background."""
    frame = np.full((200, 200, 3), (40, 145, 45), dtype=np.uint8)
    # Player bbox (50, 30, 130, 170) -> torso fills center with jersey color
    frame[50:120, 65:115] = jersey_bgr
    return frame, (50.0, 30.0, 130.0, 170.0)


def test_team_classifier_separates_red_and_blue_jerseys() -> None:
    # Arrange
    cfg = TeamsConfig(min_samples_for_fit=6)
    classifier = TeamClassifier(cfg)

    red_frame, red_box = _make_player_frame((30, 30, 220))
    blue_frame, blue_box = _make_player_frame((220, 80, 30))

    lab_samples = []
    bgr_samples = []
    for _ in range(5):
        feat_r = extract_torso_lab_color(red_frame, red_box, cfg)
        feat_b = extract_torso_lab_color(blue_frame, blue_box, cfg)
        assert feat_r is not None and feat_b is not None
        lab_samples.extend([feat_r[0], feat_b[0]])
        bgr_samples.extend([feat_r[1], feat_b[1]])

    # Act
    fitted = classifier.fit(lab_samples, bgr_samples)
    pred_red = classifier.predict_one(lab_samples[0])
    pred_blue = classifier.predict_one(lab_samples[1])

    # Assert
    assert fitted is True
    assert pred_red in (0, 1)
    assert pred_blue in (0, 1)
    assert pred_red != pred_blue
    assert len(classifier.team_colors_bgr) == 2


def test_smooth_track_teams_uses_majority_vote() -> None:
    # Arrange
    votes = [(7, 0), (7, 0), (7, 1), (7, 0), (12, 1), (12, 1)]

    # Act
    resolved = smooth_track_teams(votes)

    # Assert
    assert resolved[7] == 0
    assert resolved[12] == 1


def test_team_classifier_flags_distant_outlier_as_minus_one() -> None:
    # Arrange
    cfg = TeamsConfig(min_samples_for_fit=6, max_centroid_distance_lab=35.0)
    classifier = TeamClassifier(cfg)

    red_frame, red_box = _make_player_frame((30, 30, 220))
    blue_frame, blue_box = _make_player_frame((220, 80, 30))
    black_frame, black_box = _make_player_frame((15, 15, 15))

    lab_samples = []
    bgr_samples = []
    for _ in range(4):
        feat_r = extract_torso_lab_color(red_frame, red_box, cfg)
        feat_b = extract_torso_lab_color(blue_frame, blue_box, cfg)
        assert feat_r is not None and feat_b is not None
        lab_samples.extend([feat_r[0], feat_b[0]])
        bgr_samples.extend([feat_r[1], feat_b[1]])

    feat_ref = extract_torso_lab_color(black_frame, black_box, cfg)
    assert feat_ref is not None

    # Act
    assert classifier.fit(lab_samples, bgr_samples) is True
    pred_ref = classifier.predict_one(feat_ref[0])

    # Assert
    assert pred_ref == -1
