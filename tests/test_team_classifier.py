"""Tests for CIELAB jersey color extraction and K-Means team separation."""

import numpy as np

from pitchvision.config import TeamsConfig
from pitchvision.teams import (
    NullJerseyNumberRecognizer,
    TeamClassifier,
    extract_torso_lab_color,
    filter_torso_lab_pixels,
    smooth_track_teams,
    smooth_track_teams_by_segment,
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


def test_filter_torso_lab_pixels_removes_shadows_and_glare() -> None:
    cfg = TeamsConfig(min_torso_pixels=4, shadow_l_min=25, glare_l_max=235, glare_chroma_max=10.0)
    clean_red = np.tile(np.array([[130, 190, 160]], dtype=np.uint8), (6, 1))
    shadows = np.tile(np.array([[5, 128, 128]], dtype=np.uint8), (4, 1))
    glare = np.tile(np.array([[250, 128, 128]], dtype=np.uint8), (4, 1))
    pixels = np.vstack([clean_red, shadows, glare])

    filtered = filter_torso_lab_pixels(pixels, cfg)
    assert len(filtered) == 6
    assert int(np.median(filtered[:, 0])) == 130


def test_fit_excludes_goalkeeper_and_referee_from_outfield_centroids() -> None:
    cfg = TeamsConfig(min_samples_for_fit=6, exclude_non_outfield_from_fit=True, max_centroid_distance_lab=35.0)
    classifier = TeamClassifier(cfg)

    red = np.array([120.0, 195.0, 165.0], dtype=np.float32)
    blue = np.array([115.0, 120.0, 75.0], dtype=np.float32)
    neon_gk = np.array([210.0, 80.0, 210.0], dtype=np.float32)
    black_ref = np.array([30.0, 128.0, 128.0], dtype=np.float32)

    labs = [red, blue] * 4 + [neon_gk] * 4 + [black_ref] * 4
    roles = ["player", "player"] * 4 + ["goalkeeper"] * 4 + ["referee"] * 4

    assert classifier.fit(labs, roles=roles) is True
    assert classifier.predict_one(red) != classifier.predict_one(blue)
    assert classifier.predict_one(neon_gk, role="goalkeeper") == -1
    assert classifier.predict_one(black_ref, role="referee") == -1


def test_smooth_track_teams_by_segment_isolates_same_track_id() -> None:
    preds = [
        (0, 1, 0), (0, 1, 0), (0, 1, 1),
        (1, 1, 1), (1, 1, 1),
    ]
    resolved = smooth_track_teams_by_segment(preds)
    assert resolved[(0, 1)] == 0
    assert resolved[(1, 1)] == 1

    rec = NullJerseyNumberRecognizer()
    out = rec.predict(np.zeros((20, 20, 3), dtype=np.uint8), (0.0, 0.0, 10.0, 10.0))
    assert out.number is None
    assert out.source == "disabled"
