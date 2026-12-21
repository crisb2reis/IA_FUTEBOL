"""Tests for configurable team ring colours on the annotated video (T8)."""

from __future__ import annotations

import numpy as np

from pitchvision.config import ExportConfig, TeamColorsConfig
from pitchvision.export import TrackRecord
from pitchvision.export.visualizer import render_annotated_frame
from pitchvision.sports.football import DEFAULT_TEAM_COLORS_BGR, FootballPitchSpec


def _player(tid: int, team: int, x1: float) -> TrackRecord:
    return TrackRecord(
        segment_id=0, frame_id=0, timestamp_s=0.0, track_id=tid, role="player",
        team_id=team, confidence=0.9, is_interpolated=False,
        x1=x1, y1=100.0, x2=x1 + 40.0, y2=200.0, x_2d=None, y_2d=None,
        homography_valid=False, in_bounds=False,
    )


def _count_color(img: np.ndarray, bgr: tuple[int, int, int]) -> int:
    return int(np.all(img == np.array(bgr, dtype=np.uint8), axis=-1).sum())


def _render(records: list[TrackRecord], cfg: ExportConfig) -> np.ndarray:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    return render_annotated_frame(
        frame_bgr=frame, records=records, surface=FootballPitchSpec(),
        export_cfg=cfg, team_colors_bgr=None, segment_id=0, homography_valid=False,
    )


def test_configured_team_colour_is_used_for_its_ring() -> None:
    cfg = ExportConfig(team_colors=TeamColorsConfig(team_0_bgr=(10, 200, 10)))
    img = _render([_player(1, team=0, x1=50.0)], cfg)

    assert _count_color(img, (10, 200, 10)) > 0
    assert _count_color(img, DEFAULT_TEAM_COLORS_BGR[0]) == 0


def test_default_colour_is_kept_when_not_configured() -> None:
    img = _render([_player(1, team=1, x1=50.0)], ExportConfig())
    assert _count_color(img, DEFAULT_TEAM_COLORS_BGR[1]) > 0


def test_unassigned_player_gets_no_coloured_ring() -> None:
    # Team -1 means the team is unknown: no ring colour, neither default nor arbitrary
    img = _render([_player(9, team=-1, x1=50.0)], ExportConfig())

    for bgr in (DEFAULT_TEAM_COLORS_BGR[0], DEFAULT_TEAM_COLORS_BGR[1], DEFAULT_TEAM_COLORS_BGR[-1]):
        assert _count_color(img, bgr) == 0
