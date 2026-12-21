"""Tests for the statistics overlay panel on the annotated video (T2)."""

from __future__ import annotations

import numpy as np

from pitchvision.config import ExportConfig, StatsPanelConfig
from pitchvision.export.stats_panel import MISSING_VALUE, build_panel_rows, draw_stats_panel
from pitchvision.export.visualizer import render_annotated_frame
from pitchvision.sports.football import FootballPitchSpec

STATS = {
    "possession_pct": {"team_0": 46, "team_1": 54},
    "distance_km": {"team_0": 1.3, "team_1": 1.4},
    "final_third_entries": {"team_0": 3, "team_1": 1},
    "shots": {"team_0": 0, "team_1": 2},
}


def test_rows_follow_toggles_and_display_order() -> None:
    cfg = StatsPanelConfig(enabled=True, show_possession=True, show_distance=False,
                           show_final_third_entries=True, show_shots=False)
    labels = [label for label, _ in build_panel_rows(STATS, cfg)]
    assert labels == ["Posse de bola", "Entradas no terco final"]


def test_all_items_off_gives_no_rows() -> None:
    cfg = StatsPanelConfig(enabled=True, show_possession=False, show_distance=False,
                           show_final_third_entries=False, show_shots=False)
    assert build_panel_rows(STATS, cfg) == []


def test_missing_value_is_shown_as_dash_not_zero() -> None:
    cfg = StatsPanelConfig(enabled=True, show_possession=True, show_distance=False,
                           show_final_third_entries=False, show_shots=False)
    rows = build_panel_rows({"possession_pct": {"team_0": None, "team_1": 60}}, cfg)
    assert rows[0][1] == f"{MISSING_VALUE}  |  60%"


def test_draw_panel_changes_only_top_right_region() -> None:
    canvas = np.zeros((360, 640, 3), dtype=np.uint8)
    rows = [("Posse de bola", "46%  |  54%")]
    draw_stats_panel(canvas, rows)

    top_right = canvas[0:80, 400:640]
    bottom_left = canvas[280:360, 0:200]
    assert top_right.any()
    assert not bottom_left.any()


def test_draw_panel_is_skipped_when_frame_is_too_small() -> None:
    canvas = np.zeros((60, 120, 3), dtype=np.uint8)
    draw_stats_panel(canvas, [("Posse de bola", "46%  |  54%")])
    assert not canvas.any()


def test_renderer_draws_panel_only_when_enabled() -> None:
    surface = FootballPitchSpec()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    off = render_annotated_frame(
        frame_bgr=frame, records=[], surface=surface,
        export_cfg=ExportConfig(stats_panel=StatsPanelConfig(enabled=False)),
        stats=STATS,
    )
    on = render_annotated_frame(
        frame_bgr=frame, records=[], surface=surface,
        export_cfg=ExportConfig(stats_panel=StatsPanelConfig(enabled=True)),
        stats=STATS,
    )
    assert off.shape == on.shape == frame.shape
    # The status badge (top-left) is always drawn, so only the panel region is compared
    assert not off[0:120, 400:640].any()
    assert on[0:120, 400:640].any()
