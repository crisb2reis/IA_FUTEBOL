"""Keypoint layouts of external pitch keypoint models, mapped onto our surface.

``pitchvision32`` is the 32-point soccer pitch layout of the Football-PitchVision project
(MIT, https://github.com/DesusLove/Football-PitchVision), which derives it from
roboflow/sports. Its pitch dimensions differ from ours (120 x 70 m there, 105 x 68 m here),
so each point is stored as a fraction of the pitch and scaled to the surface being used.
Model keypoint index 1 is the first entry (1-based, as in that project).
"""

from __future__ import annotations

from dataclasses import dataclass

LAYOUT_SURFACE = "surface"
LAYOUT_PITCHVISION32 = "pitchvision32"


@dataclass(frozen=True)
class _Geometry:
    width_cm: float = 7000.0
    length_cm: float = 12000.0
    penalty_box_width_cm: float = 4100.0
    penalty_box_length_cm: float = 2015.0
    goal_box_width_cm: float = 1832.0
    goal_box_length_cm: float = 550.0
    centre_circle_radius_cm: float = 915.0
    penalty_spot_distance_cm: float = 1100.0


def _pitchvision32_vertices_cm(g: _Geometry) -> list[tuple[float, float]]:
    W, L = g.width_cm, g.length_cm
    pw, pl = g.penalty_box_width_cm, g.penalty_box_length_cm
    gw, gl = g.goal_box_width_cm, g.goal_box_length_cm
    r, ps = g.centre_circle_radius_cm, g.penalty_spot_distance_cm
    return [
        (0, 0),
        (0, (W - pw) / 2),
        (0, (W - gw) / 2),
        (0, (W + gw) / 2),
        (0, (W + pw) / 2),
        (0, W),
        (gl, (W - gw) / 2),
        (gl, (W + gw) / 2),
        (ps, W / 2),
        (pl, (W - pw) / 2),
        (pl, (W - gw) / 2),
        (pl, (W + gw) / 2),
        (pl, (W + pw) / 2),
        (L / 2, 0),
        (L / 2, W / 2 - r),
        (L / 2, W / 2 + r),
        (L / 2, W),
        (L - pl, (W - pw) / 2),
        (L - pl, (W - gw) / 2),
        (L - pl, (W + gw) / 2),
        (L - pl, (W + pw) / 2),
        (L - ps, W / 2),
        (L - gl, (W - gw) / 2),
        (L - gl, (W + gw) / 2),
        (L, 0),
        (L, (W - pw) / 2),
        (L, (W - gw) / 2),
        (L, (W + gw) / 2),
        (L, (W + pw) / 2),
        (L, W),
        (L / 2 - r, W / 2),
        (L / 2 + r, W / 2),
    ]


def pitchvision32_positions_m(length_m: float, width_m: float) -> dict[int, tuple[float, float]]:
    """Real-world position in metres of each model keypoint (1-based index), on a surface of the given size."""
    g = _Geometry()
    out: dict[int, tuple[float, float]] = {}
    for idx, (x_cm, y_cm) in enumerate(_pitchvision32_vertices_cm(g), start=1):
        out[idx] = (x_cm / g.length_cm * length_m, y_cm / g.width_cm * width_m)
    return out


def canonical_positions_m(
    layout: str, surface_keypoints: dict[int, tuple[float, float]], length_m: float, width_m: float
) -> dict[int, tuple[float, float]]:
    """Positions used to solve the homography for a given model layout."""
    if layout == LAYOUT_PITCHVISION32:
        return pitchvision32_positions_m(length_m, width_m)
    if layout == LAYOUT_SURFACE:
        return surface_keypoints
    raise ValueError(f"unknown keypoint layout: {layout!r}")
