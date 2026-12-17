"""FIFA standard football pitch geometry (105m x 68m) and 2D minimap renderer."""

from __future__ import annotations

import cv2
import numpy as np

from pitchvision.sports.base import MinimapEntity, SportSurfaceSpec, SurfaceKeypoint

# Default BGR colors for Team 0, Team 1, unassigned, and referee
DEFAULT_TEAM_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (255, 140, 40),   # Blue-ish
    1: (50, 70, 240),    # Red-ish
    -1: (180, 180, 180), # Unknown
}
REFEREE_COLOR_BGR = (0, 220, 245)
BALL_COLOR_BGR = (255, 255, 255)


class FootballPitchSpec(SportSurfaceSpec):
    """Standard 105m x 68m football pitch with canonical keypoints and minimap renderer."""

    sport_name = "football"
    length_m = 105.0
    width_m = 68.0

    # Standard FIFA dimensions in meters
    penalty_box_length_m = 16.5
    penalty_box_width_m = 40.32
    goal_box_length_m = 5.5
    goal_box_width_m = 18.32
    penalty_spot_dist_m = 11.0
    center_circle_radius_m = 9.15

    def keypoints(self) -> list[SurfaceKeypoint]:
        """Return 28 standard pitch keypoints (origin at top-left corner, meters)."""
        L = self.length_m
        W = self.width_m
        pb_x = self.penalty_box_length_m
        pb_y_top = (W - self.penalty_box_width_m) / 2.0
        pb_y_bot = (W + self.penalty_box_width_m) / 2.0
        gb_x = self.goal_box_length_m
        gb_y_top = (W - self.goal_box_width_m) / 2.0
        gb_y_bot = (W + self.goal_box_width_m) / 2.0
        mid_x = L / 2.0
        mid_y = W / 2.0
        r = self.center_circle_radius_m

        coords = [
            ("left_top_corner", 0.0, 0.0),
            ("left_penalty_top_out", 0.0, pb_y_top),
            ("left_goal_top_out", 0.0, gb_y_top),
            ("left_goal_bot_out", 0.0, gb_y_bot),
            ("left_penalty_bot_out", 0.0, pb_y_bot),
            ("left_bot_corner", 0.0, W),
            ("left_goal_top_in", gb_x, gb_y_top),
            ("left_goal_bot_in", gb_x, gb_y_bot),
            ("left_penalty_spot", self.penalty_spot_dist_m, mid_y),
            ("left_penalty_top_in", pb_x, pb_y_top),
            ("left_penalty_bot_in", pb_x, pb_y_bot),
            ("mid_top", mid_x, 0.0),
            ("center_circle_top", mid_x, mid_y - r),
            ("center_spot", mid_x, mid_y),
            ("center_circle_bot", mid_x, mid_y + r),
            ("mid_bot", mid_x, W),
            ("center_circle_left", mid_x - r, mid_y),
            ("center_circle_right", mid_x + r, mid_y),
            ("right_penalty_top_in", L - pb_x, pb_y_top),
            ("right_penalty_bot_in", L - pb_x, pb_y_bot),
            ("right_penalty_spot", L - self.penalty_spot_dist_m, mid_y),
            ("right_goal_top_in", L - gb_x, gb_y_top),
            ("right_goal_bot_in", L - gb_x, gb_y_bot),
            ("right_top_corner", L, 0.0),
            ("right_penalty_top_out", L, pb_y_top),
            ("right_goal_top_out", L, gb_y_top),
            ("right_goal_bot_out", L, gb_y_bot),
            ("right_penalty_bot_out", L, pb_y_bot),
            ("right_bot_corner", L, W),
        ]
        return [
            SurfaceKeypoint(index=i, name=name, x_m=x, y_m=y)
            for i, (name, x, y) in enumerate(coords)
        ]

    def render_minimap(
        self,
        width_px: int = 340,
        entities: list[MinimapEntity] | None = None,
        ball_trail_m: list[tuple[float, float]] | None = None,
        team_colors_bgr: dict[int, tuple[int, int, int]] | None = None,
    ) -> np.ndarray:
        """Draw a 2D pitch diagram and overlay projected players and ball."""
        pad_px = max(10, int(width_px * 0.04))
        inner_w = width_px - 2 * pad_px
        scale = inner_w / self.length_m
        inner_h = round(self.width_m * scale)
        height_px = inner_h + 2 * pad_px

        canvas = np.zeros((height_px, width_px, 3), dtype=np.uint8)
        canvas[:, :] = (34, 96, 38)  # Pitch green background (BGR)

        def to_px(x_m: float, y_m: float) -> tuple[int, int]:
            px = round(pad_px + np.clip(x_m, -2.0, self.length_m + 2.0) * scale)
            py = round(pad_px + np.clip(y_m, -2.0, self.width_m + 2.0) * scale)
            return px, py

        line_color = (235, 240, 235)
        thickness = max(1, width_px // 220)

        # Outer boundary & halfway line
        cv2.rectangle(canvas, to_px(0.0, 0.0), to_px(self.length_m, self.width_m), line_color, thickness)
        cv2.line(canvas, to_px(self.length_m / 2, 0.0), to_px(self.length_m / 2, self.width_m), line_color, thickness)

        # Center circle & spot
        center_px = to_px(self.length_m / 2, self.width_m / 2)
        cv2.circle(canvas, center_px, round(self.center_circle_radius_m * scale), line_color, thickness)
        cv2.circle(canvas, center_px, max(2, thickness + 1), line_color, -1)

        # Penalty boxes
        pb_top = (self.width_m - self.penalty_box_width_m) / 2.0
        pb_bot = (self.width_m + self.penalty_box_width_m) / 2.0
        cv2.rectangle(canvas, to_px(0.0, pb_top), to_px(self.penalty_box_length_m, pb_bot), line_color, thickness)
        cv2.rectangle(
            canvas,
            to_px(self.length_m - self.penalty_box_length_m, pb_top),
            to_px(self.length_m, pb_bot),
            line_color,
            thickness,
        )

        # Goal boxes
        gb_top = (self.width_m - self.goal_box_width_m) / 2.0
        gb_bot = (self.width_m + self.goal_box_width_m) / 2.0
        cv2.rectangle(canvas, to_px(0.0, gb_top), to_px(self.goal_box_length_m, gb_bot), line_color, thickness)
        cv2.rectangle(
            canvas,
            to_px(self.length_m - self.goal_box_length_m, gb_top),
            to_px(self.length_m, gb_bot),
            line_color,
            thickness,
        )

        # Ball trail
        if ball_trail_m and len(ball_trail_m) >= 2:
            for idx in range(1, len(ball_trail_m)):
                p1 = to_px(*ball_trail_m[idx - 1])
                p2 = to_px(*ball_trail_m[idx])
                cv2.line(canvas, p1, p2, (200, 240, 255), max(1, thickness))

        # Entities
        colors = team_colors_bgr or DEFAULT_TEAM_COLORS_BGR
        player_r = max(4, width_px // 68)
        ball_r = max(3, width_px // 90)
        for ent in entities or []:
            pt = to_px(ent.x_m, ent.y_m)
            if ent.role == "ball":
                cv2.circle(canvas, pt, ball_r, BALL_COLOR_BGR, -1)
                cv2.circle(canvas, pt, ball_r, (0, 0, 0), 1)
            elif ent.role == "referee":
                cv2.circle(canvas, pt, player_r, REFEREE_COLOR_BGR, -1)
                cv2.circle(canvas, pt, player_r, (20, 20, 20), 1)
            else:
                team_key = ent.team_id if ent.team_id is not None else -1
                color = colors.get(team_key, colors.get(-1, (180, 180, 180)))
                cv2.circle(canvas, pt, player_r, color, -1)
                cv2.circle(canvas, pt, player_r, (255, 255, 255), 1)

        return canvas
