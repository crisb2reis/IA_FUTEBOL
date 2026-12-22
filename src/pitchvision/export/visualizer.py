"""Annotated MP4 video rendering with team ellipses, ball trail, and 2D minimap PiP."""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pitchvision.config import ExportConfig
from pitchvision.export.stats_panel import build_panel_rows, draw_stats_panel
from pitchvision.export.writers import TrackRecord
from pitchvision.sports.base import MinimapEntity, SportSurfaceSpec
from pitchvision.sports.football import (
    BALL_COLOR_BGR,
    DEFAULT_TEAM_COLORS_BGR,
    REFEREE_COLOR_BGR,
)


UNASSIGNED_LABEL_BGR = (90, 90, 90)


def _resolve_team_colors(
    learned: dict[int, tuple[int, int, int]] | None,
    export_cfg: ExportConfig,
) -> dict[int, tuple[int, int, int]]:
    """Team colours: configured values win, then learned jersey colours, then the defaults.

    Unassigned players (team ``-1``) have no entry, so they are drawn without a coloured ring.
    """
    colors: dict[int, tuple[int, int, int]] = {
        0: DEFAULT_TEAM_COLORS_BGR[0],
        1: DEFAULT_TEAM_COLORS_BGR[1],
    }
    if learned:
        colors.update({k: v for k, v in learned.items() if k in (0, 1)})
    cfg_colors = export_cfg.team_colors
    if cfg_colors.team_0_bgr is not None:
        colors[0] = tuple(cfg_colors.team_0_bgr)  # type: ignore[assignment]
    if cfg_colors.team_1_bgr is not None:
        colors[1] = tuple(cfg_colors.team_1_bgr)  # type: ignore[assignment]
    return colors


def render_annotated_frame(
    frame_bgr: np.ndarray,
    records: list[TrackRecord],
    surface: SportSurfaceSpec,
    export_cfg: ExportConfig,
    team_colors_bgr: dict[int, tuple[int, int, int]] | None = None,
    ball_trail_px: deque[tuple[int, int]] | None = None,
    ball_trail_m: deque[tuple[float, float]] | None = None,
    segment_id: int | None = None,
    homography_valid: bool = False,
    stats: dict[str, Any] | None = None,
    pitch_panel: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Annotate a single frame with detections, track IDs, ball trail, and 2D minimap.

    When ``pitch_panel`` is given, the 2D pitch of this frame is appended to it (one image per call),
    so it can be written to its own video. The pitch is drawn even when nothing is projected, so the
    panel always has one frame per video frame.
    """
    canvas = frame_bgr.copy()
    colors = _resolve_team_colors(team_colors_bgr, export_cfg)
    minimap_entities: list[MinimapEntity] = []

    for rec in records:
        x1, y1, x2, y2 = int(rec.x1), int(rec.y1), int(rec.x2), int(rec.y2)
        cx = round(0.5 * (x1 + x2))
        cy = round(0.5 * (y1 + y2))

        if rec.role == "ball":
            if ball_trail_px is not None:
                if ball_trail_px:
                    prev_x, prev_y = ball_trail_px[-1]
                    if np.hypot(cx - prev_x, cy - prev_y) > export_cfg.ball_trail_max_jump_px:
                        ball_trail_px.clear()
                ball_trail_px.append((cx, cy))
            cv2.circle(canvas, (cx, cy), 8, BALL_COLOR_BGR, 2)
            cv2.circle(canvas, (cx, cy), 4, (0, 215, 255), -1)
            if rec.homography_valid and rec.x_2d is not None and rec.y_2d is not None:
                if ball_trail_m is not None:
                    ball_trail_m.append((rec.x_2d, rec.y_2d))
                minimap_entities.append(
                    MinimapEntity(x_m=rec.x_2d, y_m=rec.y_2d, role="ball")
                )
            continue

        if rec.role == "referee":
            color = REFEREE_COLOR_BGR
        else:
            color = colors.get(rec.team_id)

        # Foot-level ellipse only for players with a known team; unassigned players get no ring
        foot_x = cx
        foot_y = y2
        width = max(10, x2 - x1)
        axes = (max(8, int(width * 0.48)), max(4, int(width * 0.18)))
        if color is not None:
            cv2.ellipse(
                canvas,
                center=(foot_x, foot_y),
                axes=axes,
                angle=0.0,
                startAngle=-45.0,
                endAngle=235.0,
                color=color,
                thickness=2,
                lineType=cv2.LINE_AA,
            )
        label_bg = color if color is not None else UNASSIGNED_LABEL_BGR

        label = f"#{rec.track_id}" if rec.team_id < 0 else f"T{rec.team_id + 1} #{rec.track_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        lx = max(0, foot_x - tw // 2)
        ly = max(th + 4, y1 - 4)
        cv2.rectangle(canvas, (lx - 3, ly - th - 3), (lx + tw + 3, ly + 2), label_bg, -1)
        cv2.putText(
            canvas,
            label,
            (lx, ly - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        if rec.homography_valid and rec.x_2d is not None and rec.y_2d is not None:
            minimap_entities.append(
                MinimapEntity(
                    x_m=rec.x_2d,
                    y_m=rec.y_2d,
                    role=rec.role,
                    team_id=rec.team_id,
                    track_id=rec.track_id,
                )
            )

    # Draw pixel-space ball trail
    if ball_trail_px and len(ball_trail_px) >= 2:
        pts = list(ball_trail_px)
        for idx in range(1, len(pts)):
            cv2.line(canvas, pts[idx - 1], pts[idx], (0, 225, 255), 2, cv2.LINE_AA)

    # Status badge in top-left
    status_text = f"Seg {segment_id if segment_id is not None else '-'} | 2D: {'ON' if homography_valid else 'N/A'}"
    cv2.rectangle(canvas, (10, 10), (235, 36), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        status_text,
        (18, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    pitch_width = min(export_cfg.minimap_width, canvas.shape[1] - 20)
    if pitch_panel is not None:
        pitch_panel.append(
            surface.render_minimap(
                width_px=pitch_width,
                entities=minimap_entities if homography_valid else [],
                ball_trail_m=list(ball_trail_m) if ball_trail_m else None,
                team_colors_bgr=colors,
            )
        )

    # Picture-in-Picture 2D minimap in bottom-center (only when enabled; hidden when uncalibrated unless enabled)
    if export_cfg.show_minimap_overlay and (homography_valid or export_cfg.show_uncalibrated_minimap):
        minimap = surface.render_minimap(
            width_px=pitch_width,
            entities=minimap_entities,
            ball_trail_m=list(ball_trail_m) if ball_trail_m else None,
            team_colors_bgr=colors,
        )
        mh, mw = minimap.shape[:2]
        fh, fw = canvas.shape[:2]
        if mh + 12 < fh and mw + 12 < fw:
            x0 = (fw - mw) // 2
            y0 = fh - mh - 12
            roi = canvas[y0 : y0 + mh, x0 : x0 + mw]
            alpha = export_cfg.minimap_opacity
            blended = cv2.addWeighted(minimap, alpha, roi, 1.0 - alpha, 0)
            canvas[y0 : y0 + mh, x0 : x0 + mw] = blended
            cv2.rectangle(canvas, (x0, y0), (x0 + mw, y0 + mh), (220, 220, 220), 1)

    # Cumulative statistics panel (top-right), only when enabled and values were provided
    if export_cfg.stats_panel.enabled and stats:
        rows = build_panel_rows(stats, export_cfg.stats_panel)
        draw_stats_panel(canvas, rows)

    return canvas


class AnnotatedVideoWriter:
    """MP4 writer wrapper using OpenCV."""

    def __init__(self, output_path: str | Path, fps: float, frame_size: tuple[int, int]) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self.output_path), fourcc, fps, frame_size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter at {self.output_path}")

    def write(self, frame_bgr: np.ndarray) -> None:
        self._writer.write(frame_bgr)

    def close(self) -> None:
        self._writer.release()

    def __enter__(self) -> AnnotatedVideoWriter:  # noqa: PYI034
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


_logger = logging.getLogger(__name__)


def transcode_to_h264(video_path: str | Path) -> Path:
    """Re-encode an MP4 file to H.264/yuv420p with faststart for browser playback."""
    target = Path(video_path)
    if not target.exists():
        raise FileNotFoundError(f"Video file not found for transcoding: {target}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        _logger.warning("ffmpeg not found in PATH; keeping original encoding for %s", target)
        return target

    tmp_path = target.with_name(f"{target.stem}.h264{target.suffix}")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(target),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not tmp_path.exists():
        _logger.warning(
            "ffmpeg H.264 transcode failed (code %s) for %s: %s",
            proc.returncode,
            target,
            proc.stderr.strip(),
        )
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return target

    tmp_path.replace(target)
    return target
