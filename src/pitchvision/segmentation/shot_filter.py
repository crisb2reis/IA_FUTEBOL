"""Scene cut detection and wide-shot pitch filtering for TV broadcasts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scenedetect import ContentDetector, SceneManager, open_video

from pitchvision.config import SegmentationConfig


@dataclass(frozen=True)
class ShotSegment:
    """Continuous camera shot interval within a video."""

    segment_id: int
    start_frame: int
    end_frame: int  # exclusive
    start_time_s: float
    end_time_s: float
    grass_ratio: float
    is_wide_shot: bool

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_time_s - self.start_time_s)


def build_pitch_mask(
    frame_bgr: np.ndarray,
    hsv_lower: tuple[int, int, int] = (30, 35, 35),
    hsv_upper: tuple[int, int, int] = (90, 255, 255),
    min_pitch_area_ratio: float = 0.15,
) -> np.ndarray | None:
    """Build a binary mask of the main green pitch contour (excluding stands/benches).

    Returns `None` if no dominant pitch region is found so callers can skip filtering.
    """
    if frame_bgr.size == 0:
        return None
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    raw = cv2.inRange(
        hsv,
        np.array(hsv_lower, dtype=np.uint8),
        np.array(hsv_upper, dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    frame_area = float(frame_bgr.shape[0] * frame_bgr.shape[1])
    if cv2.contourArea(largest) < min_pitch_area_ratio * frame_area:
        return None

    pitch_mask = np.zeros(raw.shape, dtype=np.uint8)
    cv2.drawContours(pitch_mask, [largest], -1, 255, -1)
    return pitch_mask


def is_point_in_mask(mask: np.ndarray, x: float, y: float) -> bool:
    """Return True if pixel point (x, y) lies inside a non-zero mask pixel."""
    h, w = mask.shape[:2]
    px = min(w - 1, max(0, round(x)))
    py = min(h - 1, max(0, round(y)))
    return bool(mask[py, px] > 0)


def compute_grass_ratio(
    frame_bgr: np.ndarray,
    hsv_lower: tuple[int, int, int] = (30, 35, 35),
    hsv_upper: tuple[int, int, int] = (90, 255, 255),
) -> float:
    """Return fraction of pixels falling within the green pitch HSV range."""
    if frame_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lower, dtype=np.uint8), np.array(hsv_upper, dtype=np.uint8))
    return float(np.count_nonzero(mask)) / float(mask.size)


def _detect_scene_ranges(
    video_path: Path,
    threshold: float,
) -> tuple[list[tuple[int, int]], float, int]:
    """Return list of (start_frame, end_frame) ranges, fps, and total frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    video = open_video(str(video_path))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    scene_manager.detect_scenes(video, show_progress=False)
    scene_list = scene_manager.get_scene_list()

    if not scene_list:
        return ([(0, total_frames)] if total_frames > 0 else []), fps, total_frames

    ranges: list[tuple[int, int]] = []
    for start_tc, end_tc in scene_list:
        start_f = int(start_tc.frame_num)
        end_f = int(end_tc.frame_num)
        if end_f > start_f:
            ranges.append((start_f, end_f))
    return ranges, fps, total_frames


def detect_wide_shots(
    video_path: str | Path,
    config: SegmentationConfig | None = None,
) -> list[ShotSegment]:
    """Split video on camera cuts and score each shot for wide-angle pitch coverage."""
    cfg = config or SegmentationConfig()
    path = Path(video_path)
    ranges, fps, _ = _detect_scene_ranges(path, cfg.scene_threshold)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {path}")

    segments: list[ShotSegment] = []
    step = max(1, round(fps / max(0.5, cfg.sample_fps)))

    try:
        for seg_id, (start_f, end_f) in enumerate(ranges):
            start_s = start_f / fps
            end_s = end_f / fps
            duration_s = end_s - start_s

            ratios: list[float] = []
            sample_indices = list(range(start_f, end_f, step))
            if not sample_indices:
                sample_indices = [start_f]

            for f_idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                ratios.append(
                    compute_grass_ratio(
                        frame,
                        hsv_lower=cfg.grass_hsv_lower,
                        hsv_upper=cfg.grass_hsv_upper,
                    )
                )

            mean_grass = float(np.mean(ratios)) if ratios else 0.0
            is_wide = (
                duration_s >= cfg.min_segment_duration_s
                and mean_grass >= cfg.min_grass_ratio
            )
            segments.append(
                ShotSegment(
                    segment_id=seg_id,
                    start_frame=start_f,
                    end_frame=end_f,
                    start_time_s=start_s,
                    end_time_s=end_s,
                    grass_ratio=mean_grass,
                    is_wide_shot=is_wide,
                )
            )
    finally:
        cap.release()

    return segments
