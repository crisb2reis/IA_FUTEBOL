"""Scene segmentation and wide-shot filtering."""

from pitchvision.segmentation.shot_filter import (
    ShotSegment,
    build_pitch_mask,
    compute_grass_ratio,
    detect_wide_shots,
    is_point_in_mask,
)

__all__ = [
    "ShotSegment",
    "build_pitch_mask",
    "compute_grass_ratio",
    "detect_wide_shots",
    "is_point_in_mask",
]
