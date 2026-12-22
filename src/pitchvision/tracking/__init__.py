"""Detection and tracking modules."""

from pitchvision.tracking.detector import FrameDetections, ObjectDetector, resolve_device
from pitchvision.tracking.tracker import (
    SegmentTracker,
    TrackedEntity,
    filter_ball_outliers,
    interpolate_ball_tracks,
    smooth_track_roles,
    stitch_player_tracks,
)

__all__ = [
    "FrameDetections",
    "ObjectDetector",
    "SegmentTracker",
    "TrackedEntity",
    "filter_ball_outliers",
    "interpolate_ball_tracks",
    "resolve_device",
    "smooth_track_roles",
    "stitch_player_tracks",
]
