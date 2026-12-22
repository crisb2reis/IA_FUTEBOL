"""Ingestion utilities."""

from pitchvision.ingestion.quality_gate import (
    CameraGateResult,
    classify_framing_warnings,
    evaluate_video_gate,
)
from pitchvision.ingestion.local import cut_local_clip
from pitchvision.ingestion.youtube import download_youtube_clip, parse_timestamp_seconds

__all__ = [
    "CameraGateResult",
    "classify_framing_warnings",
    "cut_local_clip",
    "download_youtube_clip",
    "evaluate_video_gate",
    "parse_timestamp_seconds",
]
