"""Ingestion utilities."""

from pitchvision.ingestion.quality_gate import (
    CameraGateResult,
    classify_framing_warnings,
    evaluate_video_gate,
)
from pitchvision.ingestion.youtube import download_youtube_clip, parse_timestamp_seconds

__all__ = [
    "CameraGateResult",
    "classify_framing_warnings",
    "download_youtube_clip",
    "evaluate_video_gate",
    "parse_timestamp_seconds",
]
