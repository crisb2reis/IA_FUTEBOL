"""Modular hooks for player role refinement and future jersey number recognition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class JerseyPrediction:
    """Result returned by a jersey number recognizer plugin."""

    number: int | None
    confidence: float = 0.0
    source: str = "none"


@dataclass(frozen=True)
class PlayerAttributes:
    """Consolidated per-track role and identity attributes."""

    segment_id: int
    track_id: int
    role: str
    team_id: int
    jersey_number: int | None = None
    jersey_confidence: float = 0.0


class JerseyNumberRecognizer(Protocol):
    """Protocol for pluggable jersey number OCR/classification models."""

    def predict(
        self,
        frame_bgr: np.ndarray,
        xyxy: tuple[float, float, float, float],
    ) -> JerseyPrediction:
        """Predict jersey number for a cropped player bounding box."""


class NullJerseyNumberRecognizer:
    """Default no-op recognizer keeping the pipeline fast when OCR is disabled."""

    def predict(
        self,
        frame_bgr: np.ndarray,
        xyxy: tuple[float, float, float, float],
    ) -> JerseyPrediction:
        return JerseyPrediction(number=None, confidence=0.0, source="disabled")
