"""Abstract sport surface specification for multi-sport extensibility."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SurfaceKeypoint:
    """Named canonical keypoint on a playing surface in meters."""

    index: int
    name: str
    x_m: float
    y_m: float


@dataclass(frozen=True)
class MinimapEntity:
    """Projected 2D entity to render on a tactical minimap."""

    x_m: float
    y_m: float
    role: str
    team_id: int | None = None
    track_id: int | None = None


class SportSurfaceSpec(ABC):
    """Contract defining court/pitch dimensions, keypoints, and 2D rendering."""

    sport_name: str
    length_m: float
    width_m: float

    @abstractmethod
    def keypoints(self) -> list[SurfaceKeypoint]:
        """Return canonical keypoints in real-world meters."""

    @abstractmethod
    def render_minimap(
        self,
        width_px: int = 340,
        entities: list[MinimapEntity] | None = None,
        ball_trail_m: list[tuple[float, float]] | None = None,
        team_colors_bgr: dict[int, tuple[int, int, int]] | None = None,
    ) -> np.ndarray:
        """Render a 2D top-down tactical diagram with optional entities."""

    def is_in_bounds(self, x_m: float, y_m: float, margin_m: float = 2.0) -> bool:
        """Return True if coordinate lies within playing surface plus margin."""
        return (
            -margin_m <= x_m <= self.length_m + margin_m
            and -margin_m <= y_m <= self.width_m + margin_m
        )
