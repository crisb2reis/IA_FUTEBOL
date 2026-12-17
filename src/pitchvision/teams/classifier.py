"""Jersey color clustering (CIELAB + K-Means) with green grass removal and outlier gating."""

from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans

from pitchvision.config import TeamsConfig


def extract_torso_lab_color(
    frame_bgr: np.ndarray,
    xyxy: tuple[float, float, float, float],
    config: TeamsConfig | None = None,
    grass_hsv_lower: tuple[int, int, int] = (30, 35, 35),
    grass_hsv_upper: tuple[int, int, int] = (90, 255, 255),
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract median CIELAB color and BGR color from a player's torso crop.

    Returns `(lab_vec, bgr_vec)` or `None` if insufficient non-grass pixels exist.
    """
    cfg = config or TeamsConfig()
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = xyxy
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 2 or bh <= 2:
        return None

    tx1 = max(0, round(x1 + bw * cfg.torso_x_range[0]))
    tx2 = min(w, round(x1 + bw * cfg.torso_x_range[1]))
    ty1 = max(0, round(y1 + bh * cfg.torso_y_range[0]))
    ty2 = min(h, round(y1 + bh * cfg.torso_y_range[1]))
    if tx2 <= tx1 or ty2 <= ty1:
        return None

    crop = frame_bgr[ty1:ty2, tx1:tx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass_mask = cv2.inRange(
        hsv,
        np.array(grass_hsv_lower, dtype=np.uint8),
        np.array(grass_hsv_upper, dtype=np.uint8),
    )
    fg_mask = grass_mask == 0

    if int(np.count_nonzero(fg_mask)) >= cfg.min_torso_pixels:
        fg_bgr = crop[fg_mask]
    else:
        fg_bgr = crop.reshape(-1, 3)

    if len(fg_bgr) < cfg.min_torso_pixels:
        return None

    lab_pixels = cv2.cvtColor(fg_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    lab_median = np.median(lab_pixels, axis=0).astype(np.float32)
    bgr_median = np.median(fg_bgr, axis=0).astype(np.uint8)
    return lab_median, bgr_median


class TeamClassifier:
    """2-cluster jersey classifier operating in CIELAB space with outlier rejection."""

    def __init__(self, config: TeamsConfig | None = None) -> None:
        self.cfg = config or TeamsConfig()
        self._kmeans: KMeans | None = None
        self.team_colors_bgr: dict[int, tuple[int, int, int]] = {}

    @property
    def is_fitted(self) -> bool:
        return self._kmeans is not None

    def fit(self, lab_samples: list[np.ndarray], bgr_samples: list[np.ndarray] | None = None) -> bool:
        """Fit K-Means (k=2) on torso CIELAB vectors with 1-step outlier refit."""
        if len(lab_samples) < max(2, self.cfg.min_samples_for_fit):
            return False

        X = np.vstack(lab_samples).astype(np.float32)
        kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
        labels = kmeans.fit_predict(X)

        # Refit once excluding distant outliers (e.g. referees in distinct dark/bright kits)
        if self.cfg.max_centroid_distance_lab > 0:
            dists = np.linalg.norm(
                X - kmeans.cluster_centers_[labels],
                axis=1,
            )
            inlier_mask = dists <= self.cfg.max_centroid_distance_lab
            if int(np.count_nonzero(inlier_mask)) >= max(4, self.cfg.min_samples_for_fit // 2):
                X_in = X[inlier_mask]
                kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
                kmeans.fit(X_in)
                labels = kmeans.predict(X)

        self._kmeans = kmeans

        if bgr_samples and len(bgr_samples) == len(lab_samples):
            bgr_arr = np.vstack(bgr_samples).astype(np.float32)
            dists = np.linalg.norm(X - kmeans.cluster_centers_[labels], axis=1)
            for cluster_id in (0, 1):
                mask = labels == cluster_id
                if self.cfg.max_centroid_distance_lab > 0:
                    mask = mask & (dists <= self.cfg.max_centroid_distance_lab)
                cluster_pts = bgr_arr[mask]
                if len(cluster_pts) > 0:
                    med = np.median(cluster_pts, axis=0).astype(int)
                    self.team_colors_bgr[cluster_id] = (int(med[0]), int(med[1]), int(med[2]))
        return True

    def predict_one(self, lab_vec: np.ndarray) -> int:
        """Predict team ID (0 or 1), or -1 if unfitted or outside centroid distance gate."""
        if self._kmeans is None:
            return -1
        vec = lab_vec.reshape(1, -1).astype(np.float32)
        dists = np.linalg.norm(self._kmeans.cluster_centers_ - vec, axis=1)
        best_cluster = int(np.argmin(dists))
        if self.cfg.max_centroid_distance_lab > 0 and float(dists[best_cluster]) > self.cfg.max_centroid_distance_lab:
            return -1
        return best_cluster


def smooth_track_teams(
    track_predictions: list[tuple[int, int]],
) -> dict[int, int]:
    """Assign each track_id its majority-voted team_id (0, 1, or -1 outlier) across a segment."""
    votes: dict[int, Counter[int]] = defaultdict(Counter)
    for track_id, team_id in track_predictions:
        if track_id >= 0 and team_id in (-1, 0, 1):
            votes[track_id][team_id] += 1

    resolved: dict[int, int] = {}
    for track_id, counter in votes.items():
        if counter:
            resolved[track_id] = counter.most_common(1)[0][0]
    return resolved
