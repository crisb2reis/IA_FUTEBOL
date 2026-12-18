"""Jersey color clustering (CIELAB + K-Means) with green grass removal and outlier gating."""

from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans

from pitchvision.config import TeamsConfig


def filter_torso_lab_pixels(
    lab_pixels: np.ndarray,
    config: TeamsConfig,
) -> np.ndarray:
    """Filter extreme shadows and floodlight specular glare in CIELAB space."""
    if len(lab_pixels) == 0:
        return lab_pixels

    l_ch = lab_pixels[:, 0].astype(np.float32)
    a_ch = lab_pixels[:, 1].astype(np.float32) - 128.0
    b_ch = lab_pixels[:, 2].astype(np.float32) - 128.0
    chroma = np.hypot(a_ch, b_ch)

    not_shadow = l_ch >= float(config.shadow_l_min)
    not_glare = ~((l_ch >= float(config.glare_l_max)) & (chroma <= float(config.glare_chroma_max)))
    clean_mask = not_shadow & not_glare
    if int(np.count_nonzero(clean_mask)) >= config.min_torso_pixels:
        return lab_pixels[clean_mask]
    return lab_pixels


def extract_torso_lab_color(
    frame_bgr: np.ndarray,
    xyxy: tuple[float, float, float, float],
    config: TeamsConfig | None = None,
    grass_hsv_lower: tuple[int, int, int] = (30, 35, 35),
    grass_hsv_upper: tuple[int, int, int] = (90, 255, 255),
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract median CIELAB color and BGR color from a player's torso crop.

    Removes green grass pixels in HSV and suppresses extreme shadows/glare in CIELAB.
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

    raw_lab = cv2.cvtColor(fg_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    # Apply shadow/glare suppression identically to LAB and BGR pixels when enough survive
    l_ch = raw_lab[:, 0].astype(np.float32)
    a_ch = raw_lab[:, 1].astype(np.float32) - 128.0
    b_ch = raw_lab[:, 2].astype(np.float32) - 128.0
    chroma = np.hypot(a_ch, b_ch)
    clean_mask = (l_ch >= float(cfg.shadow_l_min)) & ~(
        (l_ch >= float(cfg.glare_l_max)) & (chroma <= float(cfg.glare_chroma_max))
    )
    if int(np.count_nonzero(clean_mask)) >= cfg.min_torso_pixels:
        lab_pixels = raw_lab[clean_mask]
        bgr_pixels = fg_bgr[clean_mask]
    else:
        lab_pixels = raw_lab
        bgr_pixels = fg_bgr

    lab_median = np.median(lab_pixels, axis=0).astype(np.float32)
    bgr_median = np.median(bgr_pixels, axis=0).astype(np.uint8)
    return lab_median, bgr_median


class TeamClassifier:
    """2-cluster jersey classifier operating in CIELAB space with outlier rejection."""

    def __init__(self, config: TeamsConfig | None = None) -> None:
        self.cfg = config or TeamsConfig()
        self._kmeans: KMeans | None = None
        self._raw_centers_lab: np.ndarray | None = None
        self.team_colors_bgr: dict[int, tuple[int, int, int]] = {}

    @property
    def is_fitted(self) -> bool:
        return self._kmeans is not None

    def _weight_lab(self, arr: np.ndarray) -> np.ndarray:
        weighted = np.asarray(arr, dtype=np.float32).copy()
        weighted[:, 0] *= float(self.cfg.lightness_weight)
        return weighted

    def fit(
        self,
        lab_samples: list[np.ndarray],
        bgr_samples: list[np.ndarray] | None = None,
        roles: list[str] | None = None,
    ) -> bool:
        """Fit K-Means (k=2) on outfield torso CIELAB vectors with outlier refit.

        When ``roles`` is supplied and ``exclude_non_outfield_from_fit`` is enabled,
        goalkeepers and referees are excluded from centroid estimation.
        """
        if roles is not None and len(roles) == len(lab_samples) and self.cfg.exclude_non_outfield_from_fit:
            keep = [i for i, r in enumerate(roles) if r == "player"]
            fit_lab = [lab_samples[i] for i in keep]
            fit_bgr = [bgr_samples[i] for i in keep] if bgr_samples and len(bgr_samples) == len(lab_samples) else None
        else:
            fit_lab = lab_samples
            fit_bgr = bgr_samples if bgr_samples and len(bgr_samples) == len(lab_samples) else None

        if len(fit_lab) < max(2, self.cfg.min_samples_for_fit):
            return False

        X_raw = np.vstack(fit_lab).astype(np.float32)
        X = self._weight_lab(X_raw)
        kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
        labels = kmeans.fit_predict(X)

        # Refit once excluding distant outliers (e.g. referees/keepers in distinct kits)
        if self.cfg.max_centroid_distance_lab > 0:
            raw_centers = kmeans.cluster_centers_.copy()
            raw_centers[:, 0] /= float(self.cfg.lightness_weight)
            dists = np.linalg.norm(X_raw - raw_centers[labels], axis=1)
            inlier_mask = dists <= self.cfg.max_centroid_distance_lab
            if int(np.count_nonzero(inlier_mask)) >= max(4, self.cfg.min_samples_for_fit // 2):
                kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
                kmeans.fit(X[inlier_mask])
                labels = kmeans.predict(X)

        raw_centers = kmeans.cluster_centers_.copy()
        raw_centers[:, 0] /= float(self.cfg.lightness_weight)
        self._kmeans = kmeans
        self._raw_centers_lab = raw_centers

        if fit_bgr is not None and len(fit_bgr) == len(fit_lab):
            bgr_arr = np.vstack(fit_bgr).astype(np.float32)
            dists = np.linalg.norm(X_raw - raw_centers[labels], axis=1)
            for cluster_id in (0, 1):
                mask = labels == cluster_id
                if self.cfg.max_centroid_distance_lab > 0:
                    mask = mask & (dists <= self.cfg.max_centroid_distance_lab)
                cluster_pts = bgr_arr[mask]
                if len(cluster_pts) > 0:
                    med = np.median(cluster_pts, axis=0).astype(int)
                    self.team_colors_bgr[cluster_id] = (int(med[0]), int(med[1]), int(med[2]))
        return True

    def predict_one(self, lab_vec: np.ndarray, role: str | None = None) -> int:
        """Predict team ID (0 or 1), or -1 for referee, unfitted, or outlier."""
        if role == "referee" or self._kmeans is None or self._raw_centers_lab is None:
            return -1
        vec = np.asarray(lab_vec, dtype=np.float32).reshape(1, -1)
        dists = np.linalg.norm(self._raw_centers_lab - vec, axis=1)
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
            # Prefer a deterministic tie-breaker when counts match
            best_team, _ = min(counter.items(), key=lambda item: (-item[1], item[0] == -1, item[0]))
            resolved[track_id] = best_team
    return resolved


def smooth_track_teams_by_segment(
    segment_predictions: list[tuple[int, int, int]],
) -> dict[tuple[int, int], int]:
    """Majority-vote team assignment strictly isolated per ``(segment_id, track_id)``."""
    grouped: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for seg_id, track_id, team_id in segment_predictions:
        grouped[seg_id].append((track_id, team_id))

    resolved: dict[tuple[int, int], int] = {}
    for seg_id, votes in grouped.items():
        for track_id, team_id in smooth_track_teams(votes).items():
            resolved[(seg_id, track_id)] = team_id
    return resolved
