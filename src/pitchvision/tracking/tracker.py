"""Per-segment BoT-SORT/ByteTrack tracking, track stitching, and ball interpolation."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from ultralytics.trackers import BOTSORT, BYTETracker

from pitchvision.config import DETECTION_ROLES, TrackingConfig
from pitchvision.tracking.detector import FrameDetections


@dataclass
class TrackedEntity:
    """Single tracked object in a frame."""

    track_id: int
    role: str
    xyxy: tuple[float, float, float, float]
    confidence: float
    is_interpolated: bool = False


class _DetectionsAdapter:
    """NumPy-backed detection container matching Ultralytics tracker expectations."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls, dtype=np.float32)
        if len(self.xyxy) == 0:
            self.xywh = np.empty((0, 4), dtype=np.float32)
        else:
            cx = 0.5 * (self.xyxy[:, 0] + self.xyxy[:, 2])
            cy = 0.5 * (self.xyxy[:, 1] + self.xyxy[:, 3])
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: np.ndarray) -> _DetectionsAdapter:
        return _DetectionsAdapter(self.xyxy[mask], self.conf[mask], self.cls[mask])


class SegmentTracker:
    """Tracker wrapper designed to be instantiated once per continuous shot segment."""

    def __init__(
        self,
        fps: float = 25.0,
        config: TrackingConfig | None = None,
        id_offset: int = 0,
        device: str | None = None,
    ) -> None:
        self.cfg = config or TrackingConfig()
        self.fps = max(1.0, float(fps))
        self.id_offset = max(0, int(id_offset))

        gmc_method = None if self.cfg.gmc_method == "none" else self.cfg.gmc_method
        tracker_args = SimpleNamespace(
            track_high_thresh=self.cfg.track_activation_threshold,
            track_low_thresh=self.cfg.track_low_thresh,
            new_track_thresh=max(self.cfg.track_activation_threshold, self.cfg.new_track_thresh),
            track_buffer=self.cfg.lost_track_buffer,
            match_thresh=self.cfg.minimum_matching_threshold,
            fuse_score=self.cfg.fuse_score,
            gmc_method=gmc_method,
            proximity_thresh=self.cfg.proximity_thresh,
            appearance_thresh=self.cfg.appearance_thresh,
            with_reid=self.cfg.with_reid,
            model=self.cfg.reid_model,
            device=device,
        )
        if self.cfg.tracker_type == "botsort":
            self._tracker: BYTETracker = BOTSORT(tracker_args)
        else:
            self._tracker = BYTETracker(tracker_args)

    def update(
        self,
        detections: FrameDetections,
        frame_bgr: np.ndarray | None = None,
    ) -> list[TrackedEntity]:
        """Update tracker state for one frame and return tracked players + best ball."""
        if len(detections.roles) == 0:
            empty = _DetectionsAdapter(
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
            self._tracker.update(empty, img=frame_bgr)
            return []

        unknown_roles = sorted({r for r in detections.roles if r not in DETECTION_ROLES})
        if unknown_roles:
            raise ValueError(
                f"Papel desconhecido no tracking: {unknown_roles}. "
                f"Papéis válidos: {', '.join(DETECTION_ROLES)}. Verifique detection.class_map."
            )
        person_mask = np.array([r in PERSON_ROLES for r in detections.roles], dtype=bool)
        entities: list[TrackedEntity] = []

        if np.any(person_mask):
            person_roles = [r for r, m in zip(detections.roles, person_mask) if m]
            det_adapter = _DetectionsAdapter(
                xyxy=detections.xyxy[person_mask],
                conf=detections.confidence[person_mask],
                cls=detections.class_id[person_mask],
            )
            tracked = self._tracker.update(det_adapter, img=frame_bgr)
            for row in tracked:
                x1, y1, x2, y2, tid, score, _, det_idx = row
                idx_int = int(det_idx)
                role = (
                    person_roles[idx_int]
                    if 0 <= idx_int < len(person_roles)
                    else "player"
                )
                entities.append(
                    TrackedEntity(
                        track_id=int(tid) + self.id_offset,
                        role=role,
                        xyxy=(float(x1), float(y1), float(x2), float(y2)),
                        confidence=float(score),
                    )
                )
        else:
            empty = _DetectionsAdapter(
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
            self._tracker.update(empty, img=frame_bgr)

        # Keep highest-confidence ball detection per frame (track_id = -1)
        ball_indices = [i for i, r in enumerate(detections.roles) if r == "ball"]
        if ball_indices:
            best_idx = max(ball_indices, key=lambda idx: float(detections.confidence[idx]))
            bbox = detections.xyxy[best_idx]
            entities.append(
                TrackedEntity(
                    track_id=-1,
                    role="ball",
                    xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    confidence=float(detections.confidence[best_idx]),
                )
            )

        return entities


@dataclass
class _TrackSpan:
    track_id: int
    role: str
    start_idx: int
    end_idx: int
    start_pos: np.ndarray
    end_pos: np.ndarray
    end_vel: np.ndarray
    mean_lab: np.ndarray | None


# Roles that describe a person on the pitch. The ball is excluded from role smoothing.
PERSON_ROLES = ("player", "goalkeeper", "referee")


def smooth_track_roles(frames_entities: list[list[TrackedEntity]]) -> None:
    """Give each person track one role for the whole segment (majority vote, in place).

    The detector labels each box independently, so the same person can flip between
    ``player`` and ``referee`` from frame to frame. The tracker keeps one track id for that
    person, which produced duplicated (segment, track) rows with two roles. Voting per track
    makes the role stable; ties go to the role with the higher priority in PERSON_ROLES.
    """
    votes: dict[int, dict[str, int]] = {}
    for ents in frames_entities:
        for ent in ents:
            if ent.role in PERSON_ROLES and ent.track_id >= 0:
                track_votes = votes.setdefault(ent.track_id, {})
                track_votes[ent.role] = track_votes.get(ent.role, 0) + 1

    resolved: dict[int, str] = {}
    for track_id, counts in votes.items():
        resolved[track_id] = max(
            counts,
            key=lambda role: (counts[role], -PERSON_ROLES.index(role)),
        )

    for ents in frames_entities:
        for ent in ents:
            if ent.track_id in resolved and ent.role in PERSON_ROLES:
                ent.role = resolved[ent.track_id]


def _build_track_spans(
    seg_frames_entities: list[list[TrackedEntity]],
    seg_frame_indices: list[int],
    torso_features: dict[tuple[int, int], np.ndarray] | None,
) -> dict[int, _TrackSpan]:
    observations: dict[int, list[tuple[int, int, str, np.ndarray]]] = {}
    for pos_idx, (f_idx, ents) in enumerate(zip(seg_frame_indices, seg_frames_entities)):
        for ent in ents:
            if ent.role == "ball" or ent.track_id < 0:
                continue
            cx = 0.5 * (ent.xyxy[0] + ent.xyxy[2])
            cy = ent.xyxy[3]
            observations.setdefault(ent.track_id, []).append(
                (pos_idx, f_idx, ent.role, np.array([cx, cy], dtype=np.float32))
            )

    spans: dict[int, _TrackSpan] = {}
    for tid, obs in observations.items():
        obs.sort(key=lambda item: item[0])
        if len(obs) >= 2:
            tail = obs[-min(5, len(obs)) :]
            dt = max(1, tail[-1][0] - tail[0][0])
            vel = (tail[-1][3] - tail[0][3]) / float(dt)
        else:
            vel = np.zeros(2, dtype=np.float32)

        lab_list: list[np.ndarray] = []
        if torso_features:
            for _, f_idx, _, _ in obs:
                feat = torso_features.get((f_idx, tid))
                if feat is not None:
                    lab_list.append(feat)

        mean_lab = np.mean(lab_list, axis=0) if lab_list else None
        roles = [item[2] for item in obs]
        dominant_role = max(set(roles), key=roles.count)

        spans[tid] = _TrackSpan(
            track_id=tid,
            role=dominant_role,
            start_idx=obs[0][0],
            end_idx=obs[-1][0],
            start_pos=obs[0][3],
            end_pos=obs[-1][3],
            end_vel=vel,
            mean_lab=mean_lab,
        )
    return spans


def stitch_player_tracks(
    seg_frames_entities: list[list[TrackedEntity]],
    seg_frame_indices: list[int],
    torso_features: dict[tuple[int, int], np.ndarray] | None = None,
    max_gap_frames: int = 25,
    max_dist_px: float = 110.0,
    max_lab_dist: float = 28.0,
    respect_role: bool = True,
) -> dict[int, int]:
    """Merge fragmented non-overlapping person tracks within a single shot segment.

    Returns a mapping ``{old_track_id: canonical_track_id}`` for any remapped IDs.
    """
    if max_gap_frames <= 0 or len(seg_frames_entities) < 2:
        return {}

    spans = _build_track_spans(seg_frames_entities, seg_frame_indices, torso_features)
    if len(spans) < 2:
        return {}

    candidates: list[tuple[float, int, int]] = []
    span_list = list(spans.values())
    for left in span_list:
        for right in span_list:
            if left.track_id == right.track_id:
                continue
            gap = right.start_idx - left.end_idx
            if gap < 1 or gap > max_gap_frames:
                continue
            if respect_role and left.role != right.role:
                continue
            if not respect_role and (left.role == "referee") != (right.role == "referee"):
                continue

            predicted = left.end_pos + left.end_vel * min(gap, 10)
            dist = float(np.linalg.norm(right.start_pos - predicted))
            allowed_dist = max_dist_px * (0.45 + 0.55 * (gap / float(max_gap_frames)))
            if dist > allowed_dist:
                continue

            if left.mean_lab is not None and right.mean_lab is not None:
                lab_dist = float(np.linalg.norm(left.mean_lab - right.mean_lab))
                if lab_dist > max_lab_dist:
                    continue
                score = dist + lab_dist * 1.5
            else:
                score = dist

            candidates.append((score, left.track_id, right.track_id))

    if not candidates:
        return {}

    candidates.sort(key=lambda item: item[0])
    used_left: set[int] = set()
    used_right: set[int] = set()
    direct_merge: dict[int, int] = {}

    for _, left_id, right_id in candidates:
        if left_id in used_left or right_id in used_right:
            continue
        used_left.add(left_id)
        used_right.add(right_id)
        direct_merge[right_id] = left_id

    if not direct_merge:
        return {}

    # Resolve transitive chains A -> B -> C to root A
    id_remap: dict[int, int] = {}
    for tid in direct_merge:
        root = tid
        visited: set[int] = set()
        while root in direct_merge and root not in visited:
            visited.add(root)
            root = direct_merge[root]
        if root != tid:
            id_remap[tid] = root

    if not id_remap:
        return {}

    for f_idx, ents in zip(seg_frame_indices, seg_frames_entities):
        for ent in ents:
            if ent.track_id in id_remap:
                old_tid = ent.track_id
                new_tid = id_remap[old_tid]
                ent.track_id = new_tid
                if torso_features is not None and (f_idx, old_tid) in torso_features:
                    feat = torso_features.pop((f_idx, old_tid))
                    torso_features.setdefault((f_idx, new_tid), feat)

    return id_remap


def filter_ball_outliers(
    frames_entities: list[list[TrackedEntity]],
    max_jump_px_per_frame: float = 95.0,
    isolated_min_conf: float = 0.45,
    neighbor_window_frames: int = 15,
    segment_ids: list[int] | None = None,
) -> list[list[TrackedEntity]]:
    """Remove physically implausible ball detections (isolated spikes or huge teleports).

    When ``segment_ids`` is provided, detections are compared strictly within the same segment.
    """
    if max_jump_px_per_frame <= 0 or len(frames_entities) < 2:
        return frames_entities
    if segment_ids is not None and len(segment_ids) != len(frames_entities):
        raise ValueError("segment_ids must have the same length as frames_entities")

    ball_entries: list[tuple[int, int, TrackedEntity, np.ndarray]] = []
    for f_idx, ents in enumerate(frames_entities):
        for e_idx, ent in enumerate(ents):
            if ent.role == "ball":
                cx = 0.5 * (ent.xyxy[0] + ent.xyxy[2])
                cy = 0.5 * (ent.xyxy[1] + ent.xyxy[3])
                ball_entries.append((f_idx, e_idx, ent, np.array([cx, cy], dtype=np.float32)))
                break

    if len(ball_entries) < 2:
        return frames_entities

    drop_frames: set[int] = set()
    for i, (f_cur, _, ent_cur, pos_cur) in enumerate(ball_entries):
        cur_seg = segment_ids[f_cur] if segment_ids is not None else None
        has_close_neighbor = False
        for j, (f_oth, _, _, pos_oth) in enumerate(ball_entries):
            if i == j:
                continue
            if segment_ids is not None and segment_ids[f_oth] != cur_seg:
                continue
            df = abs(f_cur - f_oth)
            if df == 0 or df > neighbor_window_frames:
                continue
            dist = float(np.linalg.norm(pos_cur - pos_oth))
            if dist <= max_jump_px_per_frame * df:
                has_close_neighbor = True
                break
        if not has_close_neighbor and ent_cur.confidence < isolated_min_conf:
            drop_frames.add(f_cur)

    if drop_frames:
        for f_idx in drop_frames:
            frames_entities[f_idx] = [e for e in frames_entities[f_idx] if e.role != "ball"]

    return frames_entities


def _bbox_center(xyxy: tuple[float, float, float, float]) -> np.ndarray:
    return np.array([0.5 * (xyxy[0] + xyxy[2]), 0.5 * (xyxy[1] + xyxy[3])], dtype=np.float32)


def interpolate_ball_tracks(
    frames_entities: list[list[TrackedEntity]],
    max_gap: int = 6,
    max_jump_px_per_frame: float | None = None,
    max_total_dist_px: float | None = None,
    segment_ids: list[int] | None = None,
) -> list[list[TrackedEntity]]:
    """Linearly interpolate missing ball detections across short frame gaps.

    Enforces optional per-frame speed and total displacement limits and strictly
    avoids interpolating across segment boundaries when ``segment_ids`` is given.
    """
    if max_gap <= 0 or len(frames_entities) < 3:
        return frames_entities
    if segment_ids is not None and len(segment_ids) != len(frames_entities):
        raise ValueError("segment_ids must have the same length as frames_entities")

    ball_by_frame: dict[int, TrackedEntity] = {}
    for f_idx, ents in enumerate(frames_entities):
        for ent in ents:
            if ent.role == "ball":
                ball_by_frame[f_idx] = ent
                break

    known_indices = sorted(ball_by_frame.keys())
    for prev_f, next_f in itertools.pairwise(known_indices):
        if segment_ids is not None and segment_ids[prev_f] != segment_ids[next_f]:
            continue
        gap = next_f - prev_f - 1
        if not (1 <= gap <= max_gap):
            continue

        prev_ball = ball_by_frame[prev_f]
        next_ball = ball_by_frame[next_f]
        dist = float(np.linalg.norm(_bbox_center(next_ball.xyxy) - _bbox_center(prev_ball.xyxy)))
        frame_span = next_f - prev_f
        if (
            max_jump_px_per_frame is not None
            and max_jump_px_per_frame > 0
            and dist > max_jump_px_per_frame * frame_span
        ):
            continue
        if (
            max_total_dist_px is not None
            and max_total_dist_px > 0
            and dist > max_total_dist_px
        ):
            continue

        b0 = np.array(prev_ball.xyxy, dtype=np.float32)
        b1 = np.array(next_ball.xyxy, dtype=np.float32)
        conf = min(prev_ball.confidence, next_ball.confidence) * 0.8
        for step in range(1, gap + 1):
            alpha = step / float(gap + 1)
            interp_box = (1.0 - alpha) * b0 + alpha * b1
            frames_entities[prev_f + step].append(
                TrackedEntity(
                    track_id=-1,
                    role="ball",
                    xyxy=(
                        float(interp_box[0]),
                        float(interp_box[1]),
                        float(interp_box[2]),
                        float(interp_box[3]),
                    ),
                    confidence=float(conf),
                    is_interpolated=True,
                )
            )

    return frames_entities
