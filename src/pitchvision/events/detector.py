"""Temporal football event detection from 2D player and ball trajectories."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from pitchvision.config import EventsConfig

ReviewStatus = Literal["unreviewed", "validated", "rejected"]
EventType = Literal["pass", "pass_incomplete", "shot", "goal", "recovery", "turnover"]

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
GOAL_Y_MIN_M = (PITCH_WIDTH_M - 7.32) / 2.0
GOAL_Y_MAX_M = (PITCH_WIDTH_M + 7.32) / 2.0


@dataclass
class MatchEvent:
    """Structured temporal event ready for analyst review."""

    event_id: int
    segment_id: int
    frame_id: int
    timestamp_s: float
    event_type: EventType
    team_id: int
    actor_track_id: int | None
    target_track_id: int | None
    position_m: dict[str, float]
    confidence: float
    review_status: ReviewStatus = "unreviewed"
    end_position_m: dict[str, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_df(records: list[Any] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(records, pd.DataFrame):
        return records
    if not records:
        return pd.DataFrame()
    if isinstance(records[0], dict):
        return pd.DataFrame(records)
    return pd.DataFrame([asdict(r) for r in records])


def _goal_center_for_team(team_id: int) -> tuple[float, float]:
    # Assumption: Team 0 attacks left->right (x=105), Team 1 attacks right->left (x=0)
    return (PITCH_LENGTH_M if team_id == 0 else 0.0, PITCH_WIDTH_M / 2.0)


def _is_progressive(start_x: float, end_x: float, team_id: int, min_gain_m: float = 10.0) -> bool:
    gain = (end_x - start_x) if team_id == 0 else (start_x - end_x)
    return gain >= min_gain_m


def shot_on_target(
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    team_id: int,
) -> bool | None:
    """Return True when the ball path from ``start_xy`` to ``end_xy`` reaches the goal mouth.

    The path is extended beyond ``end_xy`` until it crosses the attacked goal line. Returns
    ``None`` when the path does not head towards that goal line, so no verdict can be given.
    """
    goal_x = PITCH_LENGTH_M if team_id == 0 else 0.0
    px, py = start_xy
    bx, by = end_xy
    dx = bx - px
    if abs(dx) < 1e-6:
        return None
    t = (goal_x - px) / dx
    if t <= 0.0:
        return None
    y_at_goal_line = py + t * (by - py)
    return GOAL_Y_MIN_M <= y_at_goal_line <= GOAL_Y_MAX_M


def detect_match_events(
    records: list[Any] | pd.DataFrame,
    config: EventsConfig | None = None,
) -> list[MatchEvent]:
    """Detect passes, turnovers, recoveries, shots, and goals within each continuous segment."""
    cfg = config or EventsConfig()
    df = _to_df(records)
    if df.empty or "x_2d" not in df.columns or "y_2d" not in df.columns:
        return []

    valid_mask = df["x_2d"].notna() & df["y_2d"].notna()
    if "homography_valid" in df.columns:
        valid_mask = valid_mask & df["homography_valid"].astype(bool)
    df = df[valid_mask].copy()
    if df.empty:
        return []

    ball_df = df[df["role"] == "ball"].sort_values(["segment_id", "frame_id"])
    player_df = df[df["role"].isin(["player", "goalkeeper"]) & df["team_id"].isin([0, 1])]
    if ball_df.empty or player_df.empty:
        return []

    players_by_key = {
        (int(seg_id), int(fid)): grp for (seg_id, fid), grp in player_df.groupby(["segment_id", "frame_id"])
    }

    events: list[MatchEvent] = []
    next_event_id = 1

    for seg_id, seg_ball in ball_df.groupby("segment_id"):
        seg_id_int = int(seg_id)
        last_owner: tuple[int, int, int, float, float, float] | None = None
        # (frame_id, team_id, track_id, timestamp_s, x, y)
        prev_ball: tuple[int, float, float, float] | None = None
        last_shot_frame = -10_000

        for row in seg_ball.itertuples(index=False):
            fid = int(row.frame_id)
            ts = float(row.timestamp_s)
            bx = float(row.x_2d)
            by = float(row.y_2d)

            # Check shot / goal kinematics relative to previous ball frame
            if prev_ball is not None:
                dt = ts - prev_ball[1]
                if 1e-3 < dt <= 1.0:
                    vx = (bx - prev_ball[2]) / dt
                    vy = (by - prev_ball[3]) / dt
                    speed = float(np.hypot(vx, vy))
                    if speed >= cfg.min_shot_speed_mps and (fid - last_shot_frame) >= cfg.shot_cooldown_frames:
                        team_hint = last_owner[1] if last_owner is not None else (0 if vx > 0 else 1)
                        gx, gy = _goal_center_for_team(team_hint)
                        to_goal = np.array([gx - prev_ball[2], gy - prev_ball[3]], dtype=np.float64)
                        vel = np.array([vx, vy], dtype=np.float64)
                        norm_g = float(np.linalg.norm(to_goal))
                        cos_angle = float(np.dot(vel, to_goal) / max(1e-6, speed * norm_g))
                        dist_to_goal = norm_g
                        if cos_angle >= 0.70 and dist_to_goal <= 45.0:
                            is_goal = (
                                ((team_hint == 0 and bx >= PITCH_LENGTH_M - 0.5) or (team_hint == 1 and bx <= 0.5))
                                and (GOAL_Y_MIN_M - 1.5 <= by <= GOAL_Y_MAX_M + 1.5)
                            )
                            conf = min(0.95, max(0.35, 0.45 + 0.35 * cos_angle))
                            events.append(
                                MatchEvent(
                                    event_id=next_event_id,
                                    segment_id=seg_id_int,
                                    frame_id=fid,
                                    timestamp_s=round(ts, 3),
                                    event_type="goal" if is_goal else "shot",
                                    team_id=team_hint,
                                    actor_track_id=last_owner[2] if last_owner is not None else None,
                                    target_track_id=None,
                                    position_m={"x": round(prev_ball[2], 2), "y": round(prev_ball[3], 2)},
                                    end_position_m={"x": round(bx, 2), "y": round(by, 2)},
                                    confidence=round(conf, 3),
                                    metadata={
                                        "ball_speed_mps": round(speed, 2),
                                        "distance_to_goal_m": round(dist_to_goal, 2),
                                        "on_target": True if is_goal else shot_on_target(
                                            (prev_ball[2], prev_ball[3]), (bx, by), team_hint
                                        ),
                                    },
                                )
                            )
                            next_event_id += 1
                            last_shot_frame = fid

            prev_ball = (fid, ts, bx, by)

            pgrp = players_by_key.get((seg_id_int, fid))
            if pgrp is None or pgrp.empty:
                continue
            dists = np.hypot(pgrp["x_2d"].to_numpy() - bx, pgrp["y_2d"].to_numpy() - by)
            min_idx = int(np.argmin(dists))
            min_dist = float(dists[min_idx])
            if min_dist > cfg.control_radius_m:
                continue

            ctrl = pgrp.iloc[min_idx]
            cur_team = int(ctrl["team_id"])
            cur_tid = int(ctrl["track_id"])

            if last_owner is not None:
                prev_fid, prev_team, prev_tid, prev_ts, prev_x, prev_y = last_owner
                travel_m = float(np.hypot(bx - prev_x, by - prev_y))
                gap_s = ts - prev_ts
                if cur_team == prev_team and cur_tid != prev_tid and travel_m >= cfg.min_pass_dist_m and gap_s <= cfg.max_pass_duration_s:
                    conf = float(np.clip(0.85 - 0.08 * min_dist, 0.35, 0.95))
                    events.append(
                        MatchEvent(
                            event_id=next_event_id,
                            segment_id=seg_id_int,
                            frame_id=prev_fid,
                            timestamp_s=round(prev_ts, 3),
                            event_type="pass",
                            team_id=cur_team,
                            actor_track_id=prev_tid,
                            target_track_id=cur_tid,
                            position_m={"x": round(prev_x, 2), "y": round(prev_y, 2)},
                            end_position_m={"x": round(bx, 2), "y": round(by, 2)},
                            confidence=round(conf, 3),
                            metadata={
                                "distance_m": round(travel_m, 2),
                                "duration_s": round(gap_s, 3),
                                "progressive": _is_progressive(prev_x, bx, cur_team),
                            },
                        )
                    )
                    next_event_id += 1
                elif cur_team != prev_team and gap_s <= cfg.max_pass_duration_s:
                    conf = float(np.clip(0.80 - 0.06 * min_dist, 0.35, 0.92))
                    if travel_m >= cfg.min_pass_dist_m:
                        events.append(
                            MatchEvent(
                                event_id=next_event_id,
                                segment_id=seg_id_int,
                                frame_id=prev_fid,
                                timestamp_s=round(prev_ts, 3),
                                event_type="pass_incomplete",
                                team_id=prev_team,
                                actor_track_id=prev_tid,
                                target_track_id=None,
                                position_m={"x": round(prev_x, 2), "y": round(prev_y, 2)},
                                end_position_m={"x": round(bx, 2), "y": round(by, 2)},
                                confidence=round(conf * 0.9, 3),
                                metadata={"distance_m": round(travel_m, 2)},
                            )
                        )
                        next_event_id += 1
                    events.append(
                        MatchEvent(
                            event_id=next_event_id,
                            segment_id=seg_id_int,
                            frame_id=fid,
                            timestamp_s=round(ts, 3),
                            event_type="turnover",
                            team_id=prev_team,
                            actor_track_id=prev_tid,
                            target_track_id=cur_tid,
                            position_m={"x": round(bx, 2), "y": round(by, 2)},
                            confidence=round(conf, 3),
                        )
                    )
                    next_event_id += 1
                    events.append(
                        MatchEvent(
                            event_id=next_event_id,
                            segment_id=seg_id_int,
                            frame_id=fid,
                            timestamp_s=round(ts, 3),
                            event_type="recovery",
                            team_id=cur_team,
                            actor_track_id=cur_tid,
                            target_track_id=prev_tid,
                            position_m={"x": round(bx, 2), "y": round(by, 2)},
                            confidence=round(conf, 3),
                        )
                    )
                    next_event_id += 1

            last_owner = (fid, cur_team, cur_tid, ts, bx, by)

    return events
