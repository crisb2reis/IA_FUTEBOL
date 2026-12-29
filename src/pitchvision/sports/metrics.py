"""Physical and tactical football analytics computed from 2D pitch coordinates (105m x 68m).

Note:
    Metrics derived from monocular broadcast video are estimates whose accuracy depends
    directly on camera framing, homography calibration quality, and tracking continuity.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from pitchvision.config import AnalyticsConfig

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

PHYSICAL_ACCURACY_DISCLAIMER = (
    "Métricas físicas estimadas a partir de vídeo monocular; a precisão depende da "
    "qualidade da calibração de homografia, enquadramento da câmera e continuidade do tracking."
)


def _records_to_df(records: list[Any] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(records, pd.DataFrame):
        return records
    if not records:
        return pd.DataFrame()
    first = records[0]
    if isinstance(first, dict):
        return pd.DataFrame(records)
    return pd.DataFrame([asdict(r) for r in records])


def _valid_projected_players(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "x_2d" not in df.columns or "y_2d" not in df.columns:
        return df.iloc[0:0]
    mask = (
        df["role"].isin(["player", "goalkeeper"])
        & df["x_2d"].notna()
        & df["y_2d"].notna()
    )
    if "homography_valid" in df.columns:
        mask = mask & df["homography_valid"].astype(bool)
    return df[mask].copy()


def _accepted_steps(
    ts: np.ndarray, xs: np.ndarray, ys: np.ndarray, cfg: AnalyticsConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply the step rule to one track ordered by frame.

    Returns ``(dist, dt, speed, accel, keep)``, one entry per step between consecutive frames.
    A step is kept when its time gap is in ``(1e-3, max_step_gap_s]``, its speed is at most
    ``max_speed_mps`` and its acceleration against the previous step is at most
    ``max_accel_mps2`` in absolute value. Acceleration is only defined when both the step and
    the previous step pass the gap and speed checks (``NaN`` otherwise).
    """
    dt = np.diff(ts)
    dist = np.hypot(np.diff(xs), np.diff(ys))
    candidate = (dt > 1e-3) & (dt <= cfg.max_step_gap_s)
    speed = np.where(candidate, dist / np.where(candidate, dt, 1.0), 0.0)
    candidate &= speed <= cfg.max_speed_mps

    accel = np.full(len(dt), np.nan, dtype=np.float64)
    keep = candidate.copy()
    if len(dt) >= 2:
        both = candidate[1:] & candidate[:-1]
        acc_dt = np.maximum(0.5 * (dt[1:] + dt[:-1]), 1e-3)
        accel[1:] = np.where(both, (speed[1:] - speed[:-1]) / acc_dt, np.nan)
        implausible = np.zeros(len(dt), dtype=bool)
        implausible[1:] = both & (np.abs(np.nan_to_num(accel[1:])) > cfg.max_accel_mps2)
        keep &= ~implausible
    return dist, dt, speed, accel, keep


@dataclass(frozen=True)
class TrackSteps:
    """Step samples of one (segment, track) pair, as produced by ``iter_track_steps``."""

    segment_id: int
    track_id: int
    team_id: int
    samples: int
    start_s: np.ndarray
    dist_m: np.ndarray
    dt_s: np.ndarray
    speed_mps: np.ndarray
    accel_mps2: np.ndarray
    keep: np.ndarray


def iter_track_steps(players: pd.DataFrame, cfg: AnalyticsConfig) -> Iterator[TrackSteps]:
    """Yield the step samples of every (segment, track) with at least two frames.

    This is the single place where the step rule of ``_accepted_steps`` is applied. Physical
    metrics, velocity estimation and speed-band load all read from here.
    """
    players = players.sort_values(["segment_id", "track_id", "frame_id"])
    for (seg_id, tid), grp in players.groupby(["segment_id", "track_id"]):
        if len(grp) < 2:
            continue
        ts = grp["timestamp_s"].to_numpy(dtype=np.float64)
        xs = grp["x_2d"].to_numpy(dtype=np.float64)
        ys = grp["y_2d"].to_numpy(dtype=np.float64)
        team_vals = grp["team_id"].to_numpy(dtype=np.int64)
        valid_teams = team_vals[np.isin(team_vals, [0, 1])]
        team_id = int(np.bincount(valid_teams).argmax()) if len(valid_teams) > 0 else -1

        dist, dt, speed, accel, keep = _accepted_steps(ts, xs, ys, cfg)
        yield TrackSteps(
            segment_id=int(seg_id),
            track_id=int(tid),
            team_id=team_id,
            samples=len(grp),
            start_s=ts[:-1],
            dist_m=dist,
            dt_s=dt,
            speed_mps=speed,
            accel_mps2=accel,
            keep=keep,
        )


def _estimate_velocities(
    player_df: pd.DataFrame, config: AnalyticsConfig | None = None
) -> pd.DataFrame:
    """Estimate per-frame velocity vectors ``(vx, vy, speed)`` per (segment, track).

    Each value is the finite difference between the position of a frame and the previous valid
    frame of the same track, divided by their time gap. No smoothing is applied. Steps rejected
    by the step rule of ``_accepted_steps`` get zero velocity.
    """
    cfg = config or AnalyticsConfig()
    if player_df.empty:
        return player_df.assign(vx=np.nan, vy=np.nan, speed_mps=np.nan)

    work = player_df.sort_values(["segment_id", "track_id", "frame_id"]).copy()
    vx_arr = np.zeros(len(work), dtype=np.float64)
    vy_arr = np.zeros(len(work), dtype=np.float64)
    spd_arr = np.zeros(len(work), dtype=np.float64)

    for idx in work.groupby(["segment_id", "track_id"]).groups.values():
        pos_idx = np.array([work.index.get_loc(i) for i in idx], dtype=np.int64)
        if len(pos_idx) < 2:
            continue
        ts = work["timestamp_s"].to_numpy(dtype=np.float64)[pos_idx]
        xs = work["x_2d"].to_numpy(dtype=np.float64)[pos_idx]
        ys = work["y_2d"].to_numpy(dtype=np.float64)[pos_idx]

        _, dt, speed, _, keep = _accepted_steps(ts, xs, ys, cfg)
        safe_dt = np.where(keep, dt, 1.0)
        vx_step = np.where(keep, np.diff(xs) / safe_dt, 0.0)
        vy_step = np.where(keep, np.diff(ys) / safe_dt, 0.0)
        spd_step = np.where(keep, speed, 0.0)

        vx_arr[pos_idx[1:]] = vx_step
        vy_arr[pos_idx[1:]] = vy_step
        spd_arr[pos_idx[1:]] = spd_step

    work["vx"] = vx_arr
    work["vy"] = vy_arr
    work["speed_mps"] = spd_arr
    return work


def compute_physical_metrics(
    records: list[Any] | pd.DataFrame,
    config: AnalyticsConfig | None = None,
) -> dict[str, Any]:
    """Compute distance, speed, sprint peaks, and acceleration per player/segment.

    Steps are filtered by ``_accepted_steps``: steps outside ``max_step_gap_s`` or faster than
    ``max_speed_mps`` are discarded, and so are steps whose absolute acceleration against the
    previous step exceeds ``max_accel_mps2``. Discarded steps count toward neither distance,
    speed, sprint nor acceleration, and they break a sprint block. Calculations never cross
    segment boundaries.
    """
    cfg = config or AnalyticsConfig()
    df = _records_to_df(records)
    players = _valid_projected_players(df)
    if players.empty:
        return {
            "disclaimer": PHYSICAL_ACCURACY_DISCLAIMER,
            "sprint_threshold_mps": cfg.sprint_threshold_mps,
            "total_distance_m": 0.0,
            "max_speed_mps": 0.0,
            "max_accel_mps2": 0.0,
            "team_distance_m": {"team_0": 0.0, "team_1": 0.0},
            "players": [],
        }

    player_stats: list[dict[str, Any]] = []
    team_dist = {0: 0.0, 1: 0.0}
    total_distance = 0.0
    global_max_speed = 0.0
    global_max_accel = 0.0

    for steps in iter_track_steps(players, cfg):
        keep = steps.keep
        if not np.any(keep):
            continue

        kept_dists = steps.dist_m[keep]
        kept_speeds = steps.speed_mps[keep]
        kept_dt = steps.dt_s[keep]

        dist_m = float(np.sum(kept_dists))
        avg_speed = float(dist_m / max(1e-6, float(np.sum(kept_dt))))
        max_speed = float(np.max(kept_speeds))

        sprint_mask = keep & (steps.speed_mps >= cfg.sprint_threshold_mps)
        sprint_dist = float(np.sum(steps.dist_m[sprint_mask]))
        # A sprint block continues only while the next step exists and is a kept sprint step,
        # so a discarded step between two sprints starts a new block.
        sprint_count = int(np.sum(np.diff(np.concatenate(([0], sprint_mask.astype(int)))) == 1))

        accel_known = keep & np.isfinite(steps.accel_mps2)
        max_accel = float(np.max(np.abs(steps.accel_mps2[accel_known]))) if np.any(accel_known) else 0.0

        total_distance += dist_m
        global_max_speed = max(global_max_speed, max_speed)
        global_max_accel = max(global_max_accel, max_accel)
        if steps.team_id in team_dist:
            team_dist[steps.team_id] += dist_m

        player_stats.append(
            {
                "segment_id": steps.segment_id,
                "track_id": steps.track_id,
                "team_id": steps.team_id,
                "samples": steps.samples,
                "distance_m": round(dist_m, 2),
                "avg_speed_mps": round(avg_speed, 2),
                "max_speed_mps": round(max_speed, 2),
                "sprint_count": sprint_count,
                "sprint_distance_m": round(sprint_dist, 2),
                "max_accel_mps2": round(max_accel, 2),
            }
        )

    player_stats.sort(key=lambda item: item["distance_m"], reverse=True)
    return {
        "disclaimer": PHYSICAL_ACCURACY_DISCLAIMER,
        "sprint_threshold_mps": cfg.sprint_threshold_mps,
        "total_distance_m": round(total_distance, 2),
        "max_speed_mps": round(global_max_speed, 2),
        "max_accel_mps2": round(global_max_accel, 2),
        "team_distance_m": {
            "team_0": round(team_dist[0], 2),
            "team_1": round(team_dist[1], 2),
        },
        "players": player_stats,
    }


def compute_pitch_control(
    records: list[Any] | pd.DataFrame,
    grid_shape: tuple[int, int] = (16, 10),
    pitch_length_m: float = PITCH_LENGTH_M,
    pitch_width_m: float = PITCH_WIDTH_M,
    reaction_time_s: float = 0.7,
    max_speed_mps: float = 8.0,
    temperature_s: float = 0.45,
    config: AnalyticsConfig | None = None,
) -> dict[str, Any] | None:
    """Estimate mean space control share for Team 0 vs Team 1 across a 2D pitch grid."""
    df = _records_to_df(records)
    players = _valid_projected_players(df)
    players = players[players["team_id"].isin([0, 1])]
    if players.empty:
        return None

    with_vel = _estimate_velocities(players, config)
    nx, ny = max(2, int(grid_shape[0])), max(2, int(grid_shape[1]))
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * (pitch_length_m / nx)
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * (pitch_width_m / ny)
    gx, gy = np.meshgrid(xs, ys)  # shape (ny, nx)
    grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=1)  # (G, 2)

    accum_prob = np.zeros((ny * nx,), dtype=np.float64)
    used_frames = 0

    for _, grp in with_vel.groupby("frame_id"):
        t0 = grp[grp["team_id"] == 0]
        t1 = grp[grp["team_id"] == 1]
        if t0.empty or t1.empty:
            continue

        def _min_tti(sub: pd.DataFrame) -> np.ndarray:
            pos = sub[["x_2d", "y_2d"]].to_numpy(dtype=np.float64)
            vel = sub[["vx", "vy"]].to_numpy(dtype=np.float64)
            # Project player position ahead during reaction time
            lead_pos = pos + vel * reaction_time_s
            dists = np.linalg.norm(grid_pts[:, None, :] - lead_pos[None, :, :], axis=2)
            tti = reaction_time_s + dists / max(1.0, max_speed_mps)
            return np.min(tti, axis=1)

        tti0 = _min_tti(t0)
        tti1 = _min_tti(t1)
        logit = np.clip((tti1 - tti0) / max(0.05, temperature_s), -20.0, 20.0)
        prob_t0 = 1.0 / (1.0 + np.exp(-logit))
        accum_prob += prob_t0
        used_frames += 1

    if used_frames == 0:
        return None

    mean_prob = accum_prob / float(used_frames)
    t0_mask = mean_prob > 0.55
    t1_mask = mean_prob < 0.45
    contested_mask = ~(t0_mask | t1_mask)
    total_cells = float(mean_prob.size)

    grid_2d = np.round(mean_prob.reshape(ny, nx), 3).tolist()
    return {
        "frames_evaluated": used_frames,
        "grid_shape": [nx, ny],
        "team_0_pct": round(100.0 * float(np.mean(mean_prob)), 1),
        "team_1_pct": round(100.0 * float(1.0 - np.mean(mean_prob)), 1),
        "team_0_dominant_pct": round(100.0 * float(np.sum(t0_mask)) / total_cells, 1),
        "team_1_dominant_pct": round(100.0 * float(np.sum(t1_mask)) / total_cells, 1),
        "contested_pct": round(100.0 * float(np.sum(contested_mask)) / total_cells, 1),
        "team_0_grid": grid_2d,
    }


def compute_shape_and_zones(
    records: list[Any] | pd.DataFrame,
    pitch_length_m: float = PITCH_LENGTH_M,
) -> dict[str, Any]:
    """Compute team block width, depth/length, compactness area, and pitch-third occupancy."""
    df = _records_to_df(records)
    players = _valid_projected_players(df)
    players = players[(players["role"] == "player") & (players["team_id"].isin([0, 1]))]
    result: dict[str, Any] = {}

    third_len = pitch_length_m / 3.0
    # Players projected outside the pitch (spectators, extrapolated homography) would stretch
    # the block extent to absurd values; they are excluded from the shape metrics.
    on_pitch = (
        players["x_2d"].between(0.0, pitch_length_m) & players["y_2d"].between(0.0, PITCH_WIDTH_M)
    )
    players = players[on_pitch]
    for team_id in (0, 1):
        tdf = players[players["team_id"] == team_id]
        if tdf.empty:
            result[f"team_{team_id}"] = None
            continue

        widths: list[float] = []
        lengths: list[float] = []
        areas: list[float] = []
        cx_list: list[float] = []
        cy_list: list[float] = []

        for _, grp in tdf.groupby("frame_id"):
            if len(grp) < 2:
                continue
            xs = grp["x_2d"].to_numpy(dtype=np.float64)
            ys = grp["y_2d"].to_numpy(dtype=np.float64)
            length_m = float(np.max(xs) - np.min(xs))
            width_m = float(np.max(ys) - np.min(ys))
            lengths.append(length_m)
            widths.append(width_m)
            areas.append(length_m * width_m)
            cx_list.append(float(np.mean(xs)))
            cy_list.append(float(np.mean(ys)))

        all_x = tdf["x_2d"].to_numpy(dtype=np.float64)
        total_obs = float(max(1, len(all_x)))
        low = int(np.sum(all_x < third_len))
        mid = int(np.sum((all_x >= third_len) & (all_x < 2.0 * third_len)))
        high = int(np.sum(all_x >= 2.0 * third_len))

        result[f"team_{team_id}"] = {
            "frames_evaluated": len(widths),
            "avg_length_m": round(float(np.mean(lengths)), 2) if lengths else 0.0,
            "avg_width_m": round(float(np.mean(widths)), 2) if widths else 0.0,
            "avg_compactness_area_m2": round(float(np.mean(areas)), 1) if areas else 0.0,
            "centroid_x_m": round(float(np.mean(cx_list)), 2) if cx_list else round(float(np.mean(all_x)), 2),
            "centroid_y_m": round(float(np.mean(cy_list)), 2) if cy_list else round(float(tdf["y_2d"].mean()), 2),
            "thirds_pct": {
                "x_0_35": round(100.0 * low / total_obs, 1),
                "x_35_70": round(100.0 * mid / total_obs, 1),
                "x_70_105": round(100.0 * high / total_obs, 1),
            },
        }
    return result


def build_xt_surface(grid_shape: tuple[int, int] = (12, 8)) -> np.ndarray:
    """Create a smooth simplified Expected Threat (xT) grid oriented left-to-right."""
    nx, ny = max(2, int(grid_shape[0])), max(2, int(grid_shape[1]))
    x_norm = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    y_norm = (np.arange(ny, dtype=np.float64) + 0.5) / ny
    gx, gy = np.meshgrid(x_norm, y_norm)
    # Exponential progression toward opponent goal weighted toward the central corridor
    center_factor = np.exp(-((gy - 0.5) / 0.34) ** 2)
    progression = 0.004 + 0.24 * (gx ** 3.2) * (0.45 + 0.55 * center_factor)
    return np.clip(progression, 0.001, 0.35)


def _lookup_xt(
    x_m: float,
    y_m: float,
    xt_grid: np.ndarray,
    pitch_length_m: float = PITCH_LENGTH_M,
    pitch_width_m: float = PITCH_WIDTH_M,
    mirror_x: bool = False,
) -> float:
    ny, nx = xt_grid.shape
    x_eff = (pitch_length_m - x_m) if mirror_x else x_m
    ix = int(np.clip(x_eff / pitch_length_m * nx, 0, nx - 1))
    iy = int(np.clip(y_m / pitch_width_m * ny, 0, ny - 1))
    return float(xt_grid[iy, ix])


def compute_xt_metrics(
    records: list[Any] | pd.DataFrame,
    grid_shape: tuple[int, int] = (12, 8),
    pitch_length_m: float = PITCH_LENGTH_M,
    pitch_width_m: float = PITCH_WIDTH_M,
) -> dict[str, Any] | None:
    """Compute simplified xT/EPV ball progression metrics per team (within segments)."""
    df = _records_to_df(records)
    if df.empty or "x_2d" not in df.columns or "y_2d" not in df.columns:
        return None

    ball_df = df[(df["role"] == "ball") & df["x_2d"].notna() & df["y_2d"].notna()].sort_values(
        ["segment_id", "frame_id"]
    )
    if ball_df.empty:
        return None

    player_df = _valid_projected_players(df)
    player_df = player_df[player_df["team_id"].isin([0, 1])]
    players_by_frame = {fid: grp for fid, grp in player_df.groupby("frame_id")}

    xt_grid = build_xt_surface(grid_shape)
    team_xt_vals: dict[int, list[float]] = defaultdict(list)
    team_xt_net: dict[int, float] = {0: 0.0, 1: 0.0}
    team_xt_pos: dict[int, float] = {0: 0.0, 1: 0.0}
    progressions: dict[int, int] = {0: 0, 1: 0}

    prev_state: tuple[int, int, float, float, int] | None = None
    for row in ball_df.itertuples(index=False):
        seg_id = int(row.segment_id)
        fid = int(row.frame_id)
        bx, by = float(row.x_2d), float(row.y_2d)

        owner = -1
        pgrp = players_by_frame.get(fid)
        if pgrp is not None and not pgrp.empty:
            dists = np.hypot(pgrp["x_2d"].to_numpy() - bx, pgrp["y_2d"].to_numpy() - by)
            idx_min = int(np.argmin(dists))
            if float(dists[idx_min]) <= 6.0:
                owner = int(pgrp.iloc[idx_min]["team_id"])

        if owner in (0, 1):
            mirror = owner == 1  # Team 0 assumed left->right, Team 1 right->left
            cur_xt = _lookup_xt(bx, by, xt_grid, pitch_length_m, pitch_width_m, mirror_x=mirror)
            team_xt_vals[owner].append(cur_xt)
            if (
                prev_state is not None
                and prev_state[0] == seg_id
                and prev_state[4] == owner
                and 0 < (fid - prev_state[1]) <= 10
            ):
                prev_xt = _lookup_xt(
                    prev_state[2], prev_state[3], xt_grid, pitch_length_m, pitch_width_m, mirror_x=mirror
                )
                delta = cur_xt - prev_xt
                team_xt_net[owner] += delta
                if delta > 0.0:
                    team_xt_pos[owner] += delta
                    progressions[owner] += 1

        prev_state = (seg_id, fid, bx, by, owner)

    if not team_xt_vals[0] and not team_xt_vals[1]:
        return None

    return {
        "status": "simplified_model",
        "grid_shape": [int(grid_shape[0]), int(grid_shape[1])],
        "assumption": "team_0 attacks left-to-right (x->105m); team_1 attacks right-to-left (x->0m)",
        "team_0": {
            "frames_with_possession": len(team_xt_vals[0]),
            "mean_xt": round(float(np.mean(team_xt_vals[0])), 4) if team_xt_vals[0] else 0.0,
            "max_xt": round(float(np.max(team_xt_vals[0])), 4) if team_xt_vals[0] else 0.0,
            "xt_net_delta": round(team_xt_net[0], 4),
            "xt_positive_gain": round(team_xt_pos[0], 4),
            "progression_steps": progressions[0],
        },
        "team_1": {
            "frames_with_possession": len(team_xt_vals[1]),
            "mean_xt": round(float(np.mean(team_xt_vals[1])), 4) if team_xt_vals[1] else 0.0,
            "max_xt": round(float(np.max(team_xt_vals[1])), 4) if team_xt_vals[1] else 0.0,
            "xt_net_delta": round(team_xt_net[1], 4),
            "xt_positive_gain": round(team_xt_pos[1], 4),
            "progression_steps": progressions[1],
        },
    }


def compute_sports_analytics(
    records: list[Any] | pd.DataFrame,
    config: AnalyticsConfig | None = None,
) -> dict[str, Any]:
    """Compute configured physical and tactical analytics bundle for summary export."""
    cfg = config or AnalyticsConfig()
    df = _records_to_df(records)
    bundle: dict[str, Any] = {}
    if cfg.enable_physical_metrics:
        from pitchvision.sports.load import compute_load_by_situation

        from pitchvision.sports.heatmap import compute_heatmap

        bundle["physical"] = compute_physical_metrics(df, config=cfg)
        bundle["load"] = compute_load_by_situation(df, config=cfg)
        bundle["heatmap"] = compute_heatmap(df)
    if cfg.enable_pitch_control:
        bundle["pitch_control"] = compute_pitch_control(
            df, grid_shape=cfg.pitch_control_grid, config=cfg
        )
    if cfg.enable_shape_metrics:
        bundle["shape_and_zones"] = compute_shape_and_zones(df)
    if cfg.enable_xt_metrics:
        bundle["expected_threat"] = compute_xt_metrics(df, grid_shape=cfg.xt_grid_shape)
    return bundle
