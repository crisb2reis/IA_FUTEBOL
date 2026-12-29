"""Structured tracking data export (Parquet + summary JSON)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TrackRecord:
    """Single row of structured tracking output."""

    segment_id: int
    frame_id: int
    timestamp_s: float
    track_id: int
    role: str
    team_id: int
    confidence: float
    is_interpolated: bool
    x1: float
    y1: float
    x2: float
    y2: float
    x_2d: float | None
    y_2d: float | None
    homography_valid: bool
    in_bounds: bool


def write_tracks_parquet(records: list[TrackRecord], output_path: str | Path) -> Path:
    """Persist structured tracking records to Apache Parquet."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if records:
        df = pd.DataFrame([asdict(r) for r in records])
    else:
        df = pd.DataFrame(
            columns=[
                "segment_id",
                "frame_id",
                "timestamp_s",
                "track_id",
                "role",
                "team_id",
                "confidence",
                "is_interpolated",
                "x1",
                "y1",
                "x2",
                "y2",
                "x_2d",
                "y_2d",
                "homography_valid",
                "in_bounds",
            ]
        )
    df.to_parquet(out, index=False)
    return out


def _count_unique_segment_tracks(df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    return len(df[["segment_id", "track_id"]].drop_duplicates())


def compute_calibration_coverage(
    df: pd.DataFrame,
    warn_threshold: float = 0.5,
    frames_per_segment: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Share of processed frames with a valid homography, in total and per segment.

    ``frames_per_segment`` maps segment_id to the number of frames the pipeline processed
    in that segment. It is the denominator: frames with no detected entity write no rows
    in ``df``, so they can only be counted from this mapping.

    When ``frames_per_segment`` is None (old analyses, or reprocessing from parquet) the
    denominator is unknown: ``frames_processed`` and ``coverage`` are None and ``status`` is
    "sem dados". A missing value is never reported as 0%.
    """
    valid_by_segment: dict[int, int] = {}
    if not df.empty and {"segment_id", "frame_id", "homography_valid"}.issubset(df.columns):
        frame_valid = (
            df.assign(_valid=df["homography_valid"].astype(bool))
            .groupby(["segment_id", "frame_id"], sort=True)["_valid"]
            .any()
            .reset_index(name="valid")
        )
        valid_by_segment = {
            int(seg_id): int(n)
            for seg_id, n in frame_valid.groupby("segment_id", sort=True)["valid"].sum().items()
        }

    def _block(n_processed: int | None, n_valid: int) -> dict[str, Any]:
        if n_processed is None or n_processed <= 0:
            return {
                "frames_processed": n_processed,
                "valid_frames": n_valid,
                "coverage": None,
                "status": "sem dados",
            }
        return {
            "frames_processed": n_processed,
            "valid_frames": n_valid,
            "coverage": round(n_valid / n_processed, 4),
            "status": "ok",
        }

    segments: list[dict[str, Any]] = []
    if frames_per_segment is None:
        for seg_id in sorted(valid_by_segment):
            segments.append({"segment_id": seg_id, **_block(None, valid_by_segment[seg_id])})
        total_valid = sum(valid_by_segment.values())
        total = _block(None, total_valid)
    else:
        seg_ids = sorted(set(frames_per_segment) | set(valid_by_segment))
        for seg_id in seg_ids:
            n_processed = int(frames_per_segment.get(seg_id, 0))
            n_valid = valid_by_segment.get(seg_id, 0)
            segments.append({"segment_id": int(seg_id), **_block(n_processed, n_valid)})
        total = _block(
            sum(int(s["frames_processed"]) for s in segments),
            sum(int(s["valid_frames"]) for s in segments),
        )

    low = total["coverage"] is not None and total["coverage"] < warn_threshold
    return {
        "total": total,
        "segments": segments,
        "warn_threshold": float(warn_threshold),
        "low": bool(low),
    }


def compute_summary_metrics(
    records: list[TrackRecord],
    total_segments: int,
    wide_segments: int,
    processed_frames: int,
    min_track_frames: int = 10,
    analytics_config: Any | None = None,
    events_config: Any | None = None,
    calibration_warn_threshold: float = 0.5,
    frames_per_segment: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Compute high-level tactical & pipeline health metrics from track records.

    ``frames_per_segment`` is the processed-frame count per segment (calibration coverage
    denominator). Omit it when unknown; coverage is then reported as "sem dados".
    """
    if not records:
        return {
            "total_segments": total_segments,
            "wide_shot_segments": wide_segments,
            "processed_frames": processed_frames,
            "total_records": 0,
            "unique_player_tracks": 0,
            "raw_player_tracks": 0,
            "median_players_per_frame": 0.0,
            "max_players_per_frame": 0,
            "min_track_frames_threshold": min_track_frames,
            "team_0_tracks": 0,
            "team_1_tracks": 0,
            "ball_detection_rate": 0.0,
            "homography_valid_rate": 0.0,
            "calibration_coverage": compute_calibration_coverage(
                pd.DataFrame(), calibration_warn_threshold, frames_per_segment
            ),
            "team_possession_proxy_pct": None,
        }

    df = pd.DataFrame([asdict(r) for r in records])
    player_df = df[df["role"].isin(["player", "goalkeeper"])]
    ball_df = df[df["role"] == "ball"]

    raw_player_tracks = _count_unique_segment_tracks(player_df)
    effective_min_frames = min(max(1, min_track_frames), max(1, processed_frames // 2))

    if player_df.empty:
        valid_player_df = player_df
        median_players = 0.0
        max_players = 0
    else:
        per_frame_counts = player_df.groupby("frame_id").size()
        median_players = round(float(per_frame_counts.median()), 1)
        max_players = int(per_frame_counts.max())

        track_lengths = player_df.groupby(["segment_id", "track_id"]).size()
        valid_keys = set(track_lengths[track_lengths >= effective_min_frames].index)
        if valid_keys:
            key_index = pd.MultiIndex.from_frame(player_df[["segment_id", "track_id"]])
            valid_player_df = player_df[key_index.isin(valid_keys)]
        else:
            valid_player_df = player_df.iloc[0:0]

    frames_with_ball = ball_df["frame_id"].nunique()
    ball_rate = float(frames_with_ball) / float(max(1, processed_frames))

    frames_valid_h = df[df["homography_valid"]]["frame_id"].nunique()
    h_rate = float(frames_valid_h) / float(max(1, processed_frames))

    possession_proxy = _estimate_possession_proxy(player_df, ball_df)

    summary: dict[str, Any] = {
        "total_segments": int(total_segments),
        "wide_shot_segments": int(wide_segments),
        "processed_frames": int(processed_frames),
        "total_records": len(df),
        "unique_player_tracks": _count_unique_segment_tracks(valid_player_df),
        "raw_player_tracks": raw_player_tracks,
        "median_players_per_frame": median_players,
        "max_players_per_frame": max_players,
        "min_track_frames_threshold": int(effective_min_frames),
        "team_0_tracks": _count_unique_segment_tracks(
            valid_player_df[valid_player_df["team_id"] == 0]
        ),
        "team_1_tracks": _count_unique_segment_tracks(
            valid_player_df[valid_player_df["team_id"] == 1]
        ),
        "ball_detection_rate": round(ball_rate, 4),
        "homography_valid_rate": round(h_rate, 4),
        "calibration_coverage": compute_calibration_coverage(
            df, calibration_warn_threshold, frames_per_segment
        ),
        "team_possession_proxy_pct": possession_proxy,
    }
    if analytics_config is not None:
        from pitchvision.sports.metrics import compute_sports_analytics

        summary["analytics"] = compute_sports_analytics(df, config=analytics_config)
    if events_config is not None and getattr(events_config, "enable_events", False):
        from pitchvision.events.analytics import summarize_events

        summary["events"] = summarize_events(df, config=events_config)
    return summary


def _estimate_possession_proxy(player_df: pd.DataFrame, ball_df: pd.DataFrame) -> dict[str, float] | None:
    """Estimate ball possession % using nearest player to ball in 2D (or pixel) space."""
    if player_df.empty or ball_df.empty:
        return None

    use_2d = bool(
        ball_df["x_2d"].notna().any()
        and player_df["x_2d"].notna().any()
    )

    counts = {0: 0, 1: 0}
    players_by_frame = {fid: grp for fid, grp in player_df.groupby("frame_id")}

    for _, brow in ball_df.iterrows():
        fid = brow["frame_id"]
        pgrp = players_by_frame.get(fid)
        if pgrp is None or pgrp.empty:
            continue

        valid_players = pgrp[pgrp["team_id"].isin([0, 1])]
        if valid_players.empty:
            continue

        if use_2d and pd.notna(brow["x_2d"]) and pd.notna(brow["y_2d"]):
            vp = valid_players.dropna(subset=["x_2d", "y_2d"])
            if vp.empty:
                continue
            dists = np.hypot(vp["x_2d"].to_numpy() - brow["x_2d"], vp["y_2d"].to_numpy() - brow["y_2d"])
            min_idx = int(np.argmin(dists))
            if float(dists[min_idx]) > 6.0:  # ignore when ball is far from any player (>6m)
                continue
            team = int(vp.iloc[min_idx]["team_id"])
            counts[team] += 1
        else:
            bx = 0.5 * (brow["x1"] + brow["x2"])
            by = 0.5 * (brow["y1"] + brow["y2"])
            px = 0.5 * (valid_players["x1"].to_numpy() + valid_players["x2"].to_numpy())
            py = valid_players["y2"].to_numpy()
            dists = np.hypot(px - bx, py - by)
            min_idx = int(np.argmin(dists))
            team = int(valid_players.iloc[min_idx]["team_id"])
            counts[team] += 1

    total = counts[0] + counts[1]
    if total == 0:
        return None
    return {
        "team_0": round(100.0 * counts[0] / total, 1),
        "team_1": round(100.0 * counts[1] / total, 1),
    }


def write_summary_json(summary: dict[str, Any], output_path: str | Path) -> Path:
    """Write summary dictionary as formatted JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return out
