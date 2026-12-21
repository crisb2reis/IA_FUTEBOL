"""Physical load split by speed band and by tactical situation (T3).

Load is reported as the distance and time each player spends in each speed band. When the
coaching staff marks situations (for example "high press" or "transition", given as time
windows), the same breakdown is produced for each situation, so the load can be read as the
cost of a specific way of playing instead of a single match total.

Accuracy follows the same limits as the physical metrics: the values are estimates from
monocular video and depend on homography quality and tracking continuity.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pitchvision.config import AnalyticsConfig
from pitchvision.sports.metrics import PHYSICAL_ACCURACY_DISCLAIMER, _valid_projected_players

BAND_LABELS = ("walk", "jog", "run", "high_intensity", "sprint")
MATCH_SITUATION = "match"


def classify_speed_band(speed_mps: float, edges: tuple[float, ...]) -> str:
    """Return the speed band label for ``speed_mps`` given the ascending ``edges``."""
    for label, upper in zip(BAND_LABELS, edges):
        if speed_mps < upper:
            return label
    return BAND_LABELS[-1]


def _validate_situations(situations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for item in situations:
        label = str(item.get("label", "")).strip()
        if not label:
            raise ValueError("Each situation needs a non-empty 'label'.")
        start_s = float(item["start_s"])
        end_s = float(item["end_s"])
        if end_s <= start_s:
            raise ValueError(f"Situation '{label}' must have end_s greater than start_s.")
        cleaned.append(
            {
                "label": label,
                "segment_id": int(item["segment_id"]) if item.get("segment_id") is not None else None,
                "start_s": start_s,
                "end_s": end_s,
            }
        )
    return cleaned


def _step_samples(players: pd.DataFrame, cfg: AnalyticsConfig) -> list[dict[str, Any]]:
    """One sample per valid step: start time, segment, track, team, distance, duration, speed."""
    samples: list[dict[str, Any]] = []
    players = players.sort_values(["segment_id", "track_id", "frame_id"])
    for (seg_id, tid), grp in players.groupby(["segment_id", "track_id"]):
        if len(grp) < 2:
            continue
        ts = grp["timestamp_s"].to_numpy(dtype=np.float64)
        xs = grp["x_2d"].to_numpy(dtype=np.float64)
        ys = grp["y_2d"].to_numpy(dtype=np.float64)
        team_vals = grp["team_id"].to_numpy(dtype=np.int64)
        valid_teams = team_vals[np.isin(team_vals, [0, 1])]
        team_id = int(np.bincount(valid_teams).argmax()) if len(valid_teams) else -1

        dt = np.diff(ts)
        dist = np.hypot(np.diff(xs), np.diff(ys))
        ok = (dt > 1e-3) & (dt <= cfg.max_step_gap_s)
        speed = np.where(ok, dist / np.where(ok, dt, 1.0), 0.0)
        ok &= speed <= cfg.max_speed_mps
        for i in np.flatnonzero(ok):
            samples.append(
                {
                    "segment_id": int(seg_id),
                    "track_id": int(tid),
                    "team_id": team_id,
                    "start_s": float(ts[i]),
                    "distance_m": float(dist[i]),
                    "duration_s": float(dt[i]),
                    "speed_mps": float(speed[i]),
                }
            )
    return samples


def compute_load_by_situation(
    records: list[Any] | pd.DataFrame,
    situations: list[dict[str, Any]] | None = None,
    config: AnalyticsConfig | None = None,
) -> dict[str, Any]:
    """Break each player's distance and time down by speed band, per situation.

    Without ``situations`` the whole match is reported as a single situation labelled
    ``match``. A step counts for a situation when its start time lies in
    ``[start_s, end_s)`` and, if given, its segment matches ``segment_id``.
    """
    cfg = config or AnalyticsConfig()
    df = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    players = _valid_projected_players(df) if not df.empty else df
    edges = tuple(cfg.speed_band_edges_mps)
    samples = _step_samples(players, cfg) if not players.empty else []

    if situations:
        windows = _validate_situations(situations)
    else:
        windows = [{"label": MATCH_SITUATION, "segment_id": None, "start_s": -np.inf, "end_s": np.inf}]

    result_situations: list[dict[str, Any]] = []
    for window in windows:
        per_player: dict[int, dict[str, Any]] = {}
        for s in samples:
            if window["segment_id"] is not None and s["segment_id"] != window["segment_id"]:
                continue
            if not (window["start_s"] <= s["start_s"] < window["end_s"]):
                continue
            entry = per_player.setdefault(
                s["track_id"],
                {
                    "track_id": s["track_id"],
                    "team_id": s["team_id"],
                    "distance_by_band_m": {b: 0.0 for b in BAND_LABELS},
                    "time_by_band_s": {b: 0.0 for b in BAND_LABELS},
                },
            )
            band = classify_speed_band(s["speed_mps"], edges)
            entry["distance_by_band_m"][band] += s["distance_m"]
            entry["time_by_band_s"][band] += s["duration_s"]

        players_out = []
        for entry in sorted(per_player.values(), key=lambda e: e["track_id"]):
            players_out.append(
                {
                    "track_id": entry["track_id"],
                    "team_id": entry["team_id"],
                    "total_distance_m": round(sum(entry["distance_by_band_m"].values()), 2),
                    "distance_by_band_m": {k: round(v, 2) for k, v in entry["distance_by_band_m"].items()},
                    "time_by_band_s": {k: round(v, 2) for k, v in entry["time_by_band_s"].items()},
                }
            )
        result_situations.append(
            {
                "label": window["label"],
                "segment_id": window["segment_id"],
                "start_s": None if window["start_s"] == -np.inf else window["start_s"],
                "end_s": None if window["end_s"] == np.inf else window["end_s"],
                "players": players_out,
            }
        )

    return {
        "disclaimer": PHYSICAL_ACCURACY_DISCLAIMER,
        "band_labels": list(BAND_LABELS),
        "band_edges_mps": list(edges),
        "situations": result_situations,
    }
