"""Entries into the attacking final third, classified by how the ball got there."""

from __future__ import annotations

from typing import Any

import pandas as pd

from pitchvision.config import EventsConfig
from pitchvision.events.detector import PITCH_LENGTH_M, MatchEvent

ENTRY_TYPES = ("pass", "recovery", "carry")


def _in_attacking_third(team_id: int, x_m: float, start_ratio: float) -> bool:
    threshold = PITCH_LENGTH_M * start_ratio
    # Team 0 attacks towards x=105; team 1 attacks towards x=0
    return x_m >= threshold if team_id == 0 else x_m <= PITCH_LENGTH_M - threshold


def _possession_events_by_segment(events: list[MatchEvent]) -> dict[int, list[MatchEvent]]:
    grouped: dict[int, list[MatchEvent]] = {}
    for ev in events:
        # A completed pass or a recovery shows which team has the ball from that moment on
        if ev.event_type in ("pass", "recovery"):
            grouped.setdefault(ev.segment_id, []).append(ev)
    for seg_events in grouped.values():
        seg_events.sort(key=lambda e: (e.timestamp_s, e.event_id))
    return grouped


def compute_final_third_entries(
    records: pd.DataFrame,
    events: list[MatchEvent],
    config: EventsConfig | None = None,
) -> dict[str, Any]:
    """Count entries of each team into the attacking final third while it has possession.

    An entry is counted once per transition: the ball has to be outside the attacking third
    on the previous ball sample and inside it on the current one, within the same continuous
    segment. Possession comes from the most recent pass or recovery of that team; if none
    happened within ``entry_possession_window_s``, the entry is classified as ``carry``.
    Ball samples without a possession event (loose ball) produce no entry.
    """
    cfg = config or EventsConfig()
    empty: dict[str, Any] = {
        "start_ratio": cfg.final_third_start_ratio,
        "team_0": {"entries": 0, "by_type": {t: 0 for t in ENTRY_TYPES}},
        "team_1": {"entries": 0, "by_type": {t: 0 for t in ENTRY_TYPES}},
        "entries": [],
        "by_track_id": {},
    }
    if records.empty or "x_2d" not in records.columns:
        return empty

    ball = records[
        (records["role"] == "ball")
        & records["x_2d"].notna()
        & records["y_2d"].notna()
    ]
    if "homography_valid" in ball.columns:
        ball = ball[ball["homography_valid"].astype(bool)]
    ball = ball.sort_values(["segment_id", "frame_id"])
    if ball.empty:
        return empty

    possession = _possession_events_by_segment(events)
    entries: list[dict[str, Any]] = []

    for seg_id, seg_ball in ball.groupby("segment_id"):
        seg_possession = possession.get(int(seg_id), [])
        was_inside = {0: False, 1: False}
        pointer = 0
        last_ev: MatchEvent | None = None

        for row in seg_ball.itertuples(index=False):
            ts = float(row.timestamp_s)
            x = float(row.x_2d)

            while pointer < len(seg_possession) and seg_possession[pointer].timestamp_s <= ts:
                last_ev = seg_possession[pointer]
                pointer += 1

            if last_ev is None:
                was_inside = {0: _in_attacking_third(0, x, cfg.final_third_start_ratio),
                              1: _in_attacking_third(1, x, cfg.final_third_start_ratio)}
                continue

            team = last_ev.team_id
            inside_now = _in_attacking_third(team, x, cfg.final_third_start_ratio)
            if inside_now and not was_inside[team]:
                age_s = ts - last_ev.timestamp_s
                if last_ev.event_type == "pass" and age_s <= cfg.entry_possession_window_s:
                    entry_type = "pass"
                    owner = last_ev.target_track_id
                elif last_ev.event_type == "recovery" and age_s <= cfg.entry_possession_window_s:
                    entry_type = "recovery"
                    owner = last_ev.actor_track_id
                else:
                    entry_type = "carry"
                    owner = last_ev.target_track_id if last_ev.event_type == "pass" else last_ev.actor_track_id
                entries.append(
                    {
                        "segment_id": int(seg_id),
                        "timestamp_s": round(ts, 3),
                        "team_id": team,
                        "entry_type": entry_type,
                        "track_id": int(owner) if owner is not None else None,
                    }
                )
            was_inside[team] = inside_now
            other = 1 - team
            was_inside[other] = _in_attacking_third(other, x, cfg.final_third_start_ratio)

    result: dict[str, Any] = {
        "start_ratio": cfg.final_third_start_ratio,
        "entries": entries,
        "by_track_id": {},
    }
    by_track: dict[int, int] = {}
    for team_id in (0, 1):
        team_entries = [e for e in entries if e["team_id"] == team_id]
        result[f"team_{team_id}"] = {
            "entries": len(team_entries),
            "by_type": {t: sum(1 for e in team_entries if e["entry_type"] == t) for t in ENTRY_TYPES},
        }
    for entry in entries:
        if entry["track_id"] is not None:
            by_track[entry["track_id"]] = by_track.get(entry["track_id"], 0) + 1
    result["by_track_id"] = {str(k): v for k, v in sorted(by_track.items())}
    return result
