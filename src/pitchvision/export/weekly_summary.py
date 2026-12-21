"""Weekly per-player summary across several matches or sessions (T5).

Inputs are the ``summary.json`` of each processed match plus a mapping from ``track_id`` to
player name for that match. Track IDs are only stable inside one segment, so a player is
identified by the name given in the mapping; tracks without a name are not attributed to
anyone and are reported as unidentified.

A roster player with no matches in the period is reported as ``sem dados`` with empty
values, never as zero, so a missing match is not read as a day without load.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

STATUS_WITH_DATA = "com dados"
STATUS_NO_DATA = "sem dados"
HIGH_INTENSITY_BANDS = ("high_intensity", "sprint")


def _physical_players(summary: dict[str, Any]) -> list[dict[str, Any]]:
    return (summary.get("analytics") or {}).get("physical", {}).get("players", []) or []


def _high_intensity_by_track(summary: dict[str, Any]) -> dict[int, float] | None:
    """High-intensity distance per track, or ``None`` when the load breakdown is absent."""
    load = (summary.get("analytics") or {}).get("load")
    if not load or not load.get("situations"):
        return None
    out: dict[int, float] = {}
    for player in load["situations"][0].get("players", []):
        bands = player.get("distance_by_band_m", {})
        out[int(player["track_id"])] = float(sum(bands.get(b, 0.0) for b in HIGH_INTENSITY_BANDS))
    return out


def build_weekly_summary(
    matches: list[dict[str, Any]],
    roster: list[str],
    week_start: date,
    week_end: date,
) -> dict[str, Any]:
    """Aggregate player load over ``[week_start, week_end]`` for each roster player.

    Each match is a dict with ``match_id``, ``date`` (ISO ``YYYY-MM-DD``), ``summary`` (the
    parsed ``summary.json``) and ``player_names`` (``{track_id: name}`` for that match).
    """
    if week_end < week_start:
        raise ValueError("week_end must not be before week_start")

    per_player: dict[str, dict[str, Any]] = {
        name: {"matches": 0, "distance_m": 0.0, "sprint_count": 0, "high_intensity_m": 0.0,
               "high_intensity_known": True}
        for name in roster
    }
    unidentified_tracks = 0

    for match in matches:
        match_date = date.fromisoformat(match["date"])
        if not (week_start <= match_date <= week_end):
            continue
        summary = match["summary"]
        names = {int(k): v for k, v in (match.get("player_names") or {}).items()}
        hi_by_track = _high_intensity_by_track(summary)

        for player in _physical_players(summary):
            tid = int(player["track_id"])
            name = names.get(tid)
            if name is None:
                unidentified_tracks += 1
                continue
            if name not in per_player:
                continue
            agg = per_player[name]
            agg["matches"] += 1
            agg["distance_m"] += float(player.get("distance_m", 0.0))
            agg["sprint_count"] += int(player.get("sprint_count", 0))
            if hi_by_track is None or tid not in hi_by_track:
                agg["high_intensity_known"] = False
            else:
                agg["high_intensity_m"] += hi_by_track[tid]

    rows = []
    for name in roster:
        agg = per_player[name]
        if agg["matches"] == 0:
            rows.append(
                {
                    "player": name,
                    "status": STATUS_NO_DATA,
                    "matches": 0,
                    "distance_m": None,
                    "sprint_count": None,
                    "high_intensity_m": None,
                }
            )
            continue
        rows.append(
            {
                "player": name,
                "status": STATUS_WITH_DATA,
                "matches": agg["matches"],
                "distance_m": round(agg["distance_m"], 2),
                "sprint_count": agg["sprint_count"],
                "high_intensity_m": round(agg["high_intensity_m"], 2) if agg["high_intensity_known"] else None,
            }
        )

    return {
        "week_start": week_start.isoformat(),
        "week_end": week_end.isoformat(),
        "matches_in_period": sum(
            1 for m in matches if week_start <= date.fromisoformat(m["date"]) <= week_end
        ),
        "unidentified_tracks": unidentified_tracks,
        "players": rows,
    }


def weekly_summary_to_csv(summary: dict[str, Any], output_path: str | Path) -> Path:
    """Write the per-player rows to CSV, one line per roster player."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary["players"]).to_csv(out, index=False)
    return out
