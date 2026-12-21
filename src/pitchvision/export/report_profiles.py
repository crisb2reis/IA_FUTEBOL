"""Question-driven report profiles (T4).

A profile is a YAML file that answers one question from the coaching staff, for example
"who lost the most balls in the final third?". It picks a team, an optional pitch region
and metrics from a closed catalogue. Profiles run on an existing ``tracks.parquet`` (events
are re-detected from the tracks), so the video is never reprocessed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from pitchvision.config import EventsConfig
from pitchvision.events.detector import PITCH_LENGTH_M, MatchEvent, detect_match_events

# Metric catalogue: name -> (event types counted, description). Counted per acting player.
METRIC_CATALOG: dict[str, tuple[tuple[str, ...], str]] = {
    "passes": (("pass",), "Passes completados por jogador"),
    "pass_incomplete": (("pass_incomplete",), "Passes incompletos por jogador"),
    "turnovers": (("turnover",), "Bolas perdidas por jogador"),
    "recoveries": (("recovery",), "Recuperações por jogador"),
    "shots": (("shot", "goal"), "Finalizações por jogador"),
    "goals": (("goal",), "Gols por jogador"),
}


class PitchRegion(BaseModel):
    """Pitch region in metres along the x axis (0 = team 1's goal, 105 = team 0's goal)."""

    min_x_m: float = Field(default=0.0, ge=0.0, le=PITCH_LENGTH_M)
    max_x_m: float = Field(default=PITCH_LENGTH_M, ge=0.0, le=PITCH_LENGTH_M)

    @model_validator(mode="after")
    def _check_order(self) -> "PitchRegion":
        if self.max_x_m <= self.min_x_m:
            raise ValueError("region.max_x_m must be greater than region.min_x_m")
        return self


class ReportProfile(BaseModel):
    """A single question-driven report profile loaded from YAML."""

    name: str = Field(min_length=1)
    question: str = Field(min_length=1)
    team_id: Literal[0, 1] | None = None
    region: PitchRegion | None = None
    metrics: list[str] = Field(min_length=1)
    output_format: Literal["csv"] = "csv"

    @field_validator("metrics")
    @classmethod
    def _known_metrics_only(cls, value: list[str]) -> list[str]:
        unknown = [m for m in value if m not in METRIC_CATALOG]
        if unknown:
            available = ", ".join(sorted(METRIC_CATALOG))
            raise ValueError(f"unknown metric(s): {', '.join(unknown)}. Available: {available}")
        return value


def load_report_profile(path: str | Path) -> ReportProfile:
    """Load and validate a profile YAML. Errors name the file and the offending field."""
    profile_path = Path(path)
    with profile_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    try:
        return ReportProfile.model_validate(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid report profile {profile_path}: {exc}") from exc


def _matches_profile(ev: MatchEvent, profile: ReportProfile) -> bool:
    if profile.team_id is not None and ev.team_id != profile.team_id:
        return False
    if profile.region is not None:
        x = ev.position_m["x"]
        if not (profile.region.min_x_m <= x <= profile.region.max_x_m):
            return False
    return True


def run_profile_on_events(events: list[MatchEvent], profile: ReportProfile) -> list[dict[str, Any]]:
    """Return one row per acting player with the profile's metrics as columns."""
    counts: dict[int, dict[str, int]] = {}
    team_of: dict[int, int] = {}
    for ev in events:
        if ev.actor_track_id is None or not _matches_profile(ev, profile):
            continue
        tid = int(ev.actor_track_id)
        team_of.setdefault(tid, ev.team_id)
        row = counts.setdefault(tid, {m: 0 for m in profile.metrics})
        for metric in profile.metrics:
            if ev.event_type in METRIC_CATALOG[metric][0]:
                row[metric] += 1

    rows = []
    for tid in sorted(counts):
        rows.append({"track_id": tid, "team_id": team_of[tid], **counts[tid]})
    return rows


def run_profile_on_tracks(
    tracks: pd.DataFrame,
    profile: ReportProfile,
    events_config: EventsConfig | None = None,
) -> list[dict[str, Any]]:
    """Re-detect events from a ``tracks.parquet`` DataFrame and apply the profile."""
    events = detect_match_events(tracks, config=events_config or EventsConfig())
    return run_profile_on_events(events, profile)


def rows_to_csv(rows: list[dict[str, Any]], profile: ReportProfile, output_path: str | Path) -> Path:
    """Write profile rows to CSV with the metric columns in the profile's order."""
    columns = ["track_id", "team_id", *profile.metrics]
    frame = pd.DataFrame(rows, columns=columns)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    return out
