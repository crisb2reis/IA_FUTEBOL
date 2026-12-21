"""Experimental momentum index per team over time (T6).

Momentum is a trailing-window score built from three signals: ball possession share,
entries into the attacking final third, and shots. Positive values favour team 0 and
negative values favour team 1. It is a visual trend indicator, not a calibrated model.
"""

from __future__ import annotations

from typing import Any

from pitchvision.config import EventsConfig
from pitchvision.events.detector import MatchEvent

MOMENTUM_DISCLAIMER = (
    "Índice experimental de momentum: combina posse, entradas no terço final e finalizações "
    "em uma janela deslizante. Serve como tendência visual e não como medida calibrada."
)

# A possession interval cannot run past this many seconds, so a long gap in tracking
# does not give a team credit for time it may not have had the ball
MAX_POSSESSION_HOLD_S = 10.0


def _possession_intervals(events: list[MatchEvent]) -> list[tuple[float, float, int]]:
    """Return (start_s, end_s, team_id) intervals from passes and recoveries per segment."""
    owners = sorted(
        (e for e in events if e.event_type in ("pass", "recovery")),
        key=lambda e: (e.segment_id, e.timestamp_s, e.event_id),
    )
    intervals: list[tuple[float, float, int]] = []
    for idx, ev in enumerate(owners):
        end = ev.timestamp_s + MAX_POSSESSION_HOLD_S
        if idx + 1 < len(owners) and owners[idx + 1].segment_id == ev.segment_id:
            end = min(end, owners[idx + 1].timestamp_s)
        if end > ev.timestamp_s:
            intervals.append((ev.timestamp_s, end, ev.team_id))
    return intervals


def compute_momentum(
    events: list[MatchEvent],
    entries: list[dict[str, Any]],
    duration_s: float,
    config: EventsConfig | None = None,
) -> dict[str, Any]:
    """Build a momentum series sampled every ``momentum_step_s`` seconds."""
    cfg = config or EventsConfig()
    window = cfg.momentum_window_s
    step = cfg.momentum_step_s
    intervals = _possession_intervals(events)
    shots = [(e.timestamp_s, e.team_id) for e in events if e.event_type in ("shot", "goal")]
    entry_points = [(float(e["timestamp_s"]), int(e["team_id"])) for e in entries]

    series: list[dict[str, Any]] = []
    t = 0.0
    while t <= max(0.0, duration_s) + 1e-9:
        lo = t - window
        poss = {0: 0.0, 1: 0.0}
        for start, end, team in intervals:
            overlap = min(end, t) - max(start, lo)
            if overlap > 0:
                poss[team] += overlap

        ent = {0: 0, 1: 0}
        for ts, team in entry_points:
            if lo < ts <= t:
                ent[team] += 1
        sh = {0: 0, 1: 0}
        for ts, team in shots:
            if lo < ts <= t:
                sh[team] += 1

        score = {}
        for team in (0, 1):
            score[team] = (
                cfg.momentum_weight_possession * poss[team] / window
                + cfg.momentum_weight_entries * ent[team]
                + cfg.momentum_weight_shots * sh[team]
            )
        total = score[0] + score[1]
        value = 0.0 if total <= 1e-9 else (score[0] - score[1]) / total

        series.append(
            {
                "timestamp_s": round(t, 3),
                "momentum": round(value, 4),
                "team_0_score": round(score[0], 4),
                "team_1_score": round(score[1], 4),
            }
        )
        t += step

    return {
        "experimental": True,
        "disclaimer": MOMENTUM_DISCLAIMER,
        "window_s": window,
        "step_s": step,
        "series": series,
    }
