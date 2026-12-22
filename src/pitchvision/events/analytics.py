"""Collective technical metrics (Passing Network, PPDA) and experimental xG/xA."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from pitchvision.config import EventsConfig
from pitchvision.events.detector import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    MatchEvent,
    _to_df,
    detect_match_events,
)
from pitchvision.events.final_third import compute_final_third_entries
from pitchvision.events.momentum import compute_momentum

EXPERIMENTAL_XG_DISCLAIMER = (
    "Estimativas experimentais de xG e xA baseadas apenas em distância e ângulo ao gol "
    "(PoC). Não substituem modelos calibrados com dados de eventos oficiais."
)


def compute_passing_network(events: list[MatchEvent]) -> dict[str, Any]:
    """Build initial per-team passing network nodes and directed edges."""
    network: dict[str, Any] = {}
    for team_id in (0, 1):
        team_passes = [
            e for e in events if e.event_type == "pass" and e.team_id == team_id
            and e.actor_track_id is not None and e.target_track_id is not None
        ]
        if not team_passes:
            network[f"team_{team_id}"] = {"nodes": [], "edges": [], "total_passes": 0}
            continue

        sent_counts: Counter[int] = Counter()
        recv_counts: Counter[int] = Counter()
        positions: dict[int, list[tuple[float, float]]] = defaultdict(list)
        edge_counts: Counter[tuple[int, int]] = Counter()

        for ev in team_passes:
            src = int(ev.actor_track_id)  # type: ignore[arg-type]
            dst = int(ev.target_track_id)  # type: ignore[arg-type]
            sent_counts[src] += 1
            recv_counts[dst] += 1
            edge_counts[(src, dst)] += 1
            positions[src].append((ev.position_m["x"], ev.position_m["y"]))
            if ev.end_position_m is not None:
                positions[dst].append((ev.end_position_m["x"], ev.end_position_m["y"]))

        node_ids = sorted(set(sent_counts.keys()) | set(recv_counts.keys()))
        nodes = [
            {
                "track_id": tid,
                "passes_sent": sent_counts[tid],
                "passes_received": recv_counts[tid],
                "avg_x_m": round(sum(p[0] for p in positions[tid]) / max(1, len(positions[tid])), 2),
                "avg_y_m": round(sum(p[1] for p in positions[tid]) / max(1, len(positions[tid])), 2),
            }
            for tid in node_ids
        ]
        edges = [
            {"from_track_id": src, "to_track_id": dst, "count": cnt}
            for (src, dst), cnt in sorted(edge_counts.items())
        ]
        network[f"team_{team_id}"] = {
            "nodes": nodes,
            "edges": edges,
            "total_passes": len(team_passes),
        }
    return network


def compute_ppda(events: list[MatchEvent]) -> dict[str, Any]:
    """Compute simplified PPDA (opponent passes allowed per defensive recovery)."""
    result: dict[str, Any] = {}
    for defending_team in (0, 1):
        opp_team = 1 - defending_team
        # Opponent passes inside opponent's first 60% of the pitch
        opp_passes = [
            e
            for e in events
            if e.event_type in ("pass", "pass_incomplete")
            and e.team_id == opp_team
            and (
                (opp_team == 0 and e.position_m["x"] <= PITCH_LENGTH_M * 0.6)
                or (opp_team == 1 and e.position_m["x"] >= PITCH_LENGTH_M * 0.4)
            )
        ]
        def_actions = [
            e
            for e in events
            if e.event_type == "recovery"
            and e.team_id == defending_team
            and (
                (defending_team == 0 and e.position_m["x"] >= PITCH_LENGTH_M * 0.4)
                or (defending_team == 1 and e.position_m["x"] <= PITCH_LENGTH_M * 0.6)
            )
        ]
        ppda_val = round(len(opp_passes) / float(len(def_actions)), 2) if def_actions else None
        result[f"team_{defending_team}"] = {
            "ppda": ppda_val,
            "opponent_passes_allowed": len(opp_passes),
            "defensive_actions": len(def_actions),
        }
    return result


def _simple_shot_xg(x_m: float, y_m: float, team_id: int) -> float:
    gx = PITCH_LENGTH_M if team_id == 0 else 0.0
    gy = PITCH_WIDTH_M / 2.0
    dist = max(0.5, math.hypot(gx - x_m, gy - y_m))
    # Visible goal angle between the two goal posts (7.32m apart)
    post1 = (gx, gy - 3.66)
    post2 = (gx, gy + 3.66)
    v1 = (post1[0] - x_m, post1[1] - y_m)
    v2 = (post2[0] - x_m, post2[1] - y_m)
    denom = max(1e-6, math.hypot(*v1) * math.hypot(*v2))
    cos_ang = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / denom))
    angle_rad = math.acos(cos_ang)
    logit = -1.6 - 0.11 * dist + 1.9 * angle_rad
    return round(1.0 / (1.0 + math.exp(-logit)), 4)


def estimate_experimental_xg_xa(events: list[MatchEvent]) -> dict[str, Any]:
    """Estimate experimental xG and xA explicitly flagged as non-definitive PoC metrics."""
    shots_out: list[dict[str, Any]] = []
    team_xg = {0: 0.0, 1: 0.0}
    team_xa = {0: 0.0, 1: 0.0}

    last_pass_by_team: dict[int, MatchEvent] = {}
    for ev in sorted(events, key=lambda e: (e.segment_id, e.frame_id, e.event_id)):
        if ev.event_type == "pass":
            last_pass_by_team[ev.team_id] = ev
        elif ev.event_type in ("shot", "goal"):
            xg = _simple_shot_xg(ev.position_m["x"], ev.position_m["y"], ev.team_id)
            team_xg[ev.team_id] += xg
            linked_pass = last_pass_by_team.get(ev.team_id)
            assist_tid: int | None = None
            xa = 0.0
            if (
                linked_pass is not None
                and linked_pass.segment_id == ev.segment_id
                and (ev.timestamp_s - linked_pass.timestamp_s) <= 5.0
            ):
                xa = xg
                team_xa[ev.team_id] += xa
                assist_tid = linked_pass.actor_track_id
            shots_out.append(
                {
                    "event_id": ev.event_id,
                    "event_type": ev.event_type,
                    "team_id": ev.team_id,
                    "xg": xg,
                    "xa": xa,
                    "assist_track_id": assist_tid,
                    "experimental": True,
                }
            )

    return {
        "experimental": True,
        "status": "experimental",
        "disclaimer": EXPERIMENTAL_XG_DISCLAIMER,
        "team_0": {"xg": round(team_xg[0], 4), "xa": round(team_xa[0], 4)},
        "team_1": {"xg": round(team_xg[1], 4), "xa": round(team_xa[1], 4)},
        "shots": shots_out,
    }


def compute_shot_summary(events: list[MatchEvent]) -> dict[str, Any]:
    """Count shots per team, split into on-target and off-target.

    A goal always counts as on target. Shots whose trajectory could not be classified
    (``on_target`` is ``None``) are reported separately instead of being guessed.
    """
    result: dict[str, Any] = {}
    for team_id in (0, 1):
        team_shots = [e for e in events if e.event_type in ("shot", "goal") and e.team_id == team_id]
        on_target = [e for e in team_shots if e.metadata.get("on_target") is True]
        off_target = [e for e in team_shots if e.metadata.get("on_target") is False]
        unknown = [e for e in team_shots if e.metadata.get("on_target") is None]
        result[f"team_{team_id}"] = {
            "shots": len(team_shots),
            "on_target": len(on_target),
            "off_target": len(off_target),
            "unclassified": len(unknown),
            "goals": sum(1 for e in team_shots if e.event_type == "goal"),
        }
    return result


def compute_pass_summary(events: list[MatchEvent]) -> dict[str, Any]:
    """Completed and incomplete passes per team, with the accuracy percentage (M4).

    ``accuracy_pct`` is None when a team has no passes, so the UI shows "sem dados"
    instead of 0%.
    """
    result: dict[str, Any] = {}
    for team_id in (0, 1):
        completed = sum(1 for e in events if e.event_type == "pass" and e.team_id == team_id)
        incomplete = sum(1 for e in events if e.event_type == "pass_incomplete" and e.team_id == team_id)
        total = completed + incomplete
        result[f"team_{team_id}"] = {
            "completed": completed,
            "incomplete": incomplete,
            "total": total,
            "accuracy_pct": round(100.0 * completed / total, 1) if total else None,
        }
    return result


def compute_defensive_summary(events: list[MatchEvent]) -> dict[str, Any]:
    """Ball wins per team, reported as "desarmes" (M5).

    A ``recovery`` is the ball changing from an opponent to this team, so it covers tackles,
    interceptions and loose balls alike. It is not a tackle-only count.
    """
    result: dict[str, Any] = {}
    for team_id in (0, 1):
        result[f"team_{team_id}"] = {
            "desarmes": sum(1 for e in events if e.event_type == "recovery" and e.team_id == team_id),
        }
    return result


def summarize_events(
    records: list[Any],
    config: EventsConfig | None = None,
) -> dict[str, Any]:
    """Run event recognition and return consolidated technical/collective metrics."""
    cfg = config or EventsConfig()
    events = detect_match_events(records, config=cfg)
    counts = dict(Counter(e.event_type for e in events))
    frame_df = _to_df(records)
    duration_s = float(frame_df["timestamp_s"].max()) if "timestamp_s" in frame_df.columns and not frame_df.empty else 0.0
    final_third = compute_final_third_entries(frame_df, events, config=cfg)
    bundle: dict[str, Any] = {
        "total_events": len(events),
        "counts_by_type": counts,
        "events": [e.to_dict() for e in events],
        "passing_network": compute_passing_network(events),
        "ppda": compute_ppda(events),
        "final_third_entries": final_third,
        "momentum": compute_momentum(events, final_third["entries"], duration_s=duration_s, config=cfg),
        "shots": compute_shot_summary(events),
        "pass_summary": compute_pass_summary(events),
        "defensive_summary": compute_defensive_summary(events),
    }
    if cfg.enable_experimental_xg_xa:
        bundle["experimental_xg_xa"] = estimate_experimental_xg_xa(events)
    else:
        bundle["experimental_xg_xa"] = {
            "experimental": True,
            "status": "disabled",
            "disclaimer": EXPERIMENTAL_XG_DISCLAIMER,
        }
    return bundle
