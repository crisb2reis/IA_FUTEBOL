import type { EventType, MatchEventRecord } from "./types";

export const EVENT_TYPE_LABELS: Record<EventType, string> = {
  pass: "Passe",
  pass_incomplete: "Passe incompleto",
  shot: "Finalização",
  goal: "Gol",
  recovery: "Recuperação",
  turnover: "Perda de posse",
};

export const EVENT_TYPE_ORDER: EventType[] = [
  "pass",
  "pass_incomplete",
  "shot",
  "goal",
  "recovery",
  "turnover",
];

export interface EventFilters {
  type: EventType | "all";
  team: number | "all";
  player: number | "all";
}

export const NO_FILTERS: EventFilters = { type: "all", team: "all", player: "all" };

export function teamLabel(teamId: number): string {
  if (teamId === 0) return "Time 1";
  if (teamId === 1) return "Time 2";
  return "Sem equipe";
}

export function formatMatchTime(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const mm = Math.floor(total / 60);
  const ss = total % 60;
  return `${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
}

export function formatPosition(pos: { x: number; y: number } | null): string {
  return pos ? `${pos.x.toFixed(1)} × ${pos.y.toFixed(1)} m` : "-";
}

/** Track IDs that appear as the acting player, sorted ascending. */
export function actingPlayers(events: MatchEventRecord[]): number[] {
  const ids = new Set<number>();
  for (const ev of events) {
    if (ev.actor_track_id !== null) ids.add(ev.actor_track_id);
  }
  return [...ids].sort((a, b) => a - b);
}

export function applyEventFilters(
  events: MatchEventRecord[],
  filters: EventFilters,
): MatchEventRecord[] {
  return events.filter(
    (ev) =>
      (filters.type === "all" || ev.event_type === filters.type) &&
      (filters.team === "all" || ev.team_id === filters.team) &&
      (filters.player === "all" || ev.actor_track_id === filters.player),
  );
}

/** Counts per type from the events list, so filters never disagree with the table. */
export function countByType(events: MatchEventRecord[]): Record<EventType, number> {
  const counts = Object.fromEntries(EVENT_TYPE_ORDER.map((t) => [t, 0])) as Record<EventType, number>;
  for (const ev of events) counts[ev.event_type] += 1;
  return counts;
}
