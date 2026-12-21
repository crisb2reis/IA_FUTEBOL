import type { LoadPlayerSummary, LoadSituationSummary, PhysicalPlayerSummary } from "./types";

/** Labels for the speed bands the backend sends by key. Unknown keys fall back to the key itself. */
export const BAND_NAMES: Record<string, string> = {
  walk: "Caminhada",
  jog: "Trote",
  run: "Corrida",
  high_intensity: "Alta intensidade",
  sprint: "Sprint",
};

export function bandName(key: string): string {
  return BAND_NAMES[key] ?? key;
}

export interface LoadRow {
  track_id: number;
  team_id: number;
  total_distance_m: number;
  total_time_s: number;
  /** Null when the physical metrics have no entry for this player, shown as "sem dados". */
  sprints: number | null;
  bandDistances: number[];
}

/** Sprints per track, summed over segments, from the physical metrics. */
export function sprintsByTrack(players: PhysicalPlayerSummary[] | undefined): Map<number, number> {
  const out = new Map<number, number>();
  for (const p of players ?? []) {
    out.set(p.track_id, (out.get(p.track_id) ?? 0) + p.sprint_count);
  }
  return out;
}

/** Rows for one situation, most distance first. Band values follow the order of `bandLabels`. */
export function loadRows(
  situation: LoadSituationSummary,
  bandLabels: string[],
  sprints: Map<number, number>,
): LoadRow[] {
  return situation.players
    .map((p: LoadPlayerSummary) => ({
      track_id: p.track_id,
      team_id: p.team_id,
      total_distance_m: p.total_distance_m,
      total_time_s: bandLabels.reduce((acc, b) => acc + (p.time_by_band_s[b] ?? 0), 0),
      sprints: sprints.has(p.track_id) ? (sprints.get(p.track_id) ?? 0) : null,
      bandDistances: bandLabels.map((b) => p.distance_by_band_m[b] ?? 0),
    }))
    .sort((a, b) => b.total_distance_m - a.total_distance_m);
}
