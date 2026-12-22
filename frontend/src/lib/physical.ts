import type { PhysicalPlayerSummary } from "./types";

/** The backend works in m/s; the UI shows km/h. */
export const KMH_PER_MPS = 3.6;

export function mpsToKmh(mps: number): number {
  return mps * KMH_PER_MPS;
}

/** Formats a speed given in m/s as km/h, or "sem dados" when there is no value. */
export function formatKmh(mps: number | null | undefined): string {
  if (mps === null || mps === undefined || !Number.isFinite(mps)) return "sem dados";
  return `${mpsToKmh(mps).toFixed(1)} km/h`;
}

export interface PhysicalPlayerRow {
  track_id: number;
  team_id: number;
  distance_m: number;
  max_speed_mps: number;
}

/**
 * One row per track: distance summed over segments, peak speed taken as the maximum.
 * Sorted by distance, largest first.
 */
export function playerRows(players: PhysicalPlayerSummary[] | undefined): PhysicalPlayerRow[] {
  const byTrack = new Map<number, PhysicalPlayerRow>();
  for (const p of players ?? []) {
    const current = byTrack.get(p.track_id);
    if (!current) {
      byTrack.set(p.track_id, {
        track_id: p.track_id,
        team_id: p.team_id,
        distance_m: p.distance_m,
        max_speed_mps: p.max_speed_mps,
      });
    } else {
      current.distance_m += p.distance_m;
      current.max_speed_mps = Math.max(current.max_speed_mps, p.max_speed_mps);
    }
  }
  return [...byTrack.values()].sort((a, b) => b.distance_m - a.distance_m);
}
