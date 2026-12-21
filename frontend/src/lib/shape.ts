import type { TeamShapeSummary } from "./types";

export const PITCH_LENGTH_M = 105;
export const PITCH_WIDTH_M = 68;

/** Null, or no evaluated frame: there is nothing honest to show for this team. */
export function hasShapeData(team: TeamShapeSummary | null | undefined): team is TeamShapeSummary {
  return !!team && team.frames_evaluated > 0;
}

/**
 * Thirds are absolute bands along the pitch length (x), not team-relative lines,
 * so they are labelled by their x range.
 */
export function thirdsBars(team: TeamShapeSummary): { label: string; pct: number }[] {
  return [
    { label: "x 0–35 m", pct: team.thirds_pct.x_0_35 },
    { label: "x 35–70 m", pct: team.thirds_pct.x_35_70 },
    { label: "x 70–105 m", pct: team.thirds_pct.x_70_105 },
  ];
}

export function clampToPitch(xM: number, yM: number): { x: number; y: number } {
  return {
    x: Math.min(PITCH_LENGTH_M, Math.max(0, xM)),
    y: Math.min(PITCH_WIDTH_M, Math.max(0, yM)),
  };
}
