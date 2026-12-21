import type { ExpectedThreatSummary } from "./types";

export type XtTeam = ExpectedThreatSummary["team_0"];

/** Three decimals: xT values are small (a single progression is typically below 0.1). */
export function formatXt(value: number): string {
  return value.toFixed(3);
}

/** A team without any frame in possession has nothing to report. */
export function teamHasXt(team: XtTeam | null | undefined): team is XtTeam {
  return !!team && team.frames_with_possession > 0;
}

export function formatSignedXt(value: number): string {
  const sign = value > 0 ? "+" : "";
  return `${sign}${formatXt(value)}`;
}
