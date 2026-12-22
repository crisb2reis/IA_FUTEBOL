import type { PassSummary, PassSummaryTeam } from "./types";
import { teamLabel } from "./events";

export interface PassRow {
  teamId: 0 | 1;
  label: string;
  completed: number;
  incomplete: number;
  total: number;
  /** "sem dados" when the team has no passes, otherwise e.g. "75,0%". */
  accuracy: string;
}

/** Accuracy with a pt-BR decimal comma; "sem dados" when there is no value. */
export function formatAccuracy(pct: number | null | undefined): string {
  if (pct === null || pct === undefined || !Number.isFinite(pct)) return "sem dados";
  return `${pct.toFixed(1).replace(".", ",")}%`;
}

export function passRows(summary: PassSummary | undefined): PassRow[] {
  if (!summary) return [];
  const toRow = (teamId: 0 | 1, team: PassSummaryTeam): PassRow => ({
    teamId,
    label: teamLabel(teamId),
    completed: team.completed,
    incomplete: team.incomplete,
    total: team.total,
    accuracy: formatAccuracy(team.accuracy_pct),
  });
  return [toRow(0, summary.team_0), toRow(1, summary.team_1)];
}
