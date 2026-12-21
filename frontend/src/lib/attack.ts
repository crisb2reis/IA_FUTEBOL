import type { EntryType, FinalThirdEntryTeam, ShotSummaryTeam } from "./types";

export const ENTRY_TYPE_LABELS: Record<EntryType, string> = {
  pass: "Por passe",
  recovery: "Por recuperação",
  carry: "Por condução",
};

export const ENTRY_TYPE_ORDER: EntryType[] = ["pass", "recovery", "carry"];

export interface ShotRow {
  label: string;
  value: string;
}

/** Shot rows for one team. An unclassified shot is shown on its own, never counted as off target. */
export function shotRows(team: ShotSummaryTeam): ShotRow[] {
  return [
    { label: "Finalizações", value: String(team.shots) },
    { label: "No alvo", value: String(team.on_target) },
    { label: "Fora do alvo", value: String(team.off_target) },
    {
      label: "Sem classificação",
      value: team.unclassified > 0 ? String(team.unclassified) : "-",
    },
    { label: "Gols", value: String(team.goals) },
  ];
}

export function entryRows(team: FinalThirdEntryTeam): ShotRow[] {
  return [
    { label: "Entradas", value: String(team.entries) },
    ...ENTRY_TYPE_ORDER.map((t) => ({ label: ENTRY_TYPE_LABELS[t], value: String(team.by_type[t]) })),
  ];
}
