import type { PpdaTeam } from "./types";

/** PPDA as shown to the user; `null` means the team made no defensive action to divide by. */
export function formatPpda(value: number | null): string {
  return value === null ? "Sem ações defensivas" : value.toFixed(2);
}

export function ppdaDetail(team: PpdaTeam): string {
  return `${team.opponent_passes_allowed} passe(s) permitido(s) • ${team.defensive_actions} ação(ões) defensiva(s)`;
}
