import type { JobSummary } from "./types";
import { formatKmh } from "./physical";
import { formatAccuracy } from "./passes";
import { teamLabel } from "./events";

/** Shown next to every estimate computed from the analysed segment only. */
export const TRECHO_LABEL = "estimado para este trecho";

/** Short method notes, shown as tooltips next to each estimate. */
export const METHOD_NOTES = {
  possession:
    "Posse: em cada quadro com a bola visível, o time do jogador mais próximo da bola (até 6 m) recebe o ponto.",
  passes:
    "Passes: eventos de passe certo e errado detectados pelo rastreamento; não são revisados manualmente.",
  speed:
    "Velocidade: pico por jogador, a partir da posição projetada no campo (homografia) e filtrado de saltos irreais.",
} as const;

export interface TrechoTeamRow {
  teamId: 0 | 1;
  label: string;
  /** "62,3%" or "sem dados". */
  possession: string;
  /** "12 certos de 15", "sem passes" when the team had none, or "sem dados" when the backend sent no pass summary. */
  passes: string;
  /** "75,0%" or "sem dados". */
  passAccuracy: string;
  /** Peak speed in km/h, or "sem dados" when there are no physical metrics for the team. */
  maxSpeed: string;
}

/** Percentage with a pt-BR decimal comma; "sem dados" when there is no value. */
export function formatPercent(pct: number | null | undefined): string {
  if (pct === null || pct === undefined || !Number.isFinite(pct)) return "sem dados";
  return `${pct.toFixed(1).replace(".", ",")}%`;
}

/** "12 certos de 15"; "sem passes" when the team had none; "sem dados" when the backend sent no summary. */
export function formatPasses(pass: { completed: number; total: number } | null | undefined): string {
  if (!pass) return "sem dados";
  if (pass.total <= 0) return "sem passes";
  return `${pass.completed} certos de ${pass.total}`;
}

export function trechoRows(summary: JobSummary): TrechoTeamRow[] {
  const possession = summary.team_possession_proxy_pct;
  const passSummary = summary.events?.pass_summary;
  const players = summary.analytics?.physical?.players;

  return ([0, 1] as const).map((teamId) => {
    const pass = passSummary?.[`team_${teamId}`];
    const teamPlayers = (players ?? []).filter((p) => p.team_id === teamId);
    const peak = teamPlayers.length
      ? Math.max(...teamPlayers.map((p) => p.max_speed_mps))
      : null;

    return {
      teamId,
      label: teamLabel(teamId),
      possession: formatPercent(possession ? possession[`team_${teamId}`] : null),
      passes: formatPasses(pass),
      passAccuracy: pass && pass.total > 0 ? formatAccuracy(pass.accuracy_pct) : "sem dados",
      maxSpeed: formatKmh(peak),
    };
  });
}
