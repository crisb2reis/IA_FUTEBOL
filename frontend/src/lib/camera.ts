import type { CameraGateSummary } from "./types";

export const FRAMING_LABELS: Record<string, string> = {
  panoramic_fixed: "Panorâmica fixa",
  tv_broadcast_cuts: "Transmissão de TV com cortes",
  unknown: "Indefinido",
};

export function framingLabel(type: string | undefined): string {
  if (!type) return "Não informado";
  return FRAMING_LABELS[type] ?? type;
}

export function resolutionLabel(width: number, height: number): string {
  return `${width} × ${height}`;
}

export type GateTone = "ok" | "warn" | "error";

export interface GateStatus {
  tone: GateTone;
  text: string;
}

/**
 * In `strict` mode a failed gate blocks the analysis, so it is an error. In `warn` mode the
 * analysis ran anyway and the failure is only a warning.
 */
export function gateStatus(gate: CameraGateSummary): GateStatus {
  if (gate.passed) return { tone: "ok", text: "Aprovado" };
  if (gate.mode === "strict") return { tone: "error", text: "Reprovado (modo estrito)" };
  return { tone: "warn", text: "Aviso: abaixo dos critérios (modo aviso)" };
}
