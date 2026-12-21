import type { TelemetrySummary } from "./types";

export const STAGE_NAMES: Record<string, string> = {
  ingestion: "Ingestão do vídeo",
  segmentation: "Segmentação de planos",
  tracking: "Rastreamento",
  teams: "Classificação de equipes",
  calibration_export: "Calibração e renderização",
  export: "Exportação",
};

export function stageName(key: string): string {
  return STAGE_NAMES[key] ?? key;
}

export interface StageRow {
  key: string;
  name: string;
  seconds: number;
  /** Share of the sum of recorded stages, 0 to 100. */
  pct: number;
}

/** Stages sorted by time spent, longest first. Shares are relative to the recorded stages. */
export function stageRows(stages: Record<string, number> | undefined): StageRow[] {
  if (!stages) return [];
  const entries = Object.entries(stages);
  const sum = entries.reduce((acc, [, s]) => acc + s, 0);
  return entries
    .map(([key, seconds]) => ({
      key,
      name: stageName(key),
      seconds,
      pct: sum > 0 ? (seconds / sum) * 100 : 0,
    }))
    .sort((a, b) => b.seconds - a.seconds);
}

export function formatSeconds(value: number): string {
  if (value < 60) return `${value.toFixed(1)} s`;
  const m = Math.floor(value / 60);
  const s = Math.round(value - m * 60);
  return `${m} min ${String(s).padStart(2, "0")} s`;
}

export function formatMb(value: number | undefined): string {
  if (value === undefined) return "não informado";
  return value >= 1024 ? `${(value / 1024).toFixed(2)} GB` : `${value.toFixed(0)} MB`;
}

export function gpuSummary(gpu: TelemetrySummary["gpu"]): { available: boolean; text: string } {
  if (!gpu || !gpu.available) return { available: false, text: "GPU não disponível nesta execução." };
  return {
    available: true,
    text: `${gpu.device_name ?? "GPU"} • memória alocada ${formatMb(gpu.memory_allocated_mb)} (pico ${formatMb(gpu.max_memory_allocated_mb)})`,
  };
}
