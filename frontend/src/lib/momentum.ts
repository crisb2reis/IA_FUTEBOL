import type { MomentumPoint } from "./types";

/** Values within this distance of zero read as balanced. Presentation only, not a model threshold. */
export const BALANCED_BAND = 0.1;

export interface ChartPoint {
  x: number;
  y: number;
}

/**
 * Maps the series into a box of `width` x `height`. Time runs left to right; momentum maps to the
 * vertical axis with 0 in the middle and +1/-1 at the top/bottom edges (values are clamped).
 */
export function toChartPoints(
  series: MomentumPoint[],
  width: number,
  height: number,
): ChartPoint[] {
  if (series.length === 0) return [];
  const t0 = series[0].timestamp_s;
  const t1 = series[series.length - 1].timestamp_s;
  const span = t1 - t0;
  return series.map((p) => {
    const xRatio = span > 0 ? (p.timestamp_s - t0) / span : 0;
    const clamped = Math.max(-1, Math.min(1, p.momentum));
    return {
      x: xRatio * width,
      y: height / 2 - clamped * (height / 2),
    };
  });
}

/** Highest positive and lowest negative points, used to mark the peaks of each team. */
export function findPeaks(series: MomentumPoint[]): {
  team0: MomentumPoint | null;
  team1: MomentumPoint | null;
} {
  let team0: MomentumPoint | null = null;
  let team1: MomentumPoint | null = null;
  for (const p of series) {
    if (p.momentum > 0 && (team0 === null || p.momentum > team0.momentum)) team0 = p;
    if (p.momentum < 0 && (team1 === null || p.momentum < team1.momentum)) team1 = p;
  }
  return { team0, team1 };
}

export function momentumReading(value: number): string {
  if (Math.abs(value) < BALANCED_BAND) return "Equilibrado";
  return value > 0 ? "Time 1 com vantagem" : "Time 2 com vantagem";
}
