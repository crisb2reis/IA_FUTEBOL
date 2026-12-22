import type { HeatmapSummary } from "./types";

export type HeatmapSelection = { kind: "team"; teamId: 0 | 1 } | { kind: "player"; trackId: number };

export interface HeatmapCell {
  x: number;
  y: number;
  size: number;
  value: number;
  /** 0..1, relative to the most occupied cell of the selected grid. */
  intensity: number;
}

export function hasHeatmap(heatmap: HeatmapSummary | undefined): heatmap is HeatmapSummary {
  return !!heatmap && heatmap.status === "ok";
}

/** The grid for a selection, or null when there is nothing to show. */
export function selectedGrid(heatmap: HeatmapSummary, selection: HeatmapSelection): number[][] | null {
  if (selection.kind === "team") {
    return selection.teamId === 0 ? heatmap.teams.team_0 : heatmap.teams.team_1;
  }
  const player = heatmap.players.find((p) => p.track_id === selection.trackId);
  return player ? player.grid : null;
}

/** Cells as pitch-metre rectangles, skipping empty cells. */
export function heatmapCells(grid: number[][], cellM: number): HeatmapCell[] {
  let max = 0;
  for (const row of grid) for (const v of row) if (v > max) max = v;
  if (max === 0) return [];
  const cells: HeatmapCell[] = [];
  grid.forEach((row, rowIdx) =>
    row.forEach((value, colIdx) => {
      if (value <= 0) return;
      cells.push({
        x: colIdx * cellM,
        y: rowIdx * cellM,
        size: cellM,
        value,
        intensity: value / max,
      });
    }),
  );
  return cells;
}

/** Total frames counted in a grid. */
export function totalFrames(grid: number[][]): number {
  return grid.reduce((sum, row) => sum + row.reduce((s, v) => s + v, 0), 0);
}
