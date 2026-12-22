"use client";

import { useMemo, useState } from "react";
import { hasHeatmap, heatmapCells, selectedGrid, totalFrames, type HeatmapSelection } from "@/lib/heatmap";
import { teamLabel } from "@/lib/events";
import type { HeatmapSummary } from "@/lib/types";
import styles from "./HeatmapPanel.module.css";

interface HeatmapPanelProps {
  heatmap: HeatmapSummary | undefined;
}

export function HeatmapPanel({ heatmap }: HeatmapPanelProps) {
  const [selectionKey, setSelectionKey] = useState("team:0");

  const selection: HeatmapSelection = useMemo(() => {
    if (selectionKey.startsWith("player:")) {
      return { kind: "player", trackId: Number(selectionKey.slice(7)) };
    }
    return { kind: "team", teamId: selectionKey === "team:1" ? 1 : 0 };
  }, [selectionKey]);

  if (!heatmap) return null;

  if (!hasHeatmap(heatmap)) {
    return (
      <section className={styles.section} aria-labelledby="heatmap-heading">
        <h2 id="heatmap-heading" className={styles.heading}>Mapa de calor</h2>
        <p className={styles.empty}>
          Sem dados de posição no campo nesta análise (exige homografia válida).
        </p>
      </section>
    );
  }

  const grid = selectedGrid(heatmap, selection);
  const cells = grid ? heatmapCells(grid, heatmap.cell_m) : [];
  const [rows, cols] = heatmap.grid_shape;
  const width = cols * heatmap.cell_m;
  const height = rows * heatmap.cell_m;

  return (
    <section className={styles.section} aria-labelledby="heatmap-heading">
      <div className={styles.header}>
        <h2 id="heatmap-heading" className={styles.heading}>Mapa de calor</h2>
        <label className={styles.field}>
          <span>Mostrar</span>
          <select value={selectionKey} onChange={(e) => setSelectionKey(e.target.value)}>
            <option value="team:0">{teamLabel(0)}</option>
            <option value="team:1">{teamLabel(1)}</option>
            {heatmap.players.map((p) => (
              <option key={p.track_id} value={`player:${p.track_id}`}>
                Jogador #{p.track_id} ({teamLabel(p.team_id)})
              </option>
            ))}
          </select>
        </label>
      </div>

      {grid && totalFrames(grid) > 0 ? (
        <svg
          className={styles.pitch}
          viewBox={`-2 -2 ${width + 4} ${height + 4}`}
          role="img"
          aria-label={`Mapa de calor: ${totalFrames(grid)} quadros`}
        >
          <rect x="0" y="0" width={width} height={height} className={styles.pitchBg} />
          {cells.map((c) => (
            <rect
              key={`${c.x}-${c.y}`}
              x={c.x}
              y={c.y}
              width={c.size}
              height={c.size}
              className={styles.cell}
              style={{ opacity: 0.15 + 0.85 * c.intensity }}
            />
          ))}
          <rect x="0" y="0" width={width} height={height} className={styles.pitchLines} />
          <line x1={width / 2} y1="0" x2={width / 2} y2={height} className={styles.pitchLines} />
        </svg>
      ) : (
        <p className={styles.empty}>Sem quadros desta seleção no campo.</p>
      )}

      <p className={styles.disclaimer}>{heatmap.disclaimer}</p>
    </section>
  );
}
