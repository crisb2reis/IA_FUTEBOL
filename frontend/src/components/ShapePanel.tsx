"use client";

import { PITCH_LENGTH_M, PITCH_WIDTH_M, clampToPitch, hasShapeData, thirdsBars } from "@/lib/shape";
import type { TeamShapeSummary } from "@/lib/types";
import styles from "./ShapePanel.module.css";

interface ShapePanelProps {
  shape: { team_0: TeamShapeSummary | null; team_1: TeamShapeSummary | null } | undefined;
}

const TEAMS: { key: "team_0" | "team_1"; label: string; colorVar: string }[] = [
  { key: "team_0", label: "Time 1", colorVar: "var(--team-0)" },
  { key: "team_1", label: "Time 2", colorVar: "var(--team-1)" },
];

function TeamShape({ label, team, colorVar }: { label: string; team: TeamShapeSummary | null; colorVar: string }) {
  if (!hasShapeData(team)) {
    return (
      <div className={styles.card}>
        <span className={styles.title}>{label}</span>
        <p className={styles.empty}>Dados insuficientes para estimar a forma.</p>
      </div>
    );
  }
  const centroid = clampToPitch(team.centroid_x_m, team.centroid_y_m);
  return (
    <div className={styles.card}>
      <span className={styles.title}>{label}</span>
      <div className={styles.body}>
        <svg viewBox={`-3 -3 ${PITCH_LENGTH_M + 6} ${PITCH_WIDTH_M + 6}`} role="img"
          aria-label={`Centroide do ${label}: x ${team.centroid_x_m.toFixed(1)} m, y ${team.centroid_y_m.toFixed(1)} m`}>
          <rect x={0} y={0} width={PITCH_LENGTH_M} height={PITCH_WIDTH_M} className={styles.pitch} />
          <line x1={PITCH_LENGTH_M / 2} y1={0} x2={PITCH_LENGTH_M / 2} y2={PITCH_WIDTH_M} className={styles.pitch} />
          <circle cx={centroid.x} cy={centroid.y} r={4} style={{ fill: colorVar }} className={styles.centroid}>
            <title>Centroide: {team.centroid_x_m.toFixed(1)} × {team.centroid_y_m.toFixed(1)} m</title>
          </circle>
        </svg>
        <dl className={styles.list}>
          <div className={styles.row}><dt>Comprimento</dt><dd>{team.avg_length_m.toFixed(1)} m</dd></div>
          <div className={styles.row}><dt>Largura</dt><dd>{team.avg_width_m.toFixed(1)} m</dd></div>
          <div className={styles.row}><dt>Área do bloco</dt><dd>{Math.round(team.avg_compactness_area_m2)} m²</dd></div>
          <div className={styles.row}><dt>Quadros avaliados</dt><dd>{team.frames_evaluated}</dd></div>
        </dl>
      </div>
      <div className={styles.thirds} aria-label="Distribuição pelas faixas do campo">
        {thirdsBars(team).map((bar) => (
          <div key={bar.label} className={styles.thirdRow}>
            <span className={styles.thirdLabel}>{bar.label}</span>
            <div className={styles.track}>
              <div className={styles.fill} style={{ width: `${bar.pct}%`, background: colorVar }} />
            </div>
            <span className={styles.thirdValue}>{bar.pct.toFixed(1)}%</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function ShapePanel({ shape }: ShapePanelProps) {
  if (!shape) return null;
  return (
    <section className={styles.section} aria-labelledby="shape-heading">
      <h3 id="shape-heading" className={styles.heading}>Forma e zonas</h3>
      <div className={styles.grid}>
        {TEAMS.map(({ key, label, colorVar }) => (
          <TeamShape key={key} label={label} team={shape[key]} colorVar={colorVar} />
        ))}
      </div>
    </section>
  );
}
