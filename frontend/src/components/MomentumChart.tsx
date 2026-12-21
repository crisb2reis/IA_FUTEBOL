"use client";

import { useMemo } from "react";
import { findPeaks, toChartPoints } from "@/lib/momentum";
import { formatMatchTime } from "@/lib/events";
import type { MomentumSummary } from "@/lib/types";
import styles from "./MomentumChart.module.css";

const WIDTH = 600;
const HEIGHT = 160;

interface MomentumChartProps {
  momentum: MomentumSummary | undefined;
}

export function MomentumChart({ momentum }: MomentumChartProps) {
  const points = useMemo(
    () => (momentum ? toChartPoints(momentum.series, WIDTH, HEIGHT) : []),
    [momentum],
  );
  const peaks = useMemo(() => (momentum ? findPeaks(momentum.series) : null), [momentum]);

  if (!momentum) return null;

  const { series } = momentum;
  const polyline = points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const indexOf = (target: MomentumSummary["series"][number] | null) =>
    target ? series.indexOf(target) : -1;
  const peak1 = indexOf(peaks?.team0 ?? null);
  const peak2 = indexOf(peaks?.team1 ?? null);

  return (
    <section className={styles.section} aria-labelledby="momentum-heading">
      <div className={styles.titleRow}>
        <h3 id="momentum-heading" className={styles.heading}>Momentum</h3>
        <span className={styles.experimentalBadge}>Experimental</span>
      </div>
      <p className={styles.disclaimer} role="note">{momentum.disclaimer}</p>

      {series.length === 0 ? (
        <p className={styles.empty}>Sem dados de momentum para esta análise.</p>
      ) : (
        <>
          <svg viewBox={`-6 -6 ${WIDTH + 12} ${HEIGHT + 12}`} role="img"
            aria-label="Gráfico de momentum ao longo do tempo. Acima da linha, vantagem do Time 1; abaixo, do Time 2.">
            <line x1={0} y1={HEIGHT / 2} x2={WIDTH} y2={HEIGHT / 2} className={styles.zero} />
            <text x={-4} y={10} className={styles.axis} textAnchor="end">Time 1</text>
            <text x={-4} y={HEIGHT - 2} className={styles.axis} textAnchor="end">Time 2</text>
            <polyline points={polyline} className={styles.line} />
            {peak1 >= 0 && points[peak1] ? (
              <circle cx={points[peak1].x} cy={points[peak1].y} r={3.5} className={styles.peak1}>
                <title>Pico do Time 1 em {formatMatchTime(series[peak1].timestamp_s)}</title>
              </circle>
            ) : null}
            {peak2 >= 0 && points[peak2] ? (
              <circle cx={points[peak2].x} cy={points[peak2].y} r={3.5} className={styles.peak2}>
                <title>Pico do Time 2 em {formatMatchTime(series[peak2].timestamp_s)}</title>
              </circle>
            ) : null}
          </svg>

          <div className={styles.footer}>
            <span>
              {formatMatchTime(series[0].timestamp_s)} – {formatMatchTime(series[series.length - 1].timestamp_s)}
            </span>
            <span>Janela de {momentum.window_s}s • passo de {momentum.step_s}s</span>
          </div>
        </>
      )}
    </section>
  );
}
