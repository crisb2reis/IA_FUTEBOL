"use client";

import { useMemo } from "react";
import { METHOD_NOTES, TRECHO_LABEL, trechoRows } from "@/lib/trechoEstimates";
import type { JobSummary } from "@/lib/types";
import styles from "./TrechoEstimates.module.css";

interface TrechoEstimatesProps {
  summary: JobSummary;
}

/** Possession, passes and peak speed per team, all estimated for the analysed segment. */
export function TrechoEstimates({ summary }: TrechoEstimatesProps) {
  const rows = useMemo(() => trechoRows(summary), [summary]);
  const possession = summary.team_possession_proxy_pct;

  return (
    <section className={styles.section} aria-labelledby="trecho-estimates-heading">
      <h3 id="trecho-estimates-heading" className={styles.heading}>
        Posse, passes e velocidade{" "}
        <span className={styles.badge} title={`${METHOD_NOTES.possession} ${METHOD_NOTES.passes} ${METHOD_NOTES.speed}`}>
          {TRECHO_LABEL}
        </span>
      </h3>

      {possession ? (
        <div className={styles.possessionBar} aria-hidden="true">
          <div className={styles.team0Bar} style={{ width: `${possession.team_0}%` }} />
          <div className={styles.team1Bar} style={{ width: `${possession.team_1}%` }} />
        </div>
      ) : null}

      <div className={styles.tableWrap}>
        <table className={styles.table}>
          <thead>
            <tr>
              <th>Time</th>
              <th title={METHOD_NOTES.possession}>Posse ({TRECHO_LABEL})</th>
              <th title={METHOD_NOTES.passes}>Passes ({TRECHO_LABEL})</th>
              <th title={METHOD_NOTES.passes}>Acerto</th>
              <th title={METHOD_NOTES.speed}>Velocidade máx. ({TRECHO_LABEL})</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.teamId}>
                <td>{row.label}</td>
                <td>{row.possession}</td>
                <td>{row.passes}</td>
                <td>{row.passAccuracy}</td>
                <td>{row.maxSpeed}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className={styles.note}>
        {TRECHO_LABEL[0].toUpperCase() + TRECHO_LABEL.slice(1)}. {METHOD_NOTES.possession} {METHOD_NOTES.speed}
      </p>
    </section>
  );
}
