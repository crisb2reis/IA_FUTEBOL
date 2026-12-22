"use client";

import { useMemo } from "react";
import { passRows } from "@/lib/passes";
import type { DefensiveSummary, PassSummary as PassSummaryData } from "@/lib/types";
import styles from "./PassSummary.module.css";

interface PassSummaryProps {
  summary: PassSummaryData | undefined;
  defensive?: DefensiveSummary;
}

export function PassSummary({ summary, defensive }: PassSummaryProps) {
  const rows = useMemo(() => passRows(summary), [summary]);

  if (!summary) return null;

  return (
    <section className={styles.section} aria-labelledby="pass-summary-heading">
      <h2 id="pass-summary-heading" className={styles.heading}>Passes e ações defensivas</h2>
      <div className={styles.tableWrap}>
        <table className={styles.table}>
          <thead>
            <tr>
              <th>Time</th>
              <th>Certos</th>
              <th>Errados</th>
              <th>Total</th>
              <th>Acerto</th>
              <th title="Bola recuperada de um adversário: inclui desarmes, interceptações e bolas soltas">
                Desarmes
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.teamId}>
                <td>{row.label}</td>
                <td>{row.completed}</td>
                <td>{row.incomplete}</td>
                <td>{row.total}</td>
                <td>{row.accuracy}</td>
                <td>{defensive ? defensive[`team_${row.teamId}`].desarmes : "sem dados"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
