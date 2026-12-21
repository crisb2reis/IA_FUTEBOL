"use client";

import { formatSignedXt, formatXt, teamHasXt, type XtTeam } from "@/lib/xt";
import type { ExpectedThreatSummary } from "@/lib/types";
import styles from "./XtPanel.module.css";

interface XtPanelProps {
  xt: ExpectedThreatSummary | null | undefined;
}

type Row = { label: string; value: (t: XtTeam) => string };

const ROWS: Row[] = [
  { label: "Quadros com posse", value: (t) => String(t.frames_with_possession) },
  { label: "xT médio", value: (t) => formatXt(t.mean_xt) },
  { label: "xT máximo", value: (t) => formatXt(t.max_xt) },
  { label: "Saldo líquido de xT", value: (t) => formatSignedXt(t.xt_net_delta) },
  { label: "Ganho positivo de xT", value: (t) => formatSignedXt(t.xt_positive_gain) },
  { label: "Progressões", value: (t) => String(t.progression_steps) },
];

export function XtPanel({ xt }: XtPanelProps) {
  if (!xt) return null;

  const teams = [
    { label: "Time 1", team: xt.team_0 },
    { label: "Time 2", team: xt.team_1 },
  ];
  const anyData = teams.some((t) => teamHasXt(t.team));

  return (
    <section className={styles.section} aria-labelledby="xt-heading">
      <div className={styles.titleRow}>
        <h3 id="xt-heading" className={styles.heading}>Ameaça (xT)</h3>
        <span className={styles.modelBadge}>Modelo simplificado</span>
      </div>
      <p className={styles.note}>
        O xT mede quanto a bola ganha de valor ao avançar entre zonas do campo. Este é um modelo
        simplificado: os números servem para comparar tendências, não para medir valor absoluto.
        {xt.assumption ? <> Premissa: {xt.assumption}.</> : null}
      </p>

      {!anyData ? (
        <p className={styles.empty}>Dados insuficientes para estimar o xT nesta análise.</p>
      ) : (
        <div className={styles.tableWrap}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th scope="col">Métrica</th>
                {teams.map((t) => (
                  <th key={t.label} scope="col">{t.label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ROWS.map((row) => (
                <tr key={row.label}>
                  <th scope="row">{row.label}</th>
                  {teams.map((t) => (
                    <td key={t.label}>{teamHasXt(t.team) ? row.value(t.team) : "sem dados"}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
