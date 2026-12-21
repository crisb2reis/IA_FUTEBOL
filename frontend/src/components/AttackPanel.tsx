"use client";

import { entryRows, shotRows } from "@/lib/attack";
import type { FinalThirdEntries, ShotSummary } from "@/lib/types";
import styles from "./AttackPanel.module.css";

interface AttackPanelProps {
  entries: FinalThirdEntries | undefined;
  shots: ShotSummary | undefined;
}

const TEAMS: { key: "team_0" | "team_1"; label: string }[] = [
  { key: "team_0", label: "Time 1" },
  { key: "team_1", label: "Time 2" },
];

export function AttackPanel({ entries, shots }: AttackPanelProps) {
  if (!entries && !shots) return null;

  return (
    <section className={styles.section} aria-labelledby="attack-heading">
      <h3 id="attack-heading" className={styles.heading}>Ataque</h3>
      <div className={styles.grid}>
        {entries
          ? TEAMS.map(({ key, label }) => (
              <div key={`entries-${key}`} className={styles.card}>
                <span className={styles.title}>{label}: entradas no terço final</span>
                <dl className={styles.list}>
                  {entryRows(entries[key]).map((row) => (
                    <div key={row.label} className={styles.row}>
                      <dt>{row.label}</dt>
                      <dd>{row.value}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            ))
          : null}
        {shots
          ? TEAMS.map(({ key, label }) => (
              <div key={`shots-${key}`} className={styles.card}>
                <span className={styles.title}>{label}: finalizações</span>
                <dl className={styles.list}>
                  {shotRows(shots[key]).map((row) => (
                    <div key={row.label} className={styles.row}>
                      <dt>{row.label}</dt>
                      <dd>{row.value}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            ))
          : null}
      </div>
      {entries ? (
        <p className={styles.note}>
          Entrada no terço final: a bola passa do limite de {Math.round(entries.start_ratio * 100)}% do campo
          em direção ao gol adversário, com a posse da equipe.
        </p>
      ) : null}
    </section>
  );
}
