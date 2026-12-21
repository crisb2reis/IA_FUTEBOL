"use client";

import { formatPpda, ppdaDetail } from "@/lib/ppda";
import type { PpdaTeam } from "@/lib/types";
import styles from "./PpdaSummary.module.css";

interface PpdaSummaryProps {
  ppda: { team_0: PpdaTeam; team_1: PpdaTeam } | undefined;
}

const TEAMS: { key: "team_0" | "team_1"; label: string }[] = [
  { key: "team_0", label: "Time 1" },
  { key: "team_1", label: "Time 2" },
];

export function PpdaSummary({ ppda }: PpdaSummaryProps) {
  if (!ppda) return null;
  return (
    <section className={styles.section} aria-labelledby="ppda-heading">
      <h3 id="ppda-heading" className={styles.heading}>PPDA (pressão defensiva)</h3>
      <p className={styles.note}>
        Passes que o adversário conseguiu dar, no seu próprio terço inicial, por cada ação defensiva da equipe
        (recuperação) no terço final do campo dela. Quanto menor o número, mais intensa a pressão.
      </p>
      <div className={styles.grid}>
        {TEAMS.map(({ key, label }) => (
          <div key={key} className={styles.card}>
            <span className={styles.label}>{label} (defendendo)</span>
            <strong className={styles.value}>{formatPpda(ppda[key].ppda)}</strong>
            <span className={styles.detail}>{ppdaDetail(ppda[key])}</span>
          </div>
        ))}
      </div>
    </section>
  );
}
