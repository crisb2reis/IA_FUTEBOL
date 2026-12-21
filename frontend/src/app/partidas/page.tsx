"use client";

import Link from "next/link";
import { MatchHistory } from "@/components/MatchHistory";
import styles from "../page.module.css";

export default function MatchesPage() {
  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <div className={styles.brandRow}>
          <div>
            <h1 className={styles.title}>Histórico de partidas</h1>
            <p className={styles.tagline}>
              Partidas cadastradas, detalhes e reprocessamento a partir dos tracks salvos
            </p>
          </div>
        </div>
        <Link href="/">← Voltar às análises</Link>
      </header>
      <main>
        <MatchHistory />
      </main>
    </div>
  );
}
