"use client";

import { useMemo, useState } from "react";
import { bandName, loadRows, sprintsByTrack } from "@/lib/load";
import { teamLabel } from "@/lib/events";
import type { LoadSummary, PhysicalMetricsSummary } from "@/lib/types";
import styles from "./LoadPanel.module.css";

interface LoadPanelProps {
  load: LoadSummary | undefined;
  physical: PhysicalMetricsSummary | undefined;
}

export function LoadPanel({ load, physical }: LoadPanelProps) {
  const [situationIdx, setSituationIdx] = useState(0);
  const sprints = useMemo(() => sprintsByTrack(physical?.players), [physical]);

  if (!load || load.situations.length === 0) return null;

  const idx = Math.min(situationIdx, load.situations.length - 1);
  const situation = load.situations[idx];
  const rows = loadRows(situation, load.band_labels, sprints);

  return (
    <section className={styles.section} aria-labelledby="load-heading">
      <div className={styles.titleRow}>
        <h3 id="load-heading" className={styles.heading}>Carga física</h3>
        {load.situations.length > 1 ? (
          <label className={styles.field}>
            <span>Situação</span>
            <select value={idx} onChange={(e) => setSituationIdx(Number(e.target.value))}>
              {load.situations.map((s, i) => (
                <option key={`${s.label}-${i}`} value={i}>{s.label}</option>
              ))}
            </select>
          </label>
        ) : null}
      </div>

      {physical ? (
        <p className={styles.note}>
          Distância total: {Math.round(physical.total_distance_m)} m
          {" • "}{teamLabel(0)}: {Math.round(physical.team_distance_m.team_0)} m
          {" • "}{teamLabel(1)}: {Math.round(physical.team_distance_m.team_1)} m
          {" • "}Sprint acima de {physical.sprint_threshold_mps.toFixed(1)} m/s
        </p>
      ) : null}

      {rows.length === 0 ? (
        <p className={styles.empty}>Nenhum dado de carga nesta situação.</p>
      ) : (
        <div className={styles.tableWrap}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th scope="col">Jogador</th>
                <th scope="col">Equipe</th>
                <th scope="col">Distância (m)</th>
                {load.band_labels.map((b) => (
                  <th key={b} scope="col">{bandName(b)} (m)</th>
                ))}
                <th scope="col">Tempo (s)</th>
                <th scope="col">Sprints</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.track_id}>
                  <td>#{r.track_id}</td>
                  <td>{teamLabel(r.team_id)}</td>
                  <td>{Math.round(r.total_distance_m)}</td>
                  {r.bandDistances.map((d, i) => (
                    <td key={load.band_labels[i]}>{Math.round(d)}</td>
                  ))}
                  <td>{Math.round(r.total_time_s)}</td>
                  <td>{r.sprints ?? "sem dados"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {load.disclaimer ? <p className={styles.disclaimer} role="note">{load.disclaimer}</p> : null}
    </section>
  );
}
