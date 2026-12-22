"use client";

import { useMemo } from "react";
import { formatKmh, formatSprintThreshold, playerRows, teamSprintDistance } from "@/lib/physical";
import { teamLabel } from "@/lib/events";
import type { PhysicalMetricsSummary } from "@/lib/types";
import styles from "./PhysicalPlayers.module.css";

interface PhysicalPlayersProps {
  physical: PhysicalMetricsSummary | undefined;
}

export function PhysicalPlayers({ physical }: PhysicalPlayersProps) {
  const rows = useMemo(() => playerRows(physical?.players), [physical]);

  if (!physical) return null;

  return (
    <section className={styles.section} aria-labelledby="physical-players-heading">
      <h2 id="physical-players-heading" className={styles.heading}>Jogadores (estimado)</h2>
      <p className={styles.note}>
        Distância acima de {formatSprintThreshold(physical.sprint_threshold_mps)}:{" "}
        {teamLabel(0)} {Math.round(teamSprintDistance(physical.players, 0))} m •{" "}
        {teamLabel(1)} {Math.round(teamSprintDistance(physical.players, 1))} m
      </p>
      {rows.length === 0 ? (
        <p className={styles.empty}>Sem dados físicos por jogador nesta análise.</p>
      ) : (
        <div className={styles.tableWrap}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Jogador</th>
                <th>Time</th>
                <th>Distância (m)</th>
                <th>Pico (km/h)</th>
                <th>Dist. acima de {formatSprintThreshold(physical.sprint_threshold_mps)} (m)</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.track_id}>
                  <td>#{row.track_id}</td>
                  <td>{teamLabel(row.team_id)}</td>
                  <td>{Math.round(row.distance_m)}</td>
                  <td>{formatKmh(row.max_speed_mps)}</td>
                  <td>{Math.round(row.sprint_distance_m)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className={styles.disclaimer}>{physical.disclaimer}</p>
    </section>
  );
}
