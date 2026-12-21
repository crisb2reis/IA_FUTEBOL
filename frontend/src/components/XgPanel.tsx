"use client";

import { EVENT_TYPE_LABELS, formatMatchTime, teamLabel } from "@/lib/events";
import { formatXg, isXgEnabled } from "@/lib/xg";
import type { ExperimentalXgXa, MatchEventRecord } from "@/lib/types";
import styles from "./XgPanel.module.css";

interface XgPanelProps {
  data: ExperimentalXgXa | undefined;
  events: MatchEventRecord[];
}

const TEAMS: { key: "team_0" | "team_1"; label: string }[] = [
  { key: "team_0", label: "Time 1" },
  { key: "team_1", label: "Time 2" },
];

export function XgPanel({ data, events }: XgPanelProps) {
  if (!isXgEnabled(data)) return null;

  const eventById = new Map(events.map((ev) => [ev.event_id, ev]));

  return (
    <section className={styles.section} aria-labelledby="xg-heading">
      <div className={styles.titleRow}>
        <h3 id="xg-heading" className={styles.heading}>xG e xA</h3>
        <span className={styles.experimentalBadge}>Experimental</span>
      </div>
      <p className={styles.disclaimer} role="note">{data.disclaimer}</p>

      <div className={styles.grid}>
        {TEAMS.map(({ key, label }) => (
          <div key={key} className={styles.card}>
            <span className={styles.label}>{label}</span>
            <span className={styles.metric}>
              xG <strong>{formatXg(data[key].xg)}</strong>
            </span>
            <span className={styles.metric}>
              xA <strong>{formatXg(data[key].xa)}</strong>
            </span>
          </div>
        ))}
      </div>

      {data.shots.length === 0 ? (
        <p className={styles.empty}>Nenhuma finalização para estimar.</p>
      ) : (
        <div className={styles.tableWrap}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th scope="col">Tempo</th>
                <th scope="col">Tipo</th>
                <th scope="col">Equipe</th>
                <th scope="col">xG</th>
                <th scope="col">Assistência (jogador)</th>
                <th scope="col">xA</th>
              </tr>
            </thead>
            <tbody>
              {data.shots.map((shot) => {
                const ev = eventById.get(shot.event_id);
                return (
                  <tr key={shot.event_id}>
                    <td>{ev ? formatMatchTime(ev.timestamp_s) : "-"}</td>
                    <td>{EVENT_TYPE_LABELS[shot.event_type]}</td>
                    <td>{teamLabel(shot.team_id)}</td>
                    <td>{formatXg(shot.xg)}</td>
                    <td>{shot.assist_track_id !== null ? `#${shot.assist_track_id}` : "-"}</td>
                    <td>{formatXg(shot.xa)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
