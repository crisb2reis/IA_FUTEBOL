"use client";

import { useId, useMemo, useState } from "react";
import type { TrackAggregateRow } from "@/lib/types";
import styles from "./TracksTable.module.css";

interface TracksTableProps {
  rows: TrackAggregateRow[];
}

const ROLE_LABELS: Record<string, string> = {
  player: "Jogador",
  goalkeeper: "Goleiro",
  ball: "Bola",
  referee: "Árbitro",
};

function formatTeamLabel(teamId: number, role: string): { label: string; dotClass: string } {
  if (role === "ball") return { label: "Bola", dotClass: styles.dotNeutral };
  if (role === "referee") return { label: "Arbitragem", dotClass: styles.dotNeutral };
  if (teamId === 0) return { label: "Time 1", dotClass: styles.dotTeam0 };
  if (teamId === 1) return { label: "Time 2", dotClass: styles.dotTeam1 };
  return { label: "Indefinido", dotClass: styles.dotNeutral };
}

export function TracksTable({ rows }: TracksTableProps) {
  const captionId = useId();
  const roleSelectId = useId();
  const showShortId = useId();
  const [roleFilter, setRoleFilter] = useState<string>("all");
  const [showShortTracks, setShowShortTracks] = useState<boolean>(false);

  const hasLongTracks = useMemo(() => rows.some((r) => r.frames_seen >= 10), [rows]);

  const filtered = useMemo(() => {
    return rows.filter((r) => {
      if (roleFilter !== "all" && r.role !== roleFilter) return false;
      if (!showShortTracks && hasLongTracks && r.role !== "ball" && r.frames_seen < 10) {
        return false;
      }
      return true;
    });
  }, [rows, roleFilter, showShortTracks, hasLongTracks]);

  return (
    <div className={styles.section}>
      <div className={styles.toolbar}>
        <h3 className={styles.sectionTitle}>Trajetórias rastreadas ({filtered.length})</h3>
        <search>
          <form className={styles.filterForm} onSubmit={(e) => e.preventDefault()}>
            <label htmlFor={roleSelectId} className={styles.filterLabel}>
              Filtrar papel:
            </label>
            <select
              id={roleSelectId}
              name="role_filter"
              className={styles.filterSelect}
              value={roleFilter}
              onChange={(e) => setRoleFilter(e.target.value)}
            >
              <option value="all">Todos ({rows.length})</option>
              <option value="player">Jogadores</option>
              <option value="goalkeeper">Goleiros</option>
              <option value="ball">Bola</option>
              <option value="referee">Árbitros</option>
            </select>
            {hasLongTracks ? (
              <span className={styles.shortToggle}>
                <input
                  type="checkbox"
                  id={showShortId}
                  name="show_short_tracks"
                  className={styles.shortCheckbox}
                  checked={showShortTracks}
                  onChange={(e) => setShowShortTracks(e.target.checked)}
                />
                <label htmlFor={showShortId}>Mostrar tracks curtos (&lt;10 quadros)</label>
              </span>
            ) : null}
          </form>
        </search>
      </div>

      <div
        tabIndex={0}
        role="region"
        aria-labelledby={captionId}
        className={`${styles.tableWrapper} scroller`}
      >
        {filtered.length === 0 ? (
          <p id={captionId} className={styles.emptyMsg}>
            Nenhum tracking encontrado para este filtro.
          </p>
        ) : (
          <table className={styles.table}>
            <caption id={captionId} className={styles.caption}>
              Resumo por track ID (ordenado por quadros detectados)
            </caption>
            <thead className={styles.thead}>
              <tr>
                <th scope="col">Track</th>
                <th scope="col">Papel</th>
                <th scope="col">Time</th>
                <th scope="col">Segmento</th>
                <th scope="col">Quadros</th>
                <th scope="col">Confiança</th>
                <th scope="col">Projeção 2D</th>
                <th scope="col">Janela (s)</th>
              </tr>
            </thead>
            <tbody className={styles.tbody}>
              {filtered.slice(0, 120).map((row) => {
                const team = formatTeamLabel(row.team_id, row.role);
                return (
                  <tr key={`${row.segment_id}-${row.track_id}-${row.role}`}>
                    <th scope="row">#{row.track_id}</th>
                    <td>{ROLE_LABELS[row.role] ?? row.role}</td>
                    <td>
                      <span className={styles.teamBadge}>
                        <span className={`${styles.dot} ${team.dotClass}`} aria-hidden="true" />
                        {team.label}
                      </span>
                    </td>
                    <td>Seg {row.segment_id}</td>
                    <td>{row.frames_seen}</td>
                    <td>{(row.avg_confidence * 100).toFixed(0)}%</td>
                    <td>{row.valid_2d_pct.toFixed(0)}%</td>
                    <td>
                      {row.first_timestamp_s.toFixed(1)}s – {row.last_timestamp_s.toFixed(1)}s
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
