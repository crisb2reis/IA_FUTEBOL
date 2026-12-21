"use client";

import { useMemo, useState } from "react";
import {
  EVENT_TYPE_LABELS,
  EVENT_TYPE_ORDER,
  NO_FILTERS,
  actingPlayers,
  applyEventFilters,
  countByType,
  formatMatchTime,
  formatPosition,
  teamLabel,
  type EventFilters,
} from "@/lib/events";
import type { EventType, EventsSummary } from "@/lib/types";
import { PassingNetwork } from "@/components/PassingNetwork";
import { PpdaSummary } from "@/components/PpdaSummary";
import { XgPanel } from "@/components/XgPanel";
import { MomentumChart } from "@/components/MomentumChart";
import { AttackPanel } from "@/components/AttackPanel";
import styles from "./EventsPanel.module.css";

const MAX_ROWS = 200;

const REVIEW_LABELS: Record<string, string> = {
  unreviewed: "Não revisado",
  validated: "Validado",
  rejected: "Rejeitado",
};

interface EventsPanelProps {
  events: EventsSummary | undefined;
}

export function EventsPanel({ events }: EventsPanelProps) {
  const [filters, setFilters] = useState<EventFilters>(NO_FILTERS);

  const list = useMemo(() => events?.events ?? [], [events]);
  const players = useMemo(() => actingPlayers(list), [list]);
  const filtered = useMemo(() => applyEventFilters(list, filters), [list, filters]);
  const shown = filtered.slice(0, MAX_ROWS);
  const totals = useMemo(() => countByType(list), [list]);

  if (!events) {
    return (
      <section className={styles.card} aria-labelledby="events-heading">
        <h2 id="events-heading" className={styles.heading}>Eventos</h2>
        <p className={styles.empty}>
          Eventos não disponíveis nesta análise. Eles são gerados em versões mais recentes do pipeline;
          reprocesse a partida para gerá-los.
        </p>
      </section>
    );
  }

  if (events.total_events === 0) {
    return (
      <section className={styles.card} aria-labelledby="events-heading">
        <h2 id="events-heading" className={styles.heading}>Eventos</h2>
        <p className={styles.empty}>Nenhum evento foi detectado nesta análise.</p>
      </section>
    );
  }

  const setFilter = <K extends keyof EventFilters>(key: K, value: string) => {
    setFilters((prev) => {
      if (value === "all") return { ...prev, [key]: "all" };
      if (key === "type") return { ...prev, type: value as EventType };
      return { ...prev, [key]: Number(value) };
    });
  };

  return (
    <section className={styles.card} aria-labelledby="events-heading">
      <div className={styles.header}>
        <h2 id="events-heading" className={styles.heading}>Eventos</h2>
        <span className={styles.countBadge}>
          {filtered.length} de {list.length}
        </span>
      </div>

      <ul className={styles.chips} aria-label="Total por tipo de evento">
        {EVENT_TYPE_ORDER.map((type) => (
          <li key={type} className={styles.chip}>
            <span>{EVENT_TYPE_LABELS[type]}</span>
            <strong>{totals[type]}</strong>
          </li>
        ))}
      </ul>

      <div className={styles.filters}>
        <label className={styles.field}>
          <span>Tipo</span>
          <select value={filters.type} onChange={(e) => setFilter("type", e.target.value)}>
            <option value="all">Todos</option>
            {EVENT_TYPE_ORDER.map((type) => (
              <option key={type} value={type}>{EVENT_TYPE_LABELS[type]}</option>
            ))}
          </select>
        </label>
        <label className={styles.field}>
          <span>Equipe</span>
          <select value={String(filters.team)} onChange={(e) => setFilter("team", e.target.value)}>
            <option value="all">Todas</option>
            <option value="0">Time 1</option>
            <option value="1">Time 2</option>
          </select>
        </label>
        <label className={styles.field}>
          <span>Jogador</span>
          <select value={String(filters.player)} onChange={(e) => setFilter("player", e.target.value)}>
            <option value="all">Todos</option>
            {players.map((id) => (
              <option key={id} value={id}>#{id}</option>
            ))}
          </select>
        </label>
      </div>

      {filtered.length === 0 ? (
        <p className={styles.empty}>Nenhum evento com estes filtros.</p>
      ) : (
        <div className={styles.tableWrap}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th scope="col">Tempo</th>
                <th scope="col">Tipo</th>
                <th scope="col">Equipe</th>
                <th scope="col">Jogador</th>
                <th scope="col">Destino</th>
                <th scope="col">Posição</th>
                <th scope="col">Confiança</th>
                <th scope="col">Revisão</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((ev) => (
                <tr key={ev.event_id}>
                  <td>{formatMatchTime(ev.timestamp_s)}</td>
                  <td>{EVENT_TYPE_LABELS[ev.event_type]}</td>
                  <td>{teamLabel(ev.team_id)}</td>
                  <td>{ev.actor_track_id !== null ? `#${ev.actor_track_id}` : "-"}</td>
                  <td>{ev.target_track_id !== null ? `#${ev.target_track_id}` : "-"}</td>
                  <td className={styles.nowrap}>{formatPosition(ev.position_m)}</td>
                  <td>{Math.round(ev.confidence * 100)}%</td>
                  <td>
                    <span className={ev.review_status === "unreviewed" ? styles.badgeMuted : styles.badge}>
                      {REVIEW_LABELS[ev.review_status] ?? ev.review_status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {filtered.length > MAX_ROWS ? (
            <p className={styles.note}>
              Mostrando os primeiros {MAX_ROWS} de {filtered.length}. Use os filtros para reduzir a lista.
            </p>
          ) : null}
        </div>
      )}

      <PpdaSummary ppda={events.ppda} />

      <XgPanel data={events.experimental_xg_xa} events={list} />

      <MomentumChart momentum={events.momentum} />

      <AttackPanel entries={events.final_third_entries} shots={events.shots} />

      <PassingNetwork network={events.passing_network} />

      <p className={styles.note}>
        Eventos detectados automaticamente a partir da trajetória da bola. A confiança indica a certeza
        da detecção, não a revisão de um analista.
      </p>
    </section>
  );
}
