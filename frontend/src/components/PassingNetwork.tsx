"use client";

import { useMemo } from "react";
import {
  PITCH_LENGTH_M,
  PITCH_WIDTH_M,
  buildEdges,
  buildNodes,
  teamHasPasses,
} from "@/lib/passingNetwork";
import type { PassingNetworkTeam } from "@/lib/types";
import styles from "./PassingNetwork.module.css";

interface PassingNetworkProps {
  network: { team_0: PassingNetworkTeam; team_1: PassingNetworkTeam } | undefined;
}

const TEAM_NAMES = ["Time 1", "Time 2"] as const;

function PitchLines() {
  const cx = PITCH_LENGTH_M / 2;
  const cy = PITCH_WIDTH_M / 2;
  return (
    <g className={styles.pitch} aria-hidden="true">
      <rect x={0} y={0} width={PITCH_LENGTH_M} height={PITCH_WIDTH_M} />
      <line x1={cx} y1={0} x2={cx} y2={PITCH_WIDTH_M} />
      <circle cx={cx} cy={cy} r={9.15} />
      <rect x={0} y={cy - 20.16} width={16.5} height={40.32} />
      <rect x={PITCH_LENGTH_M - 16.5} y={cy - 20.16} width={16.5} height={40.32} />
    </g>
  );
}

function TeamNetwork({ name, team, colorVar }: { name: string; team: PassingNetworkTeam | undefined; colorVar: string }) {
  const nodes = useMemo(() => buildNodes(team?.nodes ?? []), [team]);
  const edges = useMemo(() => buildEdges(nodes, team?.edges ?? []), [nodes, team]);

  if (!teamHasPasses(team)) {
    return (
      <figure className={styles.figure}>
        <figcaption>{name}</figcaption>
        <p className={styles.empty}>Sem passes completados para esta equipe.</p>
      </figure>
    );
  }

  return (
    <figure className={styles.figure}>
      <figcaption>
        {name} <span className={styles.meta}>• {team?.total_passes} passes</span>
      </figcaption>
      <svg
        viewBox={`-3 -3 ${PITCH_LENGTH_M + 6} ${PITCH_WIDTH_M + 6}`}
        role="img"
        aria-label={`Rede de passes do ${name}: ${team?.total_passes} passes, ${nodes.length} jogadores`}
      >
        <PitchLines />
        <g style={{ color: colorVar }}>
          {edges.map((e) => (
            <line
              key={`${e.from_track_id}-${e.to_track_id}`}
              x1={e.x1}
              y1={e.y1}
              x2={e.x2}
              y2={e.y2}
              strokeWidth={e.strokeWidth}
              className={styles.edge}
            >
              <title>
                #{e.from_track_id} → #{e.to_track_id}: {e.count} passe(s)
              </title>
            </line>
          ))}
        </g>
        {nodes.map((n) => (
          <g key={n.track_id}>
            <circle cx={n.x} cy={n.y} r={n.radius} style={{ fill: colorVar }} className={styles.node}>
              <title>
                #{n.track_id}: {n.passesSent} enviados, {n.passesReceived} recebidos
              </title>
            </circle>
            <text x={n.x} y={n.y - n.radius - 0.8} className={styles.label}>
              #{n.track_id}
            </text>
          </g>
        ))}
      </svg>
    </figure>
  );
}

export function PassingNetwork({ network }: PassingNetworkProps) {
  if (!network) return null;
  return (
    <section className={styles.section} aria-labelledby="passing-heading">
      <h3 id="passing-heading" className={styles.heading}>Rede de passes</h3>
      <p className={styles.note}>
        Nós nas posições médias dos jogadores no campo; o tamanho indica os toques, e a espessura da
        seta indica quantos passes foram feitos entre dois jogadores.
      </p>
      <div className={styles.grid}>
        <TeamNetwork name={TEAM_NAMES[0]} team={network.team_0} colorVar="var(--team-0)" />
        <TeamNetwork name={TEAM_NAMES[1]} team={network.team_1} colorVar="var(--team-1)" />
      </div>
    </section>
  );
}
