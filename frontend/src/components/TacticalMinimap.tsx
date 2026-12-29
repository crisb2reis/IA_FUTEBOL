"use client";

import type { RefObject } from "react";
import { useState } from "react";
import type { PitchControlSummary, TrackAggregateRow } from "@/lib/types";
import { useFramePositions, useVideoTime } from "@/lib/useFramePositions";
import styles from "./AnalysisViewer.module.css";

interface TacticalMinimapProps {
  jobId: string | null;
  videoRef: RefObject<HTMLVideoElement | null>;
  tracks: TrackAggregateRow[];
  pitchControl?: PitchControlSummary | null;
}

const PITCH_L = 105;
const PITCH_W = 68;
const PLAYER_RADIUS = 1.7;
const BALL_RADIUS = 2.6;

interface DrawnPlayer {
  key: string;
  x: number;
  y: number;
  role: string;
  teamId: number;
  label: string;
}

export function TacticalMinimap({ jobId, videoRef, tracks, pitchControl }: TacticalMinimapProps) {
  const [showPlayers, setShowPlayers] = useState(true);
  const [showZones, setShowZones] = useState(true);
  const [showPitchControl, setShowPitchControl] = useState(Boolean(pitchControl));

  const videoTime = useVideoTime(videoRef);
  const positions = useFramePositions(jobId, videoTime, true);
  const frameMode = positions.status === "ready" || positions.status === "loading";
  // While loading, keep the last snapshot of the same job so players do not blink out.
  const snapshot =
    positions.status === "ready" || positions.status === "loading" ? positions.snapshot : null;

  // Fallback (no per-frame data): static per-track averages, without the ball.
  const projectedPlayers = tracks.filter(
    (t) =>
      t.role !== "ball" &&
      t.avg_x_2d !== null &&
      t.avg_y_2d !== null &&
      Number.isFinite(t.avg_x_2d) &&
      Number.isFinite(t.avg_y_2d),
  );

  const drawnPlayers: DrawnPlayer[] = frameMode
    ? (snapshot?.players ?? []).map((p) => ({
        key: `${p.frame_id}-${p.track_id}-${p.role}`,
        x: p.x_2d,
        y: p.y_2d,
        role: p.role,
        teamId: p.team_id,
        label: `ID ${p.track_id} (${p.role})`,
      }))
    : projectedPlayers.map((p) => ({
        key: `${p.segment_id}-${p.track_id}-${p.role}`,
        x: p.avg_x_2d ?? 0,
        y: p.avg_y_2d ?? 0,
        role: p.role,
        teamId: p.team_id,
        label: `ID ${p.track_id} (${p.role})`,
      }));

  const ball = snapshot?.ball ?? null;
  const ballVisible = ball !== null && Number.isFinite(ball.x_2d) && Number.isFinite(ball.y_2d);

  const grid = pitchControl?.team_0_grid;
  const hasGrid = Boolean(grid && grid.length > 0 && grid[0].length > 0);

  if (!frameMode && projectedPlayers.length === 0 && !hasGrid) {
    return null;
  }

  return (
    <div style={{ marginBlockStart: "1rem" }}>
      <div className={styles.videoControls}>
        <strong>Minimapa Tático 2D (105m × 68m)</strong>
        <div className={styles.toggleGroup} role="group" aria-label="Camadas do minimapa">
          <button
            type="button"
            className={`${styles.toggleBtn} ${showPlayers ? styles.toggleBtnActive : ""}`}
            aria-pressed={showPlayers}
            onClick={() => setShowPlayers((v) => !v)}
          >
            Posições
          </button>
          <button
            type="button"
            className={`${styles.toggleBtn} ${showZones ? styles.toggleBtnActive : ""}`}
            aria-pressed={showZones}
            onClick={() => setShowZones((v) => !v)}
          >
            Terços
          </button>
          {hasGrid ? (
            <button
              type="button"
              className={`${styles.toggleBtn} ${showPitchControl ? styles.toggleBtnActive : ""}`}
              aria-pressed={showPitchControl}
              onClick={() => setShowPitchControl((v) => !v)}
            >
              Pitch Control
            </button>
          ) : null}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${PITCH_L} ${PITCH_W}`}
        role="img"
        aria-label="Minimapa tático 2D do campo de futebol"
        style={{
          width: "100%",
          maxWidth: "680px",
          marginInline: "auto",
          borderRadius: "10px",
          background: "#1f5e2c",
          border: "1px solid rgba(255,255,255,0.2)",
          display: "block",
        }}
      >
        {showPitchControl && grid ? (
          <>
            {grid.map((row, ry) => {
              const cellH = PITCH_W / grid.length;
              const cellW = PITCH_L / row.length;
              return row.map((probT0, cx) => {
                const alpha = Math.min(0.65, Math.abs(probT0 - 0.5) * 1.2);
                const fill = probT0 >= 0.5 ? `rgba(56, 152, 255, ${alpha})` : `rgba(240, 74, 62, ${alpha})`;
                return (
                  <rect
                    key={`${ry}-${cx}`}
                    x={cx * cellW}
                    y={ry * cellH}
                    width={cellW + 0.05}
                    height={cellH + 0.05}
                    fill={fill}
                  />
                );
              });
            })}
          </>
        ) : null}

        {/* Pitch markings */}
        <rect x={0.4} y={0.4} width={PITCH_L - 0.8} height={PITCH_W - 0.8} fill="none" stroke="rgba(255,255,255,0.85)" strokeWidth={0.45} />
        <line x1={PITCH_L / 2} y1={0} x2={PITCH_L / 2} y2={PITCH_W} stroke="rgba(255,255,255,0.85)" strokeWidth={0.4} />
        <circle cx={PITCH_L / 2} cy={PITCH_W / 2} r={9.15} fill="none" stroke="rgba(255,255,255,0.85)" strokeWidth={0.4} />
        <rect x={0} y={(PITCH_W - 40.32) / 2} width={16.5} height={40.32} fill="none" stroke="rgba(255,255,255,0.8)" strokeWidth={0.35} />
        <rect x={PITCH_L - 16.5} y={(PITCH_W - 40.32) / 2} width={16.5} height={40.32} fill="none" stroke="rgba(255,255,255,0.8)" strokeWidth={0.35} />

        {showZones ? (
          <>
            <line x1={35} y1={0} x2={35} y2={PITCH_W} stroke="rgba(255,255,255,0.55)" strokeWidth={0.3} strokeDasharray="1.5 1.5" />
            <line x1={70} y1={0} x2={70} y2={PITCH_W} stroke="rgba(255,255,255,0.55)" strokeWidth={0.3} strokeDasharray="1.5 1.5" />
          </>
        ) : null}

        {showPlayers
          ? drawnPlayers.map((p) => {
              const fill =
                p.role === "referee"
                  ? "#f5d800"
                  : p.teamId === 0
                    ? "#3898ff"
                    : p.teamId === 1
                      ? "#f04a3e"
                      : "#cbd5e1";
              const cx = Math.max(1, Math.min(PITCH_L - 1, p.x));
              const cy = Math.max(1, Math.min(PITCH_W - 1, p.y));
              return (
                <circle
                  key={p.key}
                  cx={cx}
                  cy={cy}
                  r={PLAYER_RADIUS}
                  fill={fill}
                  stroke="#ffffff"
                  strokeWidth={0.35}
                >
                  <title>{p.label}</title>
                </circle>
              );
            })
          : null}

        {ballVisible && ball ? (
          <circle
            cx={Math.max(0.5, Math.min(PITCH_L - 0.5, ball.x_2d))}
            cy={Math.max(0.5, Math.min(PITCH_W - 0.5, ball.y_2d))}
            r={BALL_RADIUS}
            fill="#ff9f1c"
            stroke="#111827"
            strokeWidth={0.5}
          >
            <title>{ball.in_bounds ? "Bola" : "Bola (fora do campo)"}</title>
          </circle>
        ) : null}
      </svg>

      {positions.status === "ready" ? (
        <p className={styles.videoControls} style={{ marginBlockStart: "0.5rem", fontSize: "0.85rem" }} role="status">
          {snapshot ? (
            <span>
              Quadro {snapshot.frameId} • {snapshot.timestampS.toFixed(2)} s •{" "}
              {ballVisible ? "bola localizada" : "bola não localizada"}
            </span>
          ) : (
            <span>Sem posições projetadas neste instante • bola não localizada</span>
          )}
        </p>
      ) : null}
      {positions.status === "loading" ? (
        <p style={{ marginBlockStart: "0.5rem", fontSize: "0.85rem" }} role="status">
          Carregando posições do quadro…
        </p>
      ) : null}
      {positions.status === "error" ? (
        <p style={{ marginBlockStart: "0.5rem", fontSize: "0.85rem" }} role="status">
          Posições por quadro indisponíveis ({positions.message}). Mostrando médias por trilha, sem bola.
        </p>
      ) : null}
    </div>
  );
}
