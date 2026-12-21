"use client";

import { useEffect, useId, useState } from "react";
import { fetchJobTracks, resolveArtifactUrl } from "@/lib/api";
import { EventsPanel } from "@/components/EventsPanel";
import { ShapePanel } from "@/components/ShapePanel";
import { LoadPanel } from "@/components/LoadPanel";
import { XtPanel } from "@/components/XtPanel";
import { TelemetryPanel } from "@/components/TelemetryPanel";
import { CameraPanel } from "@/components/CameraPanel";
import type { JobRecord, JobStatus, TrackAggregateRow } from "@/lib/types";
import { TracksTable } from "./TracksTable";
import { TacticalMinimap } from "./TacticalMinimap";
import styles from "./AnalysisViewer.module.css";

interface AnalysisViewerProps {
  job: JobRecord | null;
}

const PIPELINE_STEPS: { key: JobStatus; label: string }[] = [
  { key: "downloading", label: "1. Download YouTube" },
  { key: "processing", label: "2. Detecção & Tracking" },
  { key: "transcoding", label: "3. Vídeo H.264" },
  { key: "completed", label: "4. Concluído" },
];

function stepIndex(status: JobStatus): number {
  if (status === "queued") return -1;
  return PIPELINE_STEPS.findIndex((s) => s.key === status);
}

export function AnalysisViewer({ job }: AnalysisViewerProps) {
  const headingId = useId();
  const [videoKind, setVideoKind] = useState<"annotated" | "source">("annotated");
  const [tracksState, setTracksState] = useState<{
    jobId: string | null;
    rows: TrackAggregateRow[];
    error: string | null;
  }>({ jobId: null, rows: [], error: null });

  const tracksUrl = job?.status === "completed" ? job.artifacts.tracks_summary_url : null;
  const currentJobId = job?.id ?? null;

  useEffect(() => {
    if (!currentJobId || !tracksUrl) {
      return;
    }

    let cancelled = false;
    fetchJobTracks(currentJobId)
      .then((res) => {
        if (!cancelled) {
          setTracksState({ jobId: currentJobId, rows: res.rows, error: null });
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setTracksState({
            jobId: currentJobId,
            rows: [],
            error:
              err instanceof Error ? err.message : "Erro ao carregar dados de tracking.",
          });
        }
      });

    return () => {
      cancelled = true;
    };
  }, [currentJobId, tracksUrl]);

  const tracks = tracksState.jobId === currentJobId ? tracksState.rows : [];
  const tracksError = tracksState.jobId === currentJobId ? tracksState.error : null;

  if (!job) {
    return (
      <section className={styles.card} aria-labelledby={headingId}>
        <div className={styles.emptyState}>
          <h2 id={headingId} className={styles.emptyTitle}>
            Resultados da análise aparecerão aqui
          </h2>
          <p>
            Envie um link do YouTube ou selecione uma análise anterior no histórico para ver o
            vídeo anotado, o minimapa 2D e as métricas táticas.
          </p>
        </div>
      </section>
    );
  }

  const annotatedUrl = resolveArtifactUrl(job.artifacts.annotated_video_url);
  const sourceUrl = resolveArtifactUrl(job.artifacts.source_video_url);
  const activeVideoUrl =
    videoKind === "annotated" ? annotatedUrl ?? sourceUrl : sourceUrl ?? annotatedUrl;

  const summaryUrl = resolveArtifactUrl(job.artifacts.summary_url);
  const parquetUrl = resolveArtifactUrl(job.artifacts.tracks_parquet_url);

  const isRunning =
    job.status === "queued" ||
    job.status === "downloading" ||
    job.status === "processing" ||
    job.status === "transcoding";

  const currentIdx = stepIndex(job.status);
  const summary = job.summary;
  const possession = summary?.team_possession_proxy_pct;
  const telemetry = summary?.telemetry;
  const analytics = summary?.analytics;
  const framingWarnings = summary?.framing_warnings ?? summary?.camera_gate?.warnings ?? [];

  return (
    <section className={styles.card} aria-labelledby={headingId}>
      <div className={styles.header}>
        <div>
          <h2 id={headingId} className={styles.title}>
            Análise {job.id}
          </h2>
          <p className={styles.subtitle}>
            Trecho {job.start_time} (+{job.duration_s.toFixed(0)}s) • Perfil{" "}
            {job.preset === "high_recall" ? "Alta Precisão (1280px)" : "Rápido (640px)"}
          </p>
        </div>
        <a
          href={job.youtube_url}
          target="_blank"
          rel="noopener noreferrer"
          className={styles.ytLink}
        >
          Abrir vídeo no YouTube ↗
        </a>
      </div>

      {isRunning ? (
        <div className={styles.progressBox} role="status" aria-live="polite">
          <div className={styles.progressTitle}>Processamento em andamento</div>
          <p className={styles.progressMsg}>{job.stage_message}</p>
          <ol className={styles.stepsList}>
            {PIPELINE_STEPS.map((st, idx) => {
              const cls =
                idx < currentIdx
                  ? `${styles.stepItem} ${styles.stepDone}`
                  : idx === currentIdx
                    ? `${styles.stepItem} ${styles.stepCurrent}`
                    : styles.stepItem;
              return (
                <li key={st.key} className={cls}>
                  {st.label}
                </li>
              );
            })}
          </ol>
        </div>
      ) : null}

      {job.status === "failed" ? (
        <div className={styles.errorBox} role="alert">
          <strong>
            <span role="img" aria-label="Erro">
              ❌
            </span>{" "}
            Não foi possível concluir a análise:
          </strong>{" "}
          {job.error || job.stage_message}
        </div>
      ) : null}

      {activeVideoUrl ? (
        <div>
          <div className={styles.videoControls}>
            <strong>Reprodutor de vídeo</strong>
            {annotatedUrl && sourceUrl ? (
              <div className={styles.toggleGroup} role="group" aria-label="Versão do vídeo">
                <button
                  type="button"
                  className={`${styles.toggleBtn} ${
                    videoKind === "annotated" ? styles.toggleBtnActive : ""
                  }`}
                  aria-pressed={videoKind === "annotated"}
                  onClick={() => setVideoKind("annotated")}
                >
                  Vídeo Anotado (IA + 2D)
                </button>
                <button
                  type="button"
                  className={`${styles.toggleBtn} ${
                    videoKind === "source" ? styles.toggleBtnActive : ""
                  }`}
                  aria-pressed={videoKind === "source"}
                  onClick={() => setVideoKind("source")}
                >
                  Clipe Original
                </button>
              </div>
            ) : null}
          </div>
          <video
            key={activeVideoUrl}
            src={activeVideoUrl}
            controls
            playsInline
            preload="metadata"
            className={styles.videoFrame}
          >
            Seu navegador não suporta reprodução de vídeo HTML5.
          </video>
        </div>
      ) : null}

      {summary ? (
        <>
          <div className={styles.kpiGrid}>
            <div className={styles.kpiCard}>
              <div className={styles.kpiLabel}>Jogadores em campo</div>
              <div className={styles.kpiValue}>
                {summary.median_players_per_frame !== undefined
                  ? `~${Math.round(summary.median_players_per_frame)} por quadro`
                  : summary.unique_player_tracks}
              </div>
              <div className={styles.kpiSub}>
                {summary.max_players_per_frame !== undefined
                  ? `Máx. ${summary.max_players_per_frame} simultâneos • `
                  : ""}
                {summary.unique_player_tracks} trajetórias contínuas (T1:{" "}
                {summary.team_0_tracks ?? 0} • T2: {summary.team_1_tracks ?? 0})
              </div>
            </div>

            <div className={styles.kpiCard}>
              <div className={styles.kpiLabel}>Detecção da bola</div>
              <div className={styles.kpiValue}>
                {(summary.ball_detection_rate * 100).toFixed(1)}%
              </div>
              <div className={styles.kpiSub}>{summary.processed_frames} quadros analisados</div>
            </div>

            <div className={styles.kpiCard}>
              <div className={styles.kpiLabel}>Homografia 2D válida</div>
              <div className={styles.kpiValue}>
                {(summary.homography_valid_rate * 100).toFixed(1)}%
              </div>
              <div className={styles.kpiSub}>
                {summary.wide_shot_segments} de {summary.total_segments} planos abertos
              </div>
            </div>

            <div className={styles.kpiCard}>
              <div className={styles.kpiLabel}>Registros salvos</div>
              <div className={styles.kpiValue}>{summary.total_records}</div>
              <div className={styles.kpiSub}>Parquet + JSON tático</div>
            </div>
          </div>

          {possession ? (
            <div className={styles.possessionCard}>
              <div className={styles.possessionLabels}>
                <span>Time 1 (estimativa de posse): {possession.team_0.toFixed(1)}%</span>
                <span>Time 2: {possession.team_1.toFixed(1)}%</span>
              </div>
              <div className={styles.possessionBar} aria-hidden="true">
                <div
                  className={styles.team0Bar}
                  style={{ width: `${possession.team_0}%` }}
                />
                <div
                  className={styles.team1Bar}
                  style={{ width: `${possession.team_1}%` }}
                />
              </div>
            </div>
          ) : null}

          {framingWarnings.length > 0 ? (
            <div className={styles.errorBox} role="note" style={{ marginBlockStart: "0.75rem" }}>
              <strong>Avisos de enquadramento / câmera:</strong>
              <ul style={{ margin: "0.35rem 0 0 1.2rem" }}>
                {framingWarnings.map((warn, idx) => (
                  <li key={idx}>{warn}</li>
                ))}
              </ul>
            </div>
          ) : null}

          {analytics?.physical || analytics?.pitch_control || analytics?.expected_threat || telemetry ? (
            <div className={styles.kpiGrid} style={{ marginBlockStart: "0.75rem" }}>
              {analytics?.physical ? (
                <div className={styles.kpiCard}>
                  <div className={styles.kpiLabel}>Físico (estimado)</div>
                  <div className={styles.kpiValue}>
                    {analytics.physical.total_distance_m.toFixed(0)} m
                  </div>
                  <div className={styles.kpiSub}>
                    Pico {analytics.physical.max_speed_mps.toFixed(1)} m/s • Acel.{" "}
                    {analytics.physical.max_accel_mps2.toFixed(1)} m/s²
                  </div>
                </div>
              ) : null}
              {analytics?.pitch_control ? (
                <div className={styles.kpiCard}>
                  <div className={styles.kpiLabel}>Pitch Control</div>
                  <div className={styles.kpiValue}>
                    {analytics.pitch_control.team_0_pct.toFixed(1)}% /{" "}
                    {analytics.pitch_control.team_1_pct.toFixed(1)}%
                  </div>
                  <div className={styles.kpiSub}>
                    Disputado: {analytics.pitch_control.contested_pct.toFixed(1)}%
                  </div>
                </div>
              ) : null}
              {analytics?.expected_threat ? (
                <div className={styles.kpiCard}>
                  <div className={styles.kpiLabel}>xT Progressão</div>
                  <div className={styles.kpiValue}>
                    +{analytics.expected_threat.team_0.xt_positive_gain.toFixed(3)} / +
                    {analytics.expected_threat.team_1.xt_positive_gain.toFixed(3)}
                  </div>
                  <div className={styles.kpiSub}>Modelo simplificado por zonas</div>
                </div>
              ) : null}
              {telemetry ? (
                <div className={styles.kpiCard}>
                  <div className={styles.kpiLabel}>Performance</div>
                  <div className={styles.kpiValue}>{telemetry.fps_effective.toFixed(1)} FPS</div>
                  <div className={styles.kpiSub}>
                    {telemetry.total_seconds.toFixed(1)}s • {telemetry.device}
                    {telemetry.gpu?.available ? " (GPU)" : ""}
                  </div>
                </div>
              ) : null}
            </div>
          ) : null}
        </>
      ) : null}

      {job.status === "completed" ? (
        <div className={styles.downloadsRow}>
          {annotatedUrl ? (
            <a
              href={resolveArtifactUrl(`/api/jobs/${job.id}/files/annotated.mp4`) ?? annotatedUrl}
              download
              className={styles.downloadLink}
            >
              ⬇️ Baixar Vídeo Anotado (.mp4)
            </a>
          ) : null}
          {parquetUrl ? (
            <a href={parquetUrl} download className={styles.downloadLink}>
              ⬇️ Baixar Tracks (.parquet)
            </a>
          ) : null}
          {summaryUrl ? (
            <a href={summaryUrl} download className={styles.downloadLink}>
              ⬇️ Baixar Resumo (.json)
            </a>
          ) : null}
        </div>
      ) : null}

      {job.status === "completed" ? <ShapePanel shape={analytics?.shape_and_zones} /> : null}

      {job.status === "completed" ? <LoadPanel load={analytics?.load} physical={analytics?.physical} /> : null}

      {job.status === "completed" ? <XtPanel xt={analytics?.expected_threat} /> : null}

      {job.status === "completed" ? <TelemetryPanel telemetry={telemetry} /> : null}

      {job.status === "completed" ? <CameraPanel gate={summary?.camera_gate} /> : null}

      {job.status === "completed" ? <EventsPanel events={summary?.events} /> : null}

      {tracksError ? (
        <div className={styles.errorBox} role="alert" style={{ marginBlockStart: "1rem" }}>
          {tracksError}
        </div>
      ) : null}

      {tracks.length > 0 || analytics?.pitch_control ? (
        <TacticalMinimap tracks={tracks} pitchControl={analytics?.pitch_control} />
      ) : null}

      {tracks.length > 0 ? <TracksTable rows={tracks} /> : null}
    </section>
  );
}
