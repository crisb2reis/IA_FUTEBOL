"use client";

import { useEffect, useId, useRef, useState } from "react";
import { fetchJobTracks, resolveArtifactUrl } from "@/lib/api";
import { EventsPanel } from "@/components/EventsPanel";
import { ShapePanel } from "@/components/ShapePanel";
import { LoadPanel } from "@/components/LoadPanel";
import { XtPanel } from "@/components/XtPanel";
import { TelemetryPanel } from "@/components/TelemetryPanel";
import { CameraPanel } from "@/components/CameraPanel";
import { PhysicalPlayers } from "@/components/PhysicalPlayers";
import { HeatmapPanel } from "@/components/HeatmapPanel";
import { PassSummary } from "@/components/PassSummary";
import { formatKmh } from "@/lib/physical";
import type { JobRecord, JobStatus, TrackAggregateRow } from "@/lib/types";
import { analysisTitle, formatDateTime } from "@/lib/analysisTitle";
import { ResultTabs, type ResultTab } from "./ResultTabs";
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

type ResultTabId = "resumo" | "tatica" | "fisico" | "eventos" | "tecnico" | "arquivos";

const RESULT_TABS: ResultTab<ResultTabId>[] = [
  { id: "resumo", label: "Resumo" },
  { id: "tatica", label: "Tática" },
  { id: "fisico", label: "Físico" },
  { id: "eventos", label: "Eventos" },
  { id: "tecnico", label: "Técnico" },
  { id: "arquivos", label: "Arquivos" },
];

function stepIndex(status: JobStatus): number {
  if (status === "queued") return -1;
  return PIPELINE_STEPS.findIndex((s) => s.key === status);
}

export function AnalysisViewer({ job }: AnalysisViewerProps) {
  const headingId = useId();
  const playerRef = useRef<HTMLVideoElement | null>(null);
  const pitchRef = useRef<HTMLVideoElement | null>(null);

  // Keep the 2D pitch video in step with the annotated player (play, pause, seek, speed, drift).
  useEffect(() => {
    const player = playerRef.current;
    const pitch = pitchRef.current;
    if (!player || !pitch) return;
    const DRIFT_S = 0.15;
    const align = () => {
      if (Math.abs(pitch.currentTime - player.currentTime) > DRIFT_S) {
        pitch.currentTime = player.currentTime;
      }
    };
    const onPlay = () => {
      align();
      void pitch.play().catch(() => undefined);
    };
    const onPause = () => pitch.pause();
    const onSeeked = () => {
      pitch.currentTime = player.currentTime;
    };
    const onRate = () => {
      pitch.playbackRate = player.playbackRate;
    };
    player.addEventListener("play", onPlay);
    player.addEventListener("pause", onPause);
    player.addEventListener("seeked", onSeeked);
    player.addEventListener("timeupdate", align);
    player.addEventListener("ratechange", onRate);
    return () => {
      player.removeEventListener("play", onPlay);
      player.removeEventListener("pause", onPause);
      player.removeEventListener("seeked", onSeeked);
      player.removeEventListener("timeupdate", align);
      player.removeEventListener("ratechange", onRate);
    };
  }, [job?.id, job?.artifacts.annotated_video_url, job?.artifacts.pitch_video_url]);
  const [resultTab, setResultTab] = useState<ResultTabId>("resumo");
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
  const pitchUrl = resolveArtifactUrl(job.artifacts.pitch_video_url ?? null);
  // The player shows the annotated video; the original clip is only a fallback if it is missing.
  const activeVideoUrl = annotatedUrl ?? sourceUrl;

  const summaryUrl = resolveArtifactUrl(job.artifacts.summary_url);
  const parquetUrl = resolveArtifactUrl(job.artifacts.tracks_parquet_url);
  // Reports are generated by the API from summary.json; they have no artifact URL of their own.
  const reportCsvUrl = resolveArtifactUrl(`/api/jobs/${encodeURIComponent(job.id)}/report.csv`);
  const reportPdfUrl = resolveArtifactUrl(`/api/jobs/${encodeURIComponent(job.id)}/report.pdf`);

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
            {analysisTitle(job)}
          </h2>
          <p className={styles.subtitle}>
            {formatDateTime(job.created_at)} • Trecho {job.start_time} (+
            {job.duration_s.toFixed(0)}s) •{" "}
            {job.preset === "high_recall" ? "Alta precisão" : "Rápido"}
          </p>
          <p className={styles.jobId}>ID {job.id}</p>
        </div>
        {job.youtube_url ? (
          <a
            href={job.youtube_url}
            target="_blank"
            rel="noopener noreferrer"
            className={styles.ytLink}
          >
            Abrir vídeo no YouTube ↗
          </a>
        ) : null}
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
          </div>
          <video
            key={activeVideoUrl}
            ref={playerRef}
            src={activeVideoUrl}
            controls
            playsInline
            preload="metadata"
            className={styles.videoFrame}
          >
            Seu navegador não suporta reprodução de vídeo HTML5.
          </video>
          {pitchUrl ? (
            <div className={styles.pitchPanel}>
              <div className={styles.pitchPanelTitle}>Campo 2D (105 m × 68 m)</div>
              <video
                key={pitchUrl}
                ref={pitchRef}
                src={pitchUrl}
                muted
                playsInline
                preload="auto"
                aria-label="Campo 2D com as posições dos jogadores e da bola"
                className={styles.pitchVideo}
              />
            </div>
          ) : null}
          {annotatedUrl ? (
            <ul className={styles.videoLegend} aria-label="Legenda do vídeo anotado">
              <li>
                <span className={styles.swatchT1} aria-hidden="true" />
                Time 1 (azul)
              </li>
              <li>
                <span className={styles.swatchT2} aria-hidden="true" />
                Time 2 (vermelho)
              </li>
            </ul>
          ) : null}
        </div>
      ) : null}

      {job.status === "completed" ? (
        <>
          <ResultTabs
            idPrefix={headingId}
            tabs={RESULT_TABS}
            active={resultTab}
            onChange={setResultTab}
          />
          <div
            role="tabpanel"
            id={`${headingId}-panel`}
            aria-labelledby={`${headingId}-tab-${resultTab}`}
          >
      {resultTab === "resumo" && summary ? (
        <>
          <div className={styles.kpiGrid}>
            <div className={styles.kpiCard}>
              <div className={styles.kpiLabel}>Jogadores por quadro</div>
              <div className={styles.kpiValue}>
                {summary.median_players_per_frame !== undefined
                  ? `~${Math.round(summary.median_players_per_frame)}`
                  : summary.unique_player_tracks}
              </div>
              <div className={styles.kpiSub}>
                {summary.max_players_per_frame !== undefined
                  ? `No máximo ${summary.max_players_per_frame} ao mesmo tempo. `
                  : ""}
                {summary.unique_player_tracks} jogadores identificados (Time 1:{" "}
                {summary.team_0_tracks ?? 0} • Time 2: {summary.team_1_tracks ?? 0})
              </div>
            </div>

            <div className={styles.kpiCard}>
              <div className={styles.kpiLabel}>Bola localizada</div>
              <div className={styles.kpiValue}>
                {(summary.ball_detection_rate * 100).toFixed(1)}%
              </div>
              <div className={styles.kpiSub}>dos {summary.processed_frames} quadros analisados</div>
            </div>

            <div className={styles.kpiCard}>
              <div className={styles.kpiLabel}>Campo calibrado</div>
              <div className={styles.kpiValue}>
                {(summary.homography_valid_rate * 100).toFixed(1)}%
              </div>
              <div className={styles.kpiSub}>
                dos quadros com posição no campo ({summary.wide_shot_segments} de{" "}
                {summary.total_segments} planos abertos)
              </div>
            </div>

            <div className={styles.kpiCard}>
              <div className={styles.kpiLabel}>Posições registradas</div>
              <div className={styles.kpiValue}>{summary.total_records}</div>
              <div className={styles.kpiSub}>disponíveis nos arquivos para download</div>
            </div>
          </div>

          {possession ? (
            <div className={styles.possessionCard}>
              <div className={styles.possessionLabels}>
                <span>Time 1 — posse estimada: {possession.team_0.toFixed(1)}%</span>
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
            <div className={styles.noticeBox} role="note" style={{ marginBlockStart: "0.75rem" }}>
              <strong>Atenção: a qualidade do vídeo pode limitar algumas métricas</strong>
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
                  <div className={styles.kpiLabel}>Distância percorrida</div>
                  <div className={styles.kpiValue}>
                    {analytics.physical.total_distance_m.toFixed(0)} m
                  </div>
                  <div className={styles.kpiSub}>
                    Velocidade máxima {formatKmh(analytics.physical.max_speed_mps)} • estimado
                  </div>
                </div>
              ) : null}
              {analytics?.pitch_control ? (
                <div className={styles.kpiCard}>
                  <div className={styles.kpiLabel}>Controle do espaço</div>
                  <div className={styles.kpiValue}>
                    {analytics.pitch_control.team_0_pct.toFixed(1)}% /{" "}
                    {analytics.pitch_control.team_1_pct.toFixed(1)}%
                  </div>
                  <div className={styles.kpiSub}>
                    Área disputada: {analytics.pitch_control.contested_pct.toFixed(1)}% do campo
                  </div>
                </div>
              ) : null}
              {analytics?.expected_threat ? (
                <div className={styles.kpiCard}>
                  <div className={styles.kpiLabel}>Ameaça criada (xT)</div>
                  <div className={styles.kpiValue}>
                    +{analytics.expected_threat.team_0.xt_positive_gain.toFixed(3)} / +
                    {analytics.expected_threat.team_1.xt_positive_gain.toFixed(3)}
                  </div>
                  <div className={styles.kpiSub}>Modelo simplificado por zonas</div>
                </div>
              ) : null}
              {telemetry ? (
                <div className={styles.kpiCard}>
                  <div className={styles.kpiLabel}>Tempo de processamento</div>
                  <div className={styles.kpiValue}>{telemetry.total_seconds.toFixed(0)} s</div>
                  <div className={styles.kpiSub}>
                    {telemetry.fps_effective.toFixed(1)} quadros/s •{" "}
                    {telemetry.gpu?.available ? "GPU" : "processador"}
                  </div>
                </div>
              ) : null}
            </div>
          ) : null}
        </>
      ) : null}

      {resultTab === "arquivos" ? (
        <div className={styles.downloadsRow}>
          {annotatedUrl ? (
            <a
              href={resolveArtifactUrl(`/api/jobs/${job.id}/files/annotated.mp4`) ?? annotatedUrl}
              download
              className={styles.downloadLink}
            >
              <span aria-hidden="true">⬇️</span> Baixar Vídeo Anotado (.mp4)
            </a>
          ) : null}
          {parquetUrl ? (
            <a href={parquetUrl} download className={styles.downloadLink}>
              <span aria-hidden="true">⬇️</span> Baixar Tracks (.parquet)
            </a>
          ) : null}
          {summaryUrl ? (
            <a href={summaryUrl} download className={styles.downloadLink}>
              <span aria-hidden="true">⬇️</span> Baixar Resumo (.json)
            </a>
          ) : null}
          {reportCsvUrl ? (
            <a href={reportCsvUrl} download className={styles.downloadLink}>
              <span aria-hidden="true">📄</span> Baixar Relatório (.csv)
            </a>
          ) : null}
          {reportPdfUrl ? (
            <a href={reportPdfUrl} download className={styles.downloadLink}>
              <span aria-hidden="true">📑</span> Baixar Relatório (.pdf)
            </a>
          ) : null}
        </div>
      ) : null}

      {resultTab === "tatica" ? <ShapePanel shape={analytics?.shape_and_zones} /> : null}

      {resultTab === "fisico" ? <LoadPanel load={analytics?.load} physical={analytics?.physical} /> : null}

      {resultTab === "tatica" ? <XtPanel xt={analytics?.expected_threat} /> : null}

      {resultTab === "tatica" && (tracks.length > 0 || analytics?.pitch_control) ? (
        <TacticalMinimap tracks={tracks} pitchControl={analytics?.pitch_control} />
      ) : null}

      {resultTab === "tecnico" ? <TelemetryPanel telemetry={telemetry} /> : null}

      {resultTab === "fisico" ? <PhysicalPlayers physical={analytics?.physical} /> : null}

      {resultTab === "fisico" ? <HeatmapPanel heatmap={analytics?.heatmap} /> : null}

      {resultTab === "tecnico" ? <CameraPanel gate={summary?.camera_gate} /> : null}

      {resultTab === "eventos" ? <EventsPanel events={summary?.events} /> : null}

      {resultTab === "eventos" ? <PassSummary summary={summary?.events?.pass_summary} defensive={summary?.events?.defensive_summary} /> : null}

      {resultTab === "tecnico" && tracksError ? (
        <div className={styles.errorBox} role="alert" style={{ marginBlockStart: "1rem" }}>
          {tracksError}
        </div>
      ) : null}


      {resultTab === "tecnico" && tracks.length > 0 ? <TracksTable rows={tracks} /> : null}
          </div>
        </>
      ) : null}
    </section>
  );
}
