"use client";

import { formatMb, formatSeconds, gpuSummary, stageRows } from "@/lib/telemetry";
import type { TelemetrySummary } from "@/lib/types";
import styles from "./TelemetryPanel.module.css";

interface TelemetryPanelProps {
  telemetry: TelemetrySummary | undefined;
}

export function TelemetryPanel({ telemetry }: TelemetryPanelProps) {
  if (!telemetry) return null;

  const rows = stageRows(telemetry.stages_seconds);
  const gpu = gpuSummary(telemetry.gpu);
  const cpu = telemetry.cpu_memory;

  return (
    <section className={styles.section} aria-labelledby="telemetry-heading">
      <h3 id="telemetry-heading" className={styles.heading}>Telemetria de execução</h3>

      <dl className={styles.summary}>
        <div><dt>FPS efetivo</dt><dd>{telemetry.fps_effective.toFixed(2)}</dd></div>
        <div><dt>Quadros processados</dt><dd>{telemetry.processed_frames}</dd></div>
        <div><dt>Tempo total</dt><dd>{formatSeconds(telemetry.total_seconds)}</dd></div>
        <div><dt>Dispositivo</dt><dd>{telemetry.device}</dd></div>
      </dl>

      <h4 className={styles.subheading}>Tempo por etapa</h4>
      {rows.length === 0 ? (
        <p className={styles.empty}>Nenhuma etapa registrada.</p>
      ) : (
        <ul className={styles.stages}>
          {rows.map((r) => (
            <li key={r.key} className={styles.stage}>
              <span className={styles.stageName}>{r.name}</span>
              <div className={styles.track} aria-hidden="true">
                <div className={styles.fill} style={{ width: `${r.pct.toFixed(1)}%` }} />
              </div>
              <span className={styles.stageValue}>
                {formatSeconds(r.seconds)} ({r.pct.toFixed(0)}%)
              </span>
            </li>
          ))}
        </ul>
      )}

      <h4 className={styles.subheading}>Recursos</h4>
      <dl className={styles.resources}>
        <div><dt>CPU</dt><dd>{cpu?.cpu_count ?? "não informado"} núcleo(s){cpu?.cpu_percent !== undefined ? ` • ${cpu.cpu_percent.toFixed(0)}% em uso` : ""}</dd></div>
        <div><dt>Memória RAM (RSS)</dt><dd>{formatMb(cpu?.ram_rss_mb)} (pico {formatMb(cpu?.max_rss_mb)})</dd></div>
        <div><dt>GPU</dt><dd className={gpu.available ? undefined : styles.muted}>{gpu.text}</dd></div>
      </dl>
      {cpu?.collector ? <p className={styles.note}>Coletor de recursos: {cpu.collector}.</p> : null}
    </section>
  );
}
