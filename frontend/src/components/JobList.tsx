"use client";

import { useId } from "react";
import type { JobRecord, JobStatus } from "@/lib/types";
import styles from "./JobList.module.css";

interface JobListProps {
  /** Fill the height of a sticky rail and scroll inside it instead of capping at a fixed height. */
  fill?: boolean;
  jobs: JobRecord[];
  selectedJobId: string | null;
  onSelect: (jobId: string) => void;
  onDelete: (jobId: string) => void;
}

const STATUS_META: Record<JobStatus, { icon: string; label: string; kind: "active" | "ok" | "err" }> = {
  queued: { icon: "⏳", label: "Na fila", kind: "active" },
  downloading: { icon: "⬇️", label: "Baixando", kind: "active" },
  processing: { icon: "🧠", label: "Analisando IA", kind: "active" },
  transcoding: { icon: "🎞️", label: "Codificando MP4", kind: "active" },
  completed: { icon: "✅", label: "Concluída", kind: "ok" },
  failed: { icon: "❌", label: "Falhou", kind: "err" },
};

export function JobList({ fill = false, jobs, selectedJobId, onSelect, onDelete }: JobListProps) {
  const headingId = useId();

  return (
    <section
      className={`${styles.card} ${fill ? styles.fill : ""}`}
      aria-labelledby={headingId}
    >
      <div className={styles.header}>
        <h2 id={headingId} className={styles.heading}>
          Histórico de análises
        </h2>
        <span className={styles.countBadge}>{jobs.length}</span>
      </div>

      {jobs.length === 0 ? (
        <p className={styles.empty}>
          Nenhuma análise enviada ainda. Cole um link do YouTube ao lado para começar.
        </p>
      ) : (
        <ul className={`${styles.list} ${fill ? styles.listFill : ""} scroller`}>
          {jobs.map((job) => {
            const meta = STATUS_META[job.status];
            const isSelected = job.id === selectedJobId;
            const isActive = meta.kind === "active";
            const pillClass =
              meta.kind === "ok"
                ? styles.statusCompleted
                : meta.kind === "err"
                  ? styles.statusFailed
                  : styles.statusActive;

            return (
              <li
                key={job.id}
                className={`${styles.item} ${isSelected ? styles.itemSelected : ""}`}
              >
                <button
                  type="button"
                  className={styles.selectBtn}
                  onClick={() => onSelect(job.id)}
                  aria-current={isSelected ? "true" : undefined}
                >
                  <div className={styles.topRow}>
                    <span className={styles.videoId}>
                      {job.source === "upload" ? `arquivo: ${job.upload_name ?? ""}` : `yt:${job.video_id}`}
                    </span>
                    <span className={`${styles.statusPill} ${pillClass}`}>
                      <span aria-hidden="true">{meta.icon}</span> {meta.label}
                    </span>
                  </div>
                  <div className={styles.metaRow}>
                    Início {job.start_time} • {job.duration_s.toFixed(0)}s •{" "}
                    {job.preset === "high_recall" ? "1280px" : "640px"}
                  </div>
                </button>
                <button
                  type="button"
                  className={styles.deleteBtn}
                  disabled={isActive}
                  onClick={() => onDelete(job.id)}
                  aria-label={`Excluir análise ${job.id}`}
                  title={
                    isActive
                      ? "Aguarde a conclusão para excluir"
                      : "Excluir análise e arquivos"
                  }
                >
                  🗑️
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
