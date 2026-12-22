"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { AnalysisForm } from "@/components/AnalysisForm";
import { AnalysisViewer } from "@/components/AnalysisViewer";
import { JobList } from "@/components/JobList";
import { deleteJob, fetchHealth, listJobs } from "@/lib/api";
import type { JobRecord } from "@/lib/types";
import styles from "./page.module.css";

export default function HomePage() {
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  // The form starts open and folds away after a job is sent, so the results get the space.
  const [formOpen, setFormOpen] = useState(true);

  const hasActiveJobs = jobs.some(
    (j) =>
      j.status === "queued" ||
      j.status === "downloading" ||
      j.status === "processing" ||
      j.status === "transcoding",
  );

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        await fetchHealth();
        const fetched = await listJobs();
        if (!active) return;
        setBackendOnline(true);
        setJobs(fetched);
        setSelectedJobId((prev) => {
          if (prev && fetched.some((j) => j.id === prev)) return prev;
          return fetched[0]?.id ?? null;
        });
      } catch {
        if (active) setBackendOnline(false);
      }
    };

    void poll();
    const intervalMs = hasActiveJobs ? 2000 : 10000;
    const timer = window.setInterval(() => {
      void poll();
    }, intervalMs);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [hasActiveJobs]);

  const handleJobCreated = (job: JobRecord) => {
    setActionError(null);
    setJobs((prev) => [job, ...prev.filter((j) => j.id !== job.id)]);
    setSelectedJobId(job.id);
    setFormOpen(false);
    setBackendOnline(true);
  };

  const handleDeleteJob = async (jobId: string) => {
    setActionError(null);
    try {
      await deleteJob(jobId);
      setJobs((prev) => {
        const next = prev.filter((j) => j.id !== jobId);
        if (selectedJobId === jobId) {
          setSelectedJobId(next[0]?.id ?? null);
        }
        return next;
      });
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : "Erro ao excluir análise.",
      );
    }
  };

  const selectedJob = jobs.find((j) => j.id === selectedJobId) ?? null;

  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <div className={styles.brandRow}>
          <div className={styles.logoBadge} aria-hidden="true">
            PV
          </div>
          <div>
            <h1 className={styles.title}>PitchVision Studio</h1>
            <p className={styles.tagline}>
              Análise tática de futebol por Visão Computacional a partir de vídeos do YouTube
            </p>
          </div>
        </div>

        <Link href="/partidas">Histórico de partidas →</Link>

        <div
          className={`${styles.healthPill} ${
            backendOnline === true
              ? styles.healthOk
              : backendOnline === false
                ? styles.healthOffline
                : ""
          }`}
          role="status"
          aria-live="polite"
        >
          {backendOnline === true ? (
            <>
              <span aria-hidden="true">✅</span> API PitchVision conectada
            </>
          ) : backendOnline === false ? (
            <>
              <span aria-hidden="true">⚠️</span> API PitchVision offline
            </>
          ) : (
            <>
              <span aria-hidden="true">⏳</span> Verificando API...
            </>
          )}
        </div>
      </header>

      {backendOnline === false ? (
        <div className={styles.offlineBanner} role="alert">
          <strong>Backend Python desconectado.</strong> Inicie o servidor da API em{" "}
          <code className={styles.offlineCode}>/home/cristiano/dev/IA_futebol</code> com{" "}
          <code className={styles.offlineCode}>.venv/bin/pitchvision serve</code> para
          baixar e processar vídeos do YouTube.
        </div>
      ) : null}

      {actionError ? (
        <div className={styles.offlineBanner} role="alert">
          {actionError}
        </div>
      ) : null}

      <main className={styles.workspace}>
        <section className={styles.historyRail} aria-label="Histórico de análises">
          <JobList
            jobs={jobs}
            selectedJobId={selectedJobId}
            onSelect={(id) => setSelectedJobId(id)}
            onDelete={handleDeleteJob}
          />
        </section>

        <details
          className={styles.formArea}
          open={formOpen}
          onToggle={(event) => setFormOpen(event.currentTarget.open)}
        >
          <summary className={styles.formSummary}>
            <span>Nova análise</span>
            <span className={styles.formHint} aria-hidden="true">
              {formOpen ? "Recolher" : "Expandir"}
            </span>
          </summary>
          <div className={styles.formBody}>
            <AnalysisForm onJobCreated={handleJobCreated} />
          </div>
        </details>

        <div className={styles.viewerArea}>
          <AnalysisViewer key={selectedJob?.id ?? "empty"} job={selectedJob} />
        </div>
      </main>
    </div>
  );
}
