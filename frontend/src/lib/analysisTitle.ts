import type { JobRecord } from "./types";

/** Human title for an analysis: the uploaded file name, or the YouTube video id. */
export function analysisTitle(job: Pick<JobRecord, "source" | "upload_name" | "video_id">): string {
  if (job.source === "upload" && job.upload_name) return job.upload_name;
  if (job.video_id) return `Vídeo do YouTube (${job.video_id})`;
  return "Análise";
}

/** Local date and time in pt-BR, e.g. "22 de dez. de 2026, 11:40". Invalid input returns "". */
export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString("pt-BR", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}
