import type {
  CreateJobPayload,
  HealthResponse,
  JobRecord,
  MatchRecord,
  PositionsResponse,
  RegisterMatchPayload,
  TracksSummaryResponse,
} from "./types";

const YOUTUBE_HOSTS = new Set([
  "youtube.com",
  "www.youtube.com",
  "m.youtube.com",
  "music.youtube.com",
  "youtu.be",
  "www.youtu.be",
  "youtube-nocookie.com",
  "www.youtube-nocookie.com",
]);

const VIDEO_ID_RE = /^[A-Za-z0-9_-]{6,20}$/;

export function getApiBaseUrl(): string {
  if (process.env.NEXT_PUBLIC_API_URL) {
    return process.env.NEXT_PUBLIC_API_URL.replace(/\/$/, "");
  }
  if (typeof window !== "undefined" && window.location.hostname) {
    return `http://${window.location.hostname}:8000`;
  }
  return "http://127.0.0.1:8000";
}

export function resolveArtifactUrl(path: string | null): string | null {
  if (!path) return null;
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${getApiBaseUrl()}${path}`;
}

export function extractYouTubeId(rawUrl: string): string | null {
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return null;
    }
    const host = parsed.hostname.toLowerCase();
    if (!YOUTUBE_HOSTS.has(host)) return null;

    let candidate: string | null = null;
    if (host === "youtu.be" || host === "www.youtu.be") {
      candidate = parsed.pathname.split("/").filter(Boolean)[0] ?? null;
    } else {
      const vParam = parsed.searchParams.get("v");
      if (vParam) {
        candidate = vParam;
      } else {
        const parts = parsed.pathname.split("/").filter(Boolean);
        if (parts.length >= 2 && ["shorts", "live", "embed", "v"].includes(parts[0])) {
          candidate = parts[1];
        }
      }
    }
    if (candidate && VIDEO_ID_RE.test(candidate)) {
      return candidate;
    }
    return null;
  } catch {
    return null;
  }
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: unknown };
    if (typeof data.detail === "string") return data.detail;
    if (Array.isArray(data.detail) && data.detail.length > 0) {
      const first = data.detail[0] as { msg?: string };
      if (first?.msg) return first.msg;
    }
  } catch {
    // Ignore JSON parse failures
  }
  return `Erro HTTP ${res.status}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${getApiBaseUrl()}/api/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return (await res.json()) as HealthResponse;
}

export async function listJobs(): Promise<JobRecord[]> {
  const res = await fetch(`${getApiBaseUrl()}/api/jobs`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return (await res.json()) as JobRecord[];
}

export async function createJob(payload: CreateJobPayload): Promise<JobRecord> {
  const res = await fetch(`${getApiBaseUrl()}/api/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return (await res.json()) as JobRecord;
}

export interface UploadJobOptions {
  start_time: string;
  duration_s: number;
  preset: CreateJobPayload["preset"];
  device: CreateJobPayload["device"];
  render_video: boolean;
}

/** Sends a local video as the raw request body; the metadata goes in the query string. */
export async function uploadJob(file: File, options: UploadJobOptions): Promise<JobRecord> {
  const query = new URLSearchParams({
    filename: file.name,
    start_time: options.start_time,
    duration_s: String(options.duration_s),
    preset: options.preset,
    device: options.device,
    render_video: String(options.render_video),
  });
  const res = await fetch(`${getApiBaseUrl()}/api/jobs/upload?${query.toString()}`, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: file,
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return (await res.json()) as JobRecord;
}

export async function getJob(jobId: string): Promise<JobRecord> {
  const res = await fetch(`${getApiBaseUrl()}/api/jobs/${encodeURIComponent(jobId)}`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return (await res.json()) as JobRecord;
}

export async function deleteJob(jobId: string): Promise<void> {
  const res = await fetch(`${getApiBaseUrl()}/api/jobs/${encodeURIComponent(jobId)}`, {
    method: "DELETE",
  });
  if (!res.ok && res.status !== 204) {
    throw new Error(await parseErrorDetail(res));
  }
}

export async function fetchJobTracks(jobId: string): Promise<TracksSummaryResponse> {
  const res = await fetch(
    `${getApiBaseUrl()}/api/jobs/${encodeURIComponent(jobId)}/tracks`,
    { cache: "no-store" },
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return (await res.json()) as TracksSummaryResponse;
}

export async function fetchJobPositions(
  jobId: string,
  opts: { startS?: number; endS?: number; stride?: number } = {},
): Promise<PositionsResponse> {
  const params = new URLSearchParams();
  if (opts.startS !== undefined) params.set("start_s", opts.startS.toFixed(3));
  if (opts.endS !== undefined) params.set("end_s", opts.endS.toFixed(3));
  params.set("stride", String(opts.stride ?? 1));
  const res = await fetch(
    `${getApiBaseUrl()}/api/jobs/${encodeURIComponent(jobId)}/positions?${params.toString()}`,
    { cache: "no-store" },
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return (await res.json()) as PositionsResponse;
}

export async function listMatches(): Promise<MatchRecord[]> {
  const res = await fetch(`${getApiBaseUrl()}/api/matches`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return (await res.json()) as MatchRecord[];
}

export async function getMatch(matchId: string): Promise<MatchRecord> {
  const res = await fetch(`${getApiBaseUrl()}/api/matches/${encodeURIComponent(matchId)}`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return (await res.json()) as MatchRecord;
}

export async function registerMatch(payload: RegisterMatchPayload): Promise<MatchRecord> {
  const res = await fetch(`${getApiBaseUrl()}/api/matches`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return (await res.json()) as MatchRecord;
}

export async function reprocessMatch(matchId: string): Promise<void> {
  const res = await fetch(
    `${getApiBaseUrl()}/api/matches/${encodeURIComponent(matchId)}/reprocess`,
    { method: "POST" },
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
}
