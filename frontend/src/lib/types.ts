export type JobStatus =
  | "queued"
  | "downloading"
  | "processing"
  | "transcoding"
  | "completed"
  | "failed";

export type PresetName = "default" | "high_recall";

export interface JobArtifacts {
  annotated_video_url: string | null;
  source_video_url: string | null;
  summary_url: string | null;
  tracks_parquet_url: string | null;
  tracks_summary_url: string | null;
}

export interface PossessionProxy {
  team_0: number;
  team_1: number;
}

export interface JobSummary {
  total_segments: number;
  wide_shot_segments: number;
  processed_frames: number;
  total_records: number;
  unique_player_tracks: number;
  raw_player_tracks?: number;
  median_players_per_frame?: number;
  max_players_per_frame?: number;
  min_track_frames_threshold?: number;
  team_0_tracks?: number;
  team_1_tracks?: number;
  ball_detection_rate: number;
  homography_valid_rate: number;
  team_possession_proxy_pct: PossessionProxy | null;
}

export interface JobRecord {
  id: string;
  youtube_url: string;
  video_id: string;
  start_time: string;
  duration_s: number;
  preset: PresetName;
  device: "auto" | "cpu" | "cuda";
  render_video: boolean;
  status: JobStatus;
  stage_message: string;
  error: string | NoneOrString;
  created_at: string;
  updated_at: string;
  completed_at: string | null;
  summary: JobSummary | null;
  artifacts: JobArtifacts;
}

type NoneOrString = string | null;

export interface CreateJobPayload {
  youtube_url: string;
  start_time: string;
  duration_s: number;
  preset: PresetName;
  device: "auto" | "cpu" | "cuda";
  render_video: boolean;
}

export interface TrackAggregateRow {
  segment_id: number;
  track_id: number;
  role: string;
  team_id: number;
  frames_seen: number;
  avg_confidence: number;
  valid_2d_pct: number;
  first_timestamp_s: number;
  last_timestamp_s: number;
  avg_x_2d: number | null;
  avg_y_2d: number | null;
}

export interface TracksSummaryResponse {
  job_id: string;
  total_tracks: number;
  rows: TrackAggregateRow[];
}

export interface HealthResponse {
  status: string;
  ffmpeg_available: boolean;
  work_dir: string;
}
