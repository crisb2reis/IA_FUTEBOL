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

export interface TelemetrySummary {
  device: string;
  total_seconds: number;
  processed_frames: number;
  fps_effective: number;
  stages_seconds: Record<string, number>;
  cpu_memory?: {
    cpu_count?: number;
    cpu_percent?: number;
    ram_rss_mb?: number;
    max_rss_mb?: number;
    collector?: string;
  };
  gpu?: {
    available: boolean;
    device_name?: string;
    memory_allocated_mb?: number;
    max_memory_allocated_mb?: number;
  };
}

export interface PitchControlSummary {
  frames_evaluated: number;
  grid_shape: [number, number];
  team_0_pct: number;
  team_1_pct: number;
  team_0_dominant_pct: number;
  team_1_dominant_pct: number;
  contested_pct: number;
  team_0_grid: number[][];
}

export interface TeamShapeSummary {
  frames_evaluated: number;
  avg_length_m: number;
  avg_width_m: number;
  avg_compactness_area_m2: number;
  centroid_x_m: number;
  centroid_y_m: number;
  thirds_pct: {
    x_0_35: number;
    x_35_70: number;
    x_70_105: number;
  };
}

export interface PhysicalMetricsSummary {
  disclaimer?: string;
  sprint_threshold_mps: number;
  total_distance_m: number;
  max_speed_mps: number;
  max_accel_mps2: number;
  team_distance_m: {
    team_0: number;
    team_1: number;
  };
  players?: PhysicalPlayerSummary[];
}

export interface PhysicalPlayerSummary {
  segment_id: number;
  track_id: number;
  team_id: number;
  distance_m: number;
  max_speed_mps: number;
  sprint_count: number;
  sprint_distance_m: number;
}

export interface LoadPlayerSummary {
  track_id: number;
  team_id: number;
  total_distance_m: number;
  distance_by_band_m: Record<string, number>;
  time_by_band_s: Record<string, number>;
}

export interface LoadSituationSummary {
  label: string;
  segment_id: number | null;
  start_s: number | null;
  end_s: number | null;
  players: LoadPlayerSummary[];
}

export interface LoadSummary {
  disclaimer?: string;
  band_labels: string[];
  band_edges_mps: number[];
  situations: LoadSituationSummary[];
}

export interface ExpectedThreatSummary {
  status: string;
  grid_shape?: [number, number];
  assumption?: string;
  team_0: {
    frames_with_possession: number;
    mean_xt: number;
    max_xt: number;
    xt_net_delta: number;
    xt_positive_gain: number;
    progression_steps: number;
  };
  team_1: {
    frames_with_possession: number;
    mean_xt: number;
    max_xt: number;
    xt_net_delta: number;
    xt_positive_gain: number;
    progression_steps: number;
  };
}

export interface AnalyticsSummary {
  physical?: PhysicalMetricsSummary;
  pitch_control?: PitchControlSummary | null;
  shape_and_zones?: {
    team_0: TeamShapeSummary | null;
    team_1: TeamShapeSummary | null;
  };
  expected_threat?: ExpectedThreatSummary | null;
  load?: LoadSummary;
  heatmap?: HeatmapSummary;
}

export interface HeatmapPlayer {
  track_id: number;
  team_id: number;
  frames: number;
  grid: number[][];
}

/** Occupancy counts per cell. Grids are indexed grid[row = y][col = x]. */
export interface HeatmapSummary {
  disclaimer?: string;
  status: "ok" | "sem dados";
  cell_m: number;
  grid_shape: [number, number];
  pitch_m: { length: number; width: number };
  teams: { team_0: number[][] | null; team_1: number[][] | null };
  players: HeatmapPlayer[];
}

export interface CameraGateSummary {
  mode: "warn" | "strict";
  passed: boolean;
  width: number;
  height: number;
  fps: number;
  estimated_px_per_m?: number;
  framing_type?: string;
  warnings: string[];
}

export interface CalibrationCoverageBlock {
  /** Processed frames (denominator); null when the pipeline did not record the count. */
  frames_processed: number | null;
  valid_frames: number;
  /** Fraction in [0, 1]; null when there is no data. */
  coverage: number | null;
  /** "ok" when coverage is computed, "sem dados" when it is null. */
  status: "ok" | "sem dados";
}

export interface CalibrationCoverage {
  total: CalibrationCoverageBlock;
  segments: (CalibrationCoverageBlock & { segment_id: number })[];
  warn_threshold: number;
  low: boolean;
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
  calibration_coverage?: CalibrationCoverage;
  team_possession_proxy_pct: PossessionProxy | null;
  telemetry?: TelemetrySummary;
  analytics?: AnalyticsSummary;
  events?: EventsSummary;
  camera_gate?: CameraGateSummary;
  framing_warnings?: string[];
}

export interface JobRecord {
  id: string;
  /** Null for jobs created from an uploaded file. */
  youtube_url: string | null;
  video_id: string | null;
  source: "youtube" | "upload";
  upload_name: string | null;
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

export interface PositionPoint {
  frame_id: number;
  timestamp_s: number;
  track_id: number;
  role: string;
  team_id: number;
  x_2d: number;
  y_2d: number;
  in_bounds: boolean;
}

export interface PositionsResponse {
  job_id: string;
  stride: number;
  start_s: number | null;
  end_s: number | null;
  total_points: number;
  points: PositionPoint[];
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

export type EventType =
  | "pass"
  | "pass_incomplete"
  | "shot"
  | "goal"
  | "recovery"
  | "turnover";

export interface MatchEventRecord {
  event_id: number;
  segment_id: number;
  frame_id: number;
  timestamp_s: number;
  event_type: EventType;
  team_id: number;
  actor_track_id: number | null;
  target_track_id: number | null;
  position_m: { x: number; y: number };
  end_position_m: { x: number; y: number } | null;
  confidence: number;
  review_status: "unreviewed" | "validated" | "rejected";
  metadata: Record<string, unknown>;
}

export interface PassingNetworkNode {
  track_id: number;
  passes_sent: number;
  passes_received: number;
  avg_x_m: number;
  avg_y_m: number;
}

export interface PassingNetworkEdge {
  from_track_id: number;
  to_track_id: number;
  count: number;
}

export interface PassingNetworkTeam {
  nodes: PassingNetworkNode[];
  edges: PassingNetworkEdge[];
  total_passes: number;
}

export interface EventsSummary {
  total_events: number;
  counts_by_type: Partial<Record<EventType, number>>;
  events: MatchEventRecord[];
  passing_network?: {
    team_0: PassingNetworkTeam;
    team_1: PassingNetworkTeam;
  };
  ppda?: {
    team_0: PpdaTeam;
    team_1: PpdaTeam;
  };
  experimental_xg_xa?: ExperimentalXgXa;
  momentum?: MomentumSummary;
  final_third_entries?: FinalThirdEntries;
  shots?: ShotSummary;
  pass_summary?: PassSummary;
  defensive_summary?: DefensiveSummary;
}

export interface DefensiveSummaryTeam {
  /** Ball wins from an opponent (tackles, interceptions, loose balls). */
  desarmes: number;
}

export interface DefensiveSummary {
  team_0: DefensiveSummaryTeam;
  team_1: DefensiveSummaryTeam;
}

export interface PassSummaryTeam {
  completed: number;
  incomplete: number;
  total: number;
  /** Null when the team has no passes. */
  accuracy_pct: number | null;
}

export interface PassSummary {
  team_0: PassSummaryTeam;
  team_1: PassSummaryTeam;
}

export type EntryType = "pass" | "recovery" | "carry";

export interface FinalThirdEntryTeam {
  entries: number;
  by_type: Record<EntryType, number>;
}

export interface FinalThirdEntries {
  start_ratio: number;
  team_0: FinalThirdEntryTeam;
  team_1: FinalThirdEntryTeam;
  entries: { segment_id: number; timestamp_s: number; team_id: number; entry_type: EntryType; track_id: number | null }[];
  by_track_id: Record<string, number>;
}

export interface ShotSummaryTeam {
  shots: number;
  on_target: number;
  off_target: number;
  unclassified: number;
  goals: number;
}

export interface ShotSummary {
  team_0: ShotSummaryTeam;
  team_1: ShotSummaryTeam;
}

export interface MomentumPoint {
  timestamp_s: number;
  momentum: number;
  team_0_score: number;
  team_1_score: number;
}

/** Momentum in [-1, 1]: positive favours Time 1 (team 0), negative favours Time 2. */
export interface MomentumSummary {
  experimental: true;
  disclaimer: string;
  window_s: number;
  step_s: number;
  series: MomentumPoint[];
}

export interface ExperimentalShot {
  event_id: number;
  event_type: "shot" | "goal";
  team_id: number;
  xg: number;
  xa: number;
  assist_track_id: number | null;
  experimental: true;
}

/** Enabled: totals and shot list. Disabled: only the status and disclaimer, no numbers. */
export type ExperimentalXgXa =
  | {
      experimental: true;
      status: "experimental";
      disclaimer: string;
      team_0: { xg: number; xa: number };
      team_1: { xg: number; xa: number };
      shots: ExperimentalShot[];
    }
  | {
      experimental: true;
      status: "disabled";
      disclaimer: string;
    };

/** PPDA of the team that defends: its key is the defending team. */
export interface PpdaTeam {
  ppda: number | null;
  opponent_passes_allowed: number;
  defensive_actions: number;
}

export interface MatchRecord {
  match_id: string;
  name: string;
  source: string;
  status: string;
  created_at: string;
  updated_at: string;
  model_path: string | null;
  config_version: string;
  params: Record<string, unknown>;
  artifacts: Record<string, string>;
}

export interface RegisterMatchPayload {
  match_id: string;
  name: string;
  source: string;
}
