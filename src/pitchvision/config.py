"""Typed configuration loading and validation for PitchVision."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

# Papéis que o detector entrega e o tracker entende. Qualquer outro valor em class_map é erro.
DETECTION_ROLES: tuple[str, ...] = ("player", "goalkeeper", "referee", "ball")


class RuntimeConfig(BaseModel):
    """Runtime execution options."""

    device: Literal["auto", "cpu", "cuda"] = "auto"
    work_dir: Path = Path("data/runs")


class IngestionConfig(BaseModel):
    """Video ingestion parameters for YouTube downloads."""

    max_height: int = Field(default=720, ge=240, le=2160)
    format_selector: str = (
        "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]"
        "/best[height<=720][ext=mp4]/best[height<=720]"
    )


class SegmentationConfig(BaseModel):
    """Scene cut detection and wide-shot pitch filtering options."""

    scene_threshold: float = Field(default=27.0, gt=0.0)
    min_segment_duration_s: float = Field(default=1.5, ge=0.0)
    sample_fps: float = Field(default=2.0, gt=0.0)
    min_grass_ratio: float = Field(default=0.30, ge=0.0, le=1.0)
    grass_hsv_lower: tuple[int, int, int] = (30, 35, 35)
    grass_hsv_upper: tuple[int, int, int] = (90, 255, 255)
    filter_outside_pitch: bool = True
    min_pitch_area_ratio: float = Field(default=0.15, ge=0.05, le=0.9)


class DetectionConfig(BaseModel):
    """Object detection model and class mapping settings."""

    # Mesmo perfil de configs/default.yaml (modelo de futebol com 4 classes).
    model_path: str = "weights/footballdetm2.pt"
    imgsz: int = Field(default=640, ge=320)
    person_conf: float = Field(default=0.30, ge=0.01, le=1.0)
    ball_conf: float = Field(default=0.15, ge=0.01, le=1.0)
    iou_threshold: float = Field(default=0.50, ge=0.05, le=1.0)
    class_map: dict[int, str] = Field(
        default_factory=lambda: {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}
    )

    @field_validator("class_map")
    @classmethod
    def _normalize_roles(cls, value: dict[int, str]) -> dict[int, str]:
        """Normalize role names to lowercase and reject roles the pipeline does not know."""
        if not value:
            raise ValueError("detection.class_map não pode ser vazio")
        normalized: dict[int, str] = {}
        for class_id, role in value.items():
            clean = str(role).strip().lower()
            if clean not in DETECTION_ROLES:
                raise ValueError(
                    f"papel desconhecido {role!r} para a classe {class_id} em detection.class_map; "
                    f"use um dos papéis {', '.join(DETECTION_ROLES)} "
                    "(classes do modelo sem papel devem ser removidas do class_map)"
                )
            normalized[int(class_id)] = clean
        return normalized


class TrackingConfig(BaseModel):
    """Multi-object tracking and ball interpolation settings."""

    tracker_type: Literal["botsort", "bytetrack"] = "botsort"
    gmc_method: Literal["sparseOptFlow", "orb", "ecc", "none"] = "sparseOptFlow"
    track_activation_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    track_low_thresh: float = Field(default=0.10, ge=0.0, le=1.0)
    new_track_thresh: float = Field(default=0.35, ge=0.0, le=1.0)
    lost_track_buffer: int = Field(default=75, ge=1)
    minimum_matching_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    fuse_score: bool = True
    with_reid: bool = False
    reid_model: str = "auto"
    proximity_thresh: float = Field(default=0.50, ge=0.0, le=1.0)
    appearance_thresh: float = Field(default=0.25, ge=0.0, le=1.0)
    min_track_frames: int = Field(default=10, ge=1)
    stitch_max_gap_frames: int = Field(default=25, ge=0)
    stitch_max_dist_px: float = Field(default=110.0, ge=0.0)
    stitch_max_lab_dist: float = Field(default=28.0, ge=0.0)
    stitch_respect_role: bool = True
    ball_max_interp_gap: int = Field(default=6, ge=0)
    ball_max_jump_px_per_frame: float = Field(default=95.0, ge=0.0)
    ball_max_interp_dist_px: float | None = Field(default=None, ge=0.0)
    ball_isolated_min_conf: float = Field(default=0.45, ge=0.0, le=1.0)
    ball_outlier_window_frames: int = Field(default=15, ge=1)


class TeamsConfig(BaseModel):
    """Jersey color clustering parameters."""

    min_torso_pixels: int = Field(default=25, ge=1)
    torso_y_range: tuple[float, float] = (0.20, 0.55)
    torso_x_range: tuple[float, float] = (0.25, 0.75)
    min_samples_for_fit: int = Field(default=20, ge=2)
    max_centroid_distance_lab: float = Field(default=38.0, ge=0.0)
    shadow_l_min: int = Field(default=20, ge=0, le=255)
    glare_l_max: int = Field(default=240, ge=0, le=255)
    glare_chroma_max: float = Field(default=12.0, ge=0.0)
    lightness_weight: float = Field(default=0.7, gt=0.0, le=2.0)
    exclude_non_outfield_from_fit: bool = True


class AnchorPointConfig(BaseModel):
    """Manual pixel-to-pitch coordinate pair for calibration testing."""

    pixel: tuple[float, float]
    pitch_m: tuple[float, float]


class CameraGateConfig(BaseModel):
    """Pre-validation thresholds for input video technical quality."""

    mode: Literal["warn", "strict"] = "warn"
    min_width: int = Field(default=1280, ge=160)
    min_height: int = Field(default=720, ge=120)
    min_fps: float = Field(default=24.0, gt=0.0)
    min_px_per_m_athletes: float = Field(default=8.0, gt=0.0)
    min_px_per_m_ball: float = Field(default=12.0, gt=0.0)
    framing_source: Literal["auto", "panoramic_fixed", "tv_broadcast_cuts"] = "auto"


class CalibrationConfig(BaseModel):
    """Field calibration and homography estimation parameters."""

    mode: Literal["auto", "keypoints", "manual_anchors", "none"] = "auto"
    keypoints_model_path: str | None = None
    # "surface": indices of our own surface keypoints. "pitchvision32": 32-point layout of an external model.
    keypoint_layout: Literal["surface", "pitchvision32"] = "surface"
    keypoints_conf: float = Field(default=0.40, ge=0.05, le=1.0)
    min_keypoints: int = Field(default=4, ge=4)
    ransac_reproj_thresh_px: float = Field(default=12.0, gt=0.0)
    max_reproj_error_px: float = Field(default=20.0, gt=0.0)
    min_inlier_spread_px: float = Field(default=20.0, ge=0.0)
    max_homography_cond: float = Field(default=1e7, gt=1.0)
    ema_alpha: float = Field(default=0.35, gt=0.0, le=1.0)
    max_cached_frames: int = Field(default=15, ge=0)
    lens_camera_matrix: list[list[float]] | None = None
    lens_dist_coeffs: list[float] | None = None
    lens_alpha: float = Field(default=0.0, ge=0.0, le=1.0)
    manual_anchors: list[AnchorPointConfig] | None = None
    # Abaixo deste valor (fração de quadros processados com homografia válida) o minimapa é
    # sinalizado como possivelmente incompleto. 0.5 é um valor INICIAL configurável, sem
    # validação empírica: calibrar com análises reais antes de tratá-lo como referência.
    min_coverage_warn: float = Field(default=0.5, ge=0.0, le=1.0)


class AnalyticsConfig(BaseModel):
    """Physical and tactical sports metrics configuration."""

    enable_physical_metrics: bool = True
    enable_pitch_control: bool = True
    enable_shape_metrics: bool = True
    enable_xt_metrics: bool = True
    sprint_threshold_mps: float = Field(default=7.0, gt=0.0)
    max_speed_mps: float = Field(default=12.5, gt=1.0)
    max_accel_mps2: float = Field(default=10.0, gt=0.5)
    max_step_gap_s: float = Field(default=1.0, gt=0.05)
    # Speed band edges (m/s) splitting walk | jog | run | high intensity | sprint
    speed_band_edges_mps: tuple[float, float, float, float] = (2.0, 4.0, 5.5, 7.0)
    pitch_control_grid: tuple[int, int] = (16, 10)
    xt_grid_shape: tuple[int, int] = (12, 8)


class EventsConfig(BaseModel):
    """Temporal event detection and experimental xG/xA settings."""

    enable_events: bool = True
    enable_experimental_xg_xa: bool = False
    control_radius_m: float = Field(default=3.5, gt=0.2)
    min_pass_dist_m: float = Field(default=4.0, gt=0.5)
    max_pass_duration_s: float = Field(default=4.0, gt=0.2)
    min_shot_speed_mps: float = Field(default=14.0, gt=2.0)
    shot_cooldown_frames: int = Field(default=15, ge=1)
    # Final third starts at this fraction of the pitch length, measured from the team's own goal
    final_third_start_ratio: float = Field(default=2.0 / 3.0, gt=0.5, lt=1.0)
    # Pass/recovery older than this (seconds) no longer explains how the ball entered the final third
    entry_possession_window_s: float = Field(default=3.0, gt=0.0)
    # Momentum index: trailing window length, sampling step, and relative weight of each signal
    momentum_window_s: float = Field(default=30.0, gt=0.0)
    momentum_step_s: float = Field(default=5.0, gt=0.0)
    momentum_weight_possession: float = Field(default=1.0, ge=0.0)
    momentum_weight_entries: float = Field(default=0.5, ge=0.0)
    momentum_weight_shots: float = Field(default=1.0, ge=0.0)


class StatsPanelConfig(BaseModel):
    """Statistics overlay drawn on the annotated video. Each item can be switched off."""

    enabled: bool = False
    show_possession: bool = True
    show_distance: bool = True
    show_final_third_entries: bool = True
    show_shots: bool = True


class TeamColorsConfig(BaseModel):
    """Ring colours for each team in the annotated video, as BGR triplets.

    A value left as ``null`` keeps the colour learned from the jersey clustering (or the
    default palette when no colour was learned).
    """

    team_0_bgr: tuple[int, int, int] | None = None
    team_1_bgr: tuple[int, int, int] | None = None


class ExportConfig(BaseModel):
    """Output rendering and structured export options."""

    stats_panel: StatsPanelConfig = Field(default_factory=StatsPanelConfig)
    team_colors: TeamColorsConfig = Field(default_factory=TeamColorsConfig)
    render_video: bool = True
    write_parquet: bool = True
    write_summary_json: bool = True
    minimap_width: int = Field(default=340, ge=160)
    minimap_opacity: float = Field(default=0.88, gt=0.0, le=1.0)
    show_uncalibrated_minimap: bool = False
    ball_trail_length: int = Field(default=15, ge=0)
    ball_trail_max_jump_px: float = Field(default=160.0, ge=10.0)


class AppConfig(BaseModel):
    """Root PitchVision pipeline configuration."""

    sport: Literal["football"] = "football"
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    teams: TeamsConfig = Field(default_factory=TeamsConfig)
    camera_gate: CameraGateConfig = Field(default_factory=CameraGateConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load YAML configuration from disk or return defaults."""
    if path is None:
        default_path = Path("configs/default.yaml")
        if default_path.exists():
            path = default_path
        else:
            logger.warning(
                "Arquivo de configuração 'configs/default.yaml' não encontrado em %s; "
                "usando os valores padrão do código (perfil de futebol em detection).",
                Path.cwd(),
            )
            return AppConfig()

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return AppConfig.model_validate(raw)
