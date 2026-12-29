"""Pydantic schemas and YouTube URL validation for the PitchVision API."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel, Field, field_validator

from pitchvision.ingestion.youtube import parse_timestamp_seconds

JobStatus = Literal[
    "queued",
    "downloading",
    "processing",
    "transcoding",
    "completed",
    "failed",
]

PresetName = Literal["default", "high_recall"]

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")


def extract_youtube_video_id(url: str) -> str:
    """Validate a YouTube URL and extract its video ID."""
    raw = url.strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("A URL deve começar com http:// ou https://.")

    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        raise ValueError("Informe um link válido do YouTube (youtube.com ou youtu.be).")

    video_id: str | None = None
    if host in {"youtu.be", "www.youtu.be"}:
        parts = [p for p in parsed.path.split("/") if p]
        if parts:
            video_id = parts[0]
    else:
        qs = parse_qs(parsed.query)
        if qs.get("v"):
            video_id = qs["v"][0]
        else:
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in {"shorts", "live", "embed", "v"}:
                video_id = parts[1]

    if not video_id or not _VIDEO_ID_RE.match(video_id):
        raise ValueError("Não foi possível identificar o ID do vídeo do YouTube neste link.")

    return video_id


UPLOAD_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".webm")
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB


def validate_start_time(value: str) -> str:
    raw = value.strip()
    try:
        sec = parse_timestamp_seconds(raw)
    except ValueError as exc:
        raise ValueError("Use formato HH:MM:SS, MM:SS ou segundos (ex: 00:01:30).") from exc
    if sec < 0:
        raise ValueError("O tempo inicial não pode ser negativo.")
    return raw


class CreateJobRequest(BaseModel):
    """Payload to enqueue a YouTube football analysis job."""

    youtube_url: str = Field(..., min_length=10, max_length=500)
    start_time: str = Field(default="00:00:00", max_length=32)
    duration_s: float = Field(default=15.0, ge=3.0, le=120.0)
    preset: PresetName = "default"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    render_video: bool = True

    @field_validator("youtube_url")
    @classmethod
    def _validate_youtube_url(cls, value: str) -> str:
        extract_youtube_video_id(value)
        return value.strip()

    @field_validator("start_time")
    @classmethod
    def _validate_start_time(cls, value: str) -> str:
        return validate_start_time(value)


class UploadJobRequest(BaseModel):
    """Metadata for a locally uploaded video (the file itself is sent as the request body)."""

    filename: str = Field(..., min_length=1, max_length=255)
    start_time: str = Field(default="00:00:00", max_length=32)
    duration_s: float = Field(default=15.0, ge=3.0, le=120.0)
    preset: PresetName = "default"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    render_video: bool = True

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        name = value.strip()
        if Path(name).suffix.lower() not in UPLOAD_EXTENSIONS:
            raise ValueError(
                "Formato não suportado. Envie um arquivo " + ", ".join(UPLOAD_EXTENSIONS) + "."
            )
        return name

    @field_validator("start_time")
    @classmethod
    def _validate_start_time(cls, value: str) -> str:
        return validate_start_time(value)


class JobArtifacts(BaseModel):
    """Download and streaming endpoints available for a completed job."""

    annotated_video_url: str | None = None
    source_video_url: str | None = None
    summary_url: str | None = None
    tracks_parquet_url: str | None = None
    tracks_summary_url: str | None = None


class JobRecord(BaseModel):
    """Persisted representation of an analysis job."""

    id: str
    youtube_url: str | None = None
    video_id: str | None = None
    source: Literal["youtube", "upload"] = "youtube"
    upload_name: str | None = None
    start_time: str
    duration_s: float
    preset: PresetName
    device: Literal["auto", "cpu", "cuda"]
    render_video: bool
    status: JobStatus
    stage_message: str
    error: str | None = None
    created_at: str
    updated_at: str
    completed_at: str | None = None
    summary: dict[str, Any] | None = None
    artifacts: JobArtifacts = Field(default_factory=JobArtifacts)


class TrackAggregateRow(BaseModel):
    """Aggregated tracking statistics for a single segment track."""

    segment_id: int
    track_id: int
    role: str
    team_id: int
    frames_seen: int
    avg_confidence: float
    valid_2d_pct: float
    first_timestamp_s: float
    last_timestamp_s: float
    avg_x_2d: float | None = None
    avg_y_2d: float | None = None


class TracksSummaryResponse(BaseModel):
    """Aggregated track metrics extracted from tracks.parquet."""

    job_id: str
    total_tracks: int
    rows: list[TrackAggregateRow]


class PositionPoint(BaseModel):
    """One tracked person or ball at one frame, projected to the pitch in metres."""

    frame_id: int
    timestamp_s: float
    track_id: int
    role: str
    team_id: int
    x_2d: float
    y_2d: float
    in_bounds: bool


class PositionsResponse(BaseModel):
    """Per-frame pitch positions. Frames without a valid homography are omitted."""

    job_id: str
    stride: int
    start_s: float | None = None
    end_s: float | None = None
    total_points: int
    points: list[PositionPoint]
