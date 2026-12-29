"""Background job queue and persistence for PitchVision analysis runs."""

from __future__ import annotations

import json
import logging
import shutil
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow.parquet as pq

from pitchvision.api.schemas import (
    CreateJobRequest,
    JobArtifacts,
    JobRecord,
    JobStatus,
    PositionPoint,
    TrackAggregateRow,
    UploadJobRequest,
    extract_youtube_video_id,
)
from pitchvision.config import AppConfig, load_config
from pitchvision.export import transcode_to_h264
from pitchvision.ingestion import cut_local_clip, download_youtube_clip, parse_timestamp_seconds
from pitchvision.pipeline import PipelineResult, PitchVisionPipeline

logger = logging.getLogger(__name__)

StatusCallback = Callable[[JobStatus, str], None]
JobRunner = Callable[[JobRecord, Path, StatusCallback], PipelineResult]

# Maximum pontos de posição devolvidos numa única resposta da API de posições.
MAX_POSITION_POINTS = 50_000

_CONFIG_MAP = {
    "default": Path("configs/default.yaml"),
    "high_recall": Path("configs/high_recall.yaml"),
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_config_for_job(job: JobRecord) -> AppConfig:
    cfg_path = _CONFIG_MAP.get(job.preset)
    if cfg_path is not None and cfg_path.exists():
        cfg = load_config(cfg_path)
    else:
        logger.warning(
            "Preset '%s' sem arquivo de configuração em %s (diretório atual: %s); "
            "o job usa os valores padrão do código.",
            job.preset,
            cfg_path,
            Path.cwd(),
        )
        cfg = AppConfig()
    cfg.runtime.device = job.device
    cfg.export.render_video = job.render_video
    return cfg


def default_job_runner(
    job: JobRecord,
    job_dir: Path,
    update_status: StatusCallback,
) -> PipelineResult:
    """Download the requested YouTube clip, run PitchVision, and transcode for web."""
    cfg = _resolve_config_for_job(job)
    clip_path = job_dir / "source_clip.mp4"

    if job.source == "upload":
        uploads = sorted(job_dir.glob("upload.*"))
        if not uploads:
            raise RuntimeError("Arquivo enviado não encontrado para esta análise.")
        update_status("processing", f"Preparando trecho de {job.duration_s:.0f}s do vídeo enviado...")
        cut_local_clip(
            uploads[0],
            clip_path,
            start_time_s=parse_timestamp_seconds(job.start_time),
            duration_s=job.duration_s,
        )
    else:
        if not job.youtube_url:
            raise RuntimeError("Link do YouTube ausente nesta análise.")
        update_status("downloading", f"Baixando trecho de {job.duration_s:.0f}s do YouTube...")
        download_youtube_clip(
            url=job.youtube_url,
            output_path=clip_path,
            start_time=job.start_time,
            duration_s=job.duration_s,
            config=cfg.ingestion,
        )

    update_status("processing", "Analisando cortes de câmera, jogadores, bola e times...")
    pipeline = PitchVisionPipeline(cfg)
    result = pipeline.process_video(clip_path, output_dir=job_dir)

    if result.annotated_video_path and result.annotated_video_path.exists():
        update_status("transcoding", "Convertendo vídeo anotado para reprodução H.264...")
        transcode_to_h264(result.annotated_video_path)

    return result


def summarize_tracks_parquet(parquet_path: Path) -> list[TrackAggregateRow]:
    """Aggregate per-track metrics from tracks.parquet for tabular inspection."""
    if not parquet_path.exists():
        return []

    df = pd.read_parquet(parquet_path)
    if df.empty:
        return []

    rows: list[TrackAggregateRow] = []
    grouped = df.groupby(["segment_id", "track_id", "role", "team_id"], dropna=False)
    for (segment_id, track_id, role, team_id), grp in grouped:
        valid_2d = grp.dropna(subset=["x_2d", "y_2d"])
        valid_2d_pct = 100.0 * float(len(valid_2d)) / float(max(1, len(grp)))
        rows.append(
            TrackAggregateRow(
                segment_id=int(segment_id),
                track_id=int(track_id),
                role=str(role),
                team_id=int(team_id),
                frames_seen=len(grp),
                avg_confidence=round(float(grp["confidence"].mean()), 3),
                valid_2d_pct=round(valid_2d_pct, 1),
                first_timestamp_s=round(float(grp["timestamp_s"].min()), 2),
                last_timestamp_s=round(float(grp["timestamp_s"].max()), 2),
                avg_x_2d=round(float(valid_2d["x_2d"].mean()), 2) if not valid_2d.empty else None,
                avg_y_2d=round(float(valid_2d["y_2d"].mean()), 2) if not valid_2d.empty else None,
            )
        )

    rows.sort(key=lambda r: (-r.frames_seen, r.segment_id, r.track_id))
    return rows


class PositionsDataUnavailable(RuntimeError):
    """tracks.parquet foi gerado por uma versão sem as colunas de posição."""


class PositionsLimitExceeded(ValueError):
    """O recorte pedido teria mais pontos do que o limite aceito por requisição."""

    def __init__(self, total: int, limit: int) -> None:
        super().__init__(f"{total} pontos excederiam o limite de {limit}")
        self.total = total
        self.limit = limit


_POSITION_COLUMNS = ["frame_id", "timestamp_s", "track_id", "role", "team_id", "x_2d", "y_2d", "in_bounds"]


def load_position_points(
    parquet_path: Path,
    start_s: float | None = None,
    end_s: float | None = None,
    stride: int = 1,
    max_points: int | None = MAX_POSITION_POINTS,
) -> list[PositionPoint]:
    """Per-frame projected positions from tracks.parquet.

    Rows without a valid 2D projection are dropped, never converted to zero.
    ``stride`` keeps one frame every ``stride`` frame ids (1 keeps all frames).
    The time window is pushed down to the parquet reader. If the result would
    exceed ``max_points`` (None disables the check), PositionsLimitExceeded is
    raised instead of returning a silently truncated list.
    """
    if stride < 1:
        raise ValueError("stride deve ser >= 1")
    if not parquet_path.exists():
        return []

    available = set(pq.read_schema(parquet_path).names)
    if not set(_POSITION_COLUMNS).issubset(available):
        raise PositionsDataUnavailable(
            f"tracks.parquet sem colunas de posição: {sorted(set(_POSITION_COLUMNS) - available)}"
        )

    filters: list[tuple[str, str, float]] = []
    if start_s is not None:
        filters.append(("timestamp_s", ">=", float(start_s)))
    if end_s is not None:
        filters.append(("timestamp_s", "<=", float(end_s)))

    df = pd.read_parquet(parquet_path, columns=_POSITION_COLUMNS, filters=filters or None)
    if df.empty:
        return []

    df = df.dropna(subset=["x_2d", "y_2d"])
    if stride > 1:
        df = df[df["frame_id"] % stride == 0]

    total = len(df)
    if max_points is not None and total > max_points:
        raise PositionsLimitExceeded(total, max_points)

    df = df.sort_values(["frame_id", "track_id"])
    return [
        PositionPoint(
            frame_id=int(r.frame_id),
            timestamp_s=round(float(r.timestamp_s), 4),
            track_id=int(r.track_id),
            role=str(r.role),
            team_id=int(r.team_id),
            x_2d=round(float(r.x_2d), 3),
            y_2d=round(float(r.y_2d), 3),
            in_bounds=bool(r.in_bounds),
        )
        for r in df.itertuples(index=False)
    ]


class JobManager:
    """Thread-safe job queue backed by on-disk job.json metadata."""

    def __init__(
        self,
        work_dir: Path | str = Path("data/runs"),
        job_runner: JobRunner | None = None,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._runner = job_runner or default_job_runner
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pitchvision-job")
        self._jobs: dict[str, JobRecord] = {}
        self._load_existing_jobs()

    def _job_dir(self, job_id: str) -> Path:
        return self.work_dir / job_id

    def _build_artifacts(self, job_id: str) -> JobArtifacts:
        jdir = self._job_dir(job_id)
        has_annotated = (jdir / "annotated.mp4").exists()
        has_source = (jdir / "source_clip.mp4").exists()
        has_summary = (jdir / "summary.json").exists()
        has_parquet = (jdir / "tracks.parquet").exists()
        return JobArtifacts(
            annotated_video_url=f"/api/jobs/{job_id}/video?kind=annotated" if has_annotated else None,
            source_video_url=f"/api/jobs/{job_id}/video?kind=source" if has_source else None,
            summary_url=f"/api/jobs/{job_id}/files/summary.json" if has_summary else None,
            tracks_parquet_url=f"/api/jobs/{job_id}/files/tracks.parquet" if has_parquet else None,
            tracks_summary_url=f"/api/jobs/{job_id}/tracks" if has_parquet else None,
        )

    def _persist_job(self, job: JobRecord) -> None:
        jdir = self._job_dir(job.id)
        jdir.mkdir(parents=True, exist_ok=True)
        meta_path = jdir / "job.json"
        meta_path.write_text(
            json.dumps(job.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _load_existing_jobs(self) -> None:
        for meta_path in sorted(self.work_dir.glob("*/job.json")):
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                job = JobRecord.model_validate(raw)
            except (OSError, ValueError) as exc:
                logger.warning("Skipping unreadable job metadata %s: %s", meta_path, exc)
                continue

            if job.status in {"queued", "downloading", "processing", "transcoding"}:
                job.status = "failed"
                job.stage_message = "Execução interrompida"
                job.error = "O servidor foi reiniciado antes da conclusão desta análise."
                job.updated_at = _utc_now_iso()
                self._persist_job(job)

            job.artifacts = self._build_artifacts(job.id)
            self._jobs[job.id] = job

    @staticmethod
    def _new_job_id() -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        return f"{stamp}-{uuid.uuid4().hex[:6]}"

    def _register(self, job: JobRecord) -> None:
        with self._lock:
            self._jobs[job.id] = job
            self._persist_job(job)

    def submit(self, req: CreateJobRequest) -> JobRecord:
        now = _utc_now_iso()
        job_id = self._new_job_id()
        video_id = extract_youtube_video_id(req.youtube_url)

        job = JobRecord(
            id=job_id,
            youtube_url=req.youtube_url,
            video_id=video_id,
            source="youtube",
            start_time=req.start_time,
            duration_s=req.duration_s,
            preset=req.preset,
            device=req.device,
            render_video=req.render_video,
            status="queued",
            stage_message="Na fila aguardando processamento...",
            created_at=now,
            updated_at=now,
        )
        self._register(job)
        self._executor.submit(self._execute_job, job_id)
        return job

    def create_upload_job(self, req: UploadJobRequest) -> JobRecord:
        """Register an upload job whose file is still being received; it does not run yet."""
        now = _utc_now_iso()
        job = JobRecord(
            id=self._new_job_id(),
            youtube_url=None,
            video_id=None,
            source="upload",
            upload_name=req.filename,
            start_time=req.start_time,
            duration_s=req.duration_s,
            preset=req.preset,
            device=req.device,
            render_video=req.render_video,
            status="queued",
            stage_message="Recebendo o arquivo enviado...",
            created_at=now,
            updated_at=now,
        )
        self._register(job)
        self._job_dir(job.id).mkdir(parents=True, exist_ok=True)
        return job

    def upload_target(self, job_id: str, extension: str) -> Path:
        return self._job_dir(job_id) / f"upload{extension.lower()}"

    def start_upload_job(self, job_id: str) -> None:
        """Queue an upload job once its file is complete."""
        self._update_status(job_id, "queued", "Na fila aguardando processamento...")
        self._executor.submit(self._execute_job, job_id)

    def fail_upload_job(self, job_id: str, message: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = "failed"
            job.stage_message = "Falha ao receber o arquivo."
            job.error = message
            job.updated_at = _utc_now_iso()
            job.artifacts = self._build_artifacts(job_id)
            self._persist_job(job)

    def _update_status(self, job_id: str, status: JobStatus, message: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = status
            job.stage_message = message
            job.updated_at = _utc_now_iso()
            job.artifacts = self._build_artifacts(job_id)
            self._persist_job(job)

    def _execute_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job_snapshot = job.model_copy(deep=True)

        jdir = self._job_dir(job_id)
        try:
            result = self._runner(
                job_snapshot,
                jdir,
                lambda st, msg: self._update_status(job_id, st, msg),
            )
            now = _utc_now_iso()
            with self._lock:
                current = self._jobs[job_id]
                current.status = "completed"
                current.stage_message = "Análise concluída com sucesso."
                current.error = None
                current.summary = result.summary
                current.updated_at = now
                current.completed_at = now
                current.artifacts = self._build_artifacts(job_id)
                self._persist_job(current)
        except Exception as exc:
            logger.exception("PitchVision job %s failed", job_id)
            with self._lock:
                current = self._jobs.get(job_id)
                if current is not None:
                    current.status = "failed"
                    current.stage_message = "Falha durante a análise."
                    current.error = str(exc)
                    current.updated_at = _utc_now_iso()
                    current.artifacts = self._build_artifacts(job_id)
                    self._persist_job(current)

    def list_jobs(self) -> list[JobRecord]:
        with self._lock:
            jobs = [
                job.model_copy(update={"artifacts": self._build_artifacts(job.id)})
                for job in self._jobs.values()
            ]
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return job.model_copy(update={"artifacts": self._build_artifacts(job_id)})

    def delete_job(self, job_id: str) -> Literal["deleted", "not_found", "active"]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return "not_found"
            if job.status in {"queued", "downloading", "processing", "transcoding"}:
                return "active"
            self._jobs.pop(job_id, None)

        jdir = self._job_dir(job_id)
        if jdir.exists():
            shutil.rmtree(jdir, ignore_errors=True)
        return "deleted"

    def get_job_file(self, job_id: str, filename: str) -> Path | None:
        if job_id not in self._jobs:
            return None
        path = self._job_dir(job_id) / filename
        return path if path.exists() and path.is_file() else None

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)
