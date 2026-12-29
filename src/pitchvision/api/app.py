"""FastAPI application exposing PitchVision analysis jobs and media streaming."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from pitchvision.api.jobs import (
    MAX_POSITION_POINTS,
    JobManager,
    JobRunner,
    PositionsDataUnavailable,
    PositionsLimitExceeded,
    load_position_points,
    summarize_tracks_parquet,
)
from pitchvision.api.schemas import (
    MAX_UPLOAD_BYTES,
    CreateJobRequest,
    JobRecord,
    PositionsResponse,
    TracksSummaryResponse,
    UploadJobRequest,
)
from pitchvision.export import (
    MatchRepository,
    export_metrics_csv,
    export_summary_pdf,
    reprocess_from_parquet,
)

_ALLOWED_DOWNLOAD_FILES = {
    "annotated.mp4": "video/mp4",
    "source_clip.mp4": "video/mp4",
    "summary.json": "application/json",
    "tracks.parquet": "application/vnd.apache.parquet",
    "report.csv": "text/csv",
    "report.pdf": "application/pdf",
}


class RegisterMatchRequest(BaseModel):
    match_id: str = Field(..., min_length=1, max_length=120)
    name: str = Field(..., min_length=1, max_length=200)
    source: str = Field(..., min_length=1, max_length=500)
    status: str = "registered"
    model_path: str | None = None
    config_version: str = "1"
    params: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)


def _iter_file_range(path: Path, start: int, end: int, chunk_size: int = 262_144) -> Iterator[bytes]:
    with path.open("rb") as handle:
        handle.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            chunk = handle.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def _range_video_response(path: Path, request: Request) -> StreamingResponse | FileResponse:
    file_size = path.stat().st_size
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(
            path,
            media_type="video/mp4",
            headers={"Accept-Ranges": "bytes"},
        )

    if not range_header.startswith("bytes="):
        raise HTTPException(status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE)

    spec = range_header.replace("bytes=", "", 1).split(",")[0].strip()
    start_str, _, end_str = spec.partition("-")
    try:
        if start_str == "":
            suffix = int(end_str)
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str else file_size - 1
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE) from exc

    if start < 0 or end >= file_size or start > end:
        raise HTTPException(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    content_length = end - start + 1
    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(content_length),
    }
    return StreamingResponse(
        _iter_file_range(path, start, end),
        status_code=status.HTTP_206_PARTIAL_CONTENT,
        media_type="video/mp4",
        headers=headers,
    )


def create_app(
    work_dir: Path | str = Path("data/runs"),
    job_runner: JobRunner | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="PitchVision API",
        version="0.1.0",
        description="API para envio e acompanhamento de análises táticas de futebol via YouTube.",
    )

    cors_env = os.environ.get(
        "PITCHVISION_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    )
    allowed_origins = [o.strip() for o in cors_env.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    manager = JobManager(work_dir=work_dir, job_runner=job_runner)
    match_repo = MatchRepository(manager.work_dir / "matches.db")
    app.state.job_manager = manager
    app.state.match_repository = match_repo

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
            "work_dir": str(manager.work_dir),
        }

    @app.post("/api/jobs", response_model=JobRecord, status_code=status.HTTP_201_CREATED)
    def create_job(payload: CreateJobRequest) -> JobRecord:
        return manager.submit(payload)

    @app.post("/api/jobs/upload", response_model=JobRecord, status_code=status.HTTP_201_CREATED)
    async def create_upload_job(
        request: Request,
        filename: str = Query(..., min_length=1, max_length=255),
        start_time: str = Query("00:00:00", max_length=32),
        duration_s: float = Query(15.0, ge=3.0, le=120.0),
        preset: Literal["default", "high_recall"] = Query("default"),
        device: Literal["auto", "cpu", "cuda"] = Query("auto"),
        render_video: bool = Query(True),
    ) -> JobRecord:
        """Receive a local video as the raw request body and queue its analysis.

        The file is streamed to disk; metadata goes in the query string, so no multipart
        dependency is needed.
        """
        try:
            req = UploadJobRequest(
                filename=filename,
                start_time=start_time,
                duration_s=duration_s,
                preset=preset,
                device=device,
                render_video=render_video,
            )
        except ValidationError as exc:
            message = exc.errors()[0]["msg"].removeprefix("Value error, ")
            raise HTTPException(status_code=422, detail=message) from exc

        job = manager.create_upload_job(req)
        target = manager.upload_target(job.id, Path(req.filename).suffix)
        written = 0
        try:
            with target.open("wb") as fh:
                async for chunk in request.stream():
                    written += len(chunk)
                    if written > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail="Arquivo maior que o limite de 2 GB.",
                        )
                    fh.write(chunk)
            if written == 0:
                raise HTTPException(
                    status_code=422,
                    detail="O arquivo enviado está vazio.",
                )
        except HTTPException as exc:
            target.unlink(missing_ok=True)
            manager.fail_upload_job(job.id, str(exc.detail))
            raise
        except OSError as exc:
            target.unlink(missing_ok=True)
            manager.fail_upload_job(job.id, f"Falha ao gravar o arquivo: {exc}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Falha ao salvar o arquivo no servidor.",
            ) from exc

        manager.start_upload_job(job.id)
        return manager.get_job(job.id) or job

    @app.get("/api/jobs", response_model=list[JobRecord])
    def list_jobs() -> list[JobRecord]:
        return manager.list_jobs()

    @app.get("/api/jobs/{job_id}", response_model=JobRecord)
    def get_job(job_id: str) -> JobRecord:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Análise não encontrada.")
        return job

    @app.delete("/api/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_job(job_id: str) -> None:
        outcome = manager.delete_job(job_id)
        if outcome == "not_found":
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Análise não encontrada.")
        if outcome == "active":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Não é possível excluir uma análise em andamento.",
            )

    @app.get("/api/jobs/{job_id}/video", response_model=None)
    def stream_job_video(
        job_id: str,
        request: Request,
        kind: Literal["annotated", "source"] = Query("annotated"),
    ) -> Response:
        filename = "annotated.mp4" if kind == "annotated" else "source_clip.mp4"
        file_path = manager.get_job_file(job_id, filename)
        if file_path is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Vídeo não disponível.")
        return _range_video_response(file_path, request)

    @app.get("/api/jobs/{job_id}/tracks", response_model=TracksSummaryResponse)
    def get_job_tracks(job_id: str) -> TracksSummaryResponse:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Análise não encontrada.")
        parquet_path = manager.get_job_file(job_id, "tracks.parquet")
        if parquet_path is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dados de tracking não disponíveis.")
        rows = summarize_tracks_parquet(parquet_path)
        return TracksSummaryResponse(job_id=job_id, total_tracks=len(rows), rows=rows)

    @app.get("/api/jobs/{job_id}/positions", response_model=PositionsResponse)
    def get_job_positions(
        job_id: str,
        start_s: float | None = Query(None, ge=0),
        end_s: float | None = Query(None, ge=0),
        stride: int = Query(1, ge=1, le=100),
    ) -> PositionsResponse:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Análise não encontrada.")
        if start_s is not None and end_s is not None and end_s < start_s:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="end_s deve ser >= start_s.")
        parquet_path = manager.get_job_file(job_id, "tracks.parquet")
        if parquet_path is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dados de tracking não disponíveis.")
        try:
            points = load_position_points(
                parquet_path,
                start_s=start_s,
                end_s=end_s,
                stride=stride,
                max_points=MAX_POSITION_POINTS,
            )
        except PositionsDataUnavailable as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Dados de posição indisponíveis; reprocesse a análise.",
            ) from exc
        except PositionsLimitExceeded as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"O recorte traria {exc.total} pontos, acima do limite de {exc.limit} por requisição. "
                    "Use start_s/end_s para reduzir o intervalo ou um stride maior."
                ),
            ) from exc
        return PositionsResponse(
            job_id=job_id,
            stride=stride,
            start_s=start_s,
            end_s=end_s,
            total_points=len(points),
            points=points,
        )

    @app.get("/api/jobs/{job_id}/files/{filename}")
    def download_job_file(job_id: str, filename: str) -> FileResponse:
        media_type = _ALLOWED_DOWNLOAD_FILES.get(filename)
        if media_type is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Arquivo não permitido.")
        file_path = manager.get_job_file(job_id, filename)
        if file_path is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Arquivo não encontrado.")
        return FileResponse(file_path, media_type=media_type, filename=f"{job_id}-{filename}")

    @app.get("/api/jobs/{job_id}/report.csv")
    def download_job_report_csv(job_id: str) -> FileResponse:
        summary_path = manager.get_job_file(job_id, "summary.json")
        if summary_path is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resumo não disponível.")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        parquet_path = manager.get_job_file(job_id, "tracks.parquet")
        csv_path = export_metrics_csv(summary, summary_path.parent / "report.csv", tracks_parquet_path=parquet_path)
        return FileResponse(csv_path, media_type="text/csv", filename=f"{job_id}-report.csv")

    @app.get("/api/jobs/{job_id}/report.pdf")
    def download_job_report_pdf(job_id: str) -> FileResponse:
        summary_path = manager.get_job_file(job_id, "summary.json")
        if summary_path is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resumo não disponível.")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        pdf_path = export_summary_pdf(
            summary,
            summary_path.parent / "report.pdf",
            match_meta={"job_id": job_id},
        )
        return FileResponse(pdf_path, media_type="application/pdf", filename=f"{job_id}-report.pdf")

    @app.post("/api/matches", status_code=status.HTTP_201_CREATED)
    def register_match(payload: RegisterMatchRequest) -> dict[str, Any]:
        rec = match_repo.register_match(
            match_id=payload.match_id,
            name=payload.name,
            source=payload.source,
            status=payload.status,
            model_path=payload.model_path,
            config_version=payload.config_version,
            params=payload.params,
            artifacts=payload.artifacts,
        )
        return rec.to_dict()

    @app.get("/api/matches")
    def list_matches() -> list[dict[str, Any]]:
        return [m.to_dict() for m in match_repo.list_matches()]

    @app.get("/api/matches/{match_id}")
    def get_match(match_id: str) -> dict[str, Any]:
        rec = match_repo.get_match(match_id)
        if rec is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Partida não encontrada.")
        return rec.to_dict()

    @app.post("/api/matches/{match_id}/reprocess")
    def reprocess_match(match_id: str) -> dict[str, Any]:
        rec = match_repo.get_match(match_id)
        if rec is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Partida não encontrada.")
        pq_str = rec.artifacts.get("tracks_parquet")
        if not pq_str or not Path(pq_str).exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Arquivo tracks.parquet não encontrado para reprocessamento.",
            )
        result = reprocess_from_parquet(pq_str, overwrite=False, export_reports=True)
        match_repo.update_match(match_id, status="reprocessed", artifacts=result["artifacts"])
        return result

    return app
