"""Typer CLI entrypoint for PitchVision."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer

from pitchvision.config import load_config
from pitchvision.pipeline import PitchVisionPipeline

app = typer.Typer(
    name="pitchvision",
    help="Computer Vision pipeline for broadcast football & team sports analytics.",
    no_args_is_help=True,
)


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@app.command("run")
def run_youtube_cmd(
    url: Annotated[str, typer.Option("--url", "-u", help="YouTube match video URL.")],
    start: Annotated[
        str, typer.Option("--start", "-s", help="Start timestamp (HH:MM:SS or seconds).")
    ] = "00:00:00",
    duration: Annotated[
        float, typer.Option("--duration", "-d", help="Clip duration in seconds.")
    ] = 15.0,
    config_path: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to YAML config.")
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option("--output-dir", "-o", help="Output directory.")
    ] = None,
    device: Annotated[
        str | None, typer.Option("--device", help="Override device (auto|cpu|cuda).")
    ] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Enable debug logging.")
    ] = False,
) -> None:
    """Download a YouTube clip and execute the full CV pipeline."""
    _configure_logging(verbose)
    cfg = load_config(config_path)
    if device is not None:
        cfg.runtime.device = device  # type: ignore[assignment]

    pipeline = PitchVisionPipeline(cfg)
    result = pipeline.run_youtube(
        url=url,
        start_time=start,
        duration_s=duration,
        output_dir=output_dir,
    )
    typer.echo(json.dumps(result.summary, indent=2, ensure_ascii=False))
    typer.echo(f"Outputs saved in: {result.output_dir}")


@app.command("process-file")
def process_file_cmd(
    input_path: Annotated[
        Path, typer.Option("--input", "-i", exists=True, help="Local MP4/video file path.")
    ],
    config_path: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to YAML config.")
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option("--output-dir", "-o", help="Output directory.")
    ] = None,
    device: Annotated[
        str | None, typer.Option("--device", help="Override device (auto|cpu|cuda).")
    ] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Enable debug logging.")
    ] = False,
) -> None:
    """Run the CV pipeline on an existing local video file."""
    _configure_logging(verbose)
    cfg = load_config(config_path)
    if device is not None:
        cfg.runtime.device = device  # type: ignore[assignment]

    pipeline = PitchVisionPipeline(cfg)
    result = pipeline.process_video(input_path, output_dir=output_dir)
    typer.echo(json.dumps(result.summary, indent=2, ensure_ascii=False))
    typer.echo(f"Outputs saved in: {result.output_dir}")


@app.command("serve")
def serve_cmd(
    host: Annotated[str, typer.Option("--host", help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="HTTP port.")] = 8000,
    work_dir: Annotated[
        Path, typer.Option("--work-dir", help="Directory for persisted analysis jobs.")
    ] = Path("data/runs"),
    reload: Annotated[bool, typer.Option("--reload", help="Enable auto-reload.")] = False,
) -> None:
    """Start the FastAPI server for the PitchVision web interface."""
    import uvicorn

    if reload:
        uvicorn.run("pitchvision.api:create_app", factory=True, host=host, port=port, reload=True)
        return

    from pitchvision.api import create_app

    api_app = create_app(work_dir=work_dir)
    uvicorn.run(api_app, host=host, port=port)


@app.command("reprocess")
def reprocess_cmd(
    parquet_path: Annotated[
        Path, typer.Option("--parquet", "-p", exists=True, help="Existing tracks.parquet file.")
    ],
    output_dir: Annotated[
        Path | None, typer.Option("--output-dir", "-o", help="Revision output directory.")
    ] = None,
    config_path: Annotated[
        Path | None, typer.Option("--config", "-c", help="Path to YAML config.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Write outputs next to the source parquet.")
    ] = False,
    no_reports: Annotated[
        bool, typer.Option("--no-reports", help="Skip CSV/PDF report generation.")
    ] = False,
) -> None:
    """Recompute summary metrics, events, and reports from existing tracks.parquet."""
    from pitchvision.export import reprocess_from_parquet

    cfg = load_config(config_path)
    result = reprocess_from_parquet(
        parquet_path=parquet_path,
        output_dir=output_dir,
        config=cfg,
        overwrite=overwrite,
        export_reports=not no_reports,
    )
    typer.echo(json.dumps(result["artifacts"], indent=2, ensure_ascii=False))


@app.command("matches")
def matches_cmd(
    work_dir: Annotated[
        Path, typer.Option("--work-dir", help="Directory containing matches.db.")
    ] = Path("data/runs"),
) -> None:
    """List persisted matches stored in the local SQLite repository."""
    from pitchvision.export import MatchRepository

    repo = MatchRepository(work_dir / "matches.db")
    typer.echo(json.dumps([m.to_dict() for m in repo.list_matches()], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()
