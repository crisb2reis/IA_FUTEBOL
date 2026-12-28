"""Incremental reprocessing reusing existing tracks.parquet without overwriting intermediates."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from pitchvision.config import AppConfig
from pitchvision.export.reports import export_metrics_csv, export_summary_pdf
from pitchvision.export.writers import TrackRecord, compute_summary_metrics, write_summary_json


def _load_track_records_from_parquet(parquet_path: Path) -> list[TrackRecord]:
    df = pd.read_parquet(parquet_path)
    records: list[TrackRecord] = []
    for row in df.to_dict(orient="records"):
        x2d = row.get("x_2d")
        y2d = row.get("y_2d")
        records.append(
            TrackRecord(
                segment_id=int(row["segment_id"]),
                frame_id=int(row["frame_id"]),
                timestamp_s=float(row["timestamp_s"]),
                track_id=int(row["track_id"]),
                role=str(row["role"]),
                team_id=int(row["team_id"]),
                confidence=float(row["confidence"]),
                is_interpolated=bool(row.get("is_interpolated", False)),
                x1=float(row["x1"]),
                y1=float(row["y1"]),
                x2=float(row["x2"]),
                y2=float(row["y2"]),
                x_2d=None if x2d is None or pd.isna(x2d) else float(x2d),
                y_2d=None if y2d is None or pd.isna(y2d) else float(y2d),
                homography_valid=bool(row.get("homography_valid", False)),
                in_bounds=bool(row.get("in_bounds", False)),
            )
        )
    return records


def reprocess_from_parquet(
    parquet_path: str | Path,
    output_dir: str | Path | None = None,
    config: AppConfig | None = None,
    overwrite: bool = False,
    export_reports: bool = True,
) -> dict[str, Any]:
    """Recompute analytics, events, summary.json, and optional CSV/PDF from existing Parquet."""
    src_pq = Path(parquet_path)
    if not src_pq.exists():
        raise FileNotFoundError(f"tracks.parquet not found: {src_pq}")

    cfg = config or AppConfig()
    if output_dir is not None:
        target_dir = Path(output_dir)
    elif overwrite:
        target_dir = src_pq.parent
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target_dir = src_pq.parent / "revisions" / stamp
    target_dir.mkdir(parents=True, exist_ok=True)

    records = _load_track_records_from_parquet(src_pq)
    seg_ids = {r.segment_id for r in records}
    frame_ids = {r.frame_id for r in records}

    summary = compute_summary_metrics(
        records=records,
        total_segments=len(seg_ids),
        wide_segments=len(seg_ids),
        processed_frames=len(frame_ids),
        min_track_frames=cfg.tracking.min_track_frames,
        analytics_config=cfg.analytics,
        events_config=cfg.events,
        calibration_warn_threshold=cfg.calibration.min_coverage_warn,
    )
    summary["reprocessed_from_parquet"] = str(src_pq)

    summary_path = write_summary_json(summary, target_dir / "summary.json")
    artifacts: dict[str, str] = {"summary_json": str(summary_path), "tracks_parquet": str(src_pq)}
    if export_reports:
        csv_path = export_metrics_csv(summary, target_dir / "report.csv", tracks_parquet_path=src_pq)
        pdf_path = export_summary_pdf(
            summary,
            target_dir / "report.pdf",
            match_meta={"origem_parquet": str(src_pq)},
        )
        artifacts["report_csv"] = str(csv_path)
        artifacts["report_pdf"] = str(pdf_path)

    return {
        "output_dir": str(target_dir),
        "artifacts": artifacts,
        "summary": summary,
    }
