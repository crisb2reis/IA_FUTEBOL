"""Tests for SQLite match repository, Parquet reprocessing, and CSV/PDF reports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

from pitchvision.api import create_app
from pitchvision.export import (
    MatchRepository,
    TrackRecord,
    export_metrics_csv,
    export_summary_pdf,
    reprocess_from_parquet,
    write_tracks_parquet,
)


def _sample_parquet(path: Path) -> Path:
    recs = [
        TrackRecord(
            segment_id=0, frame_id=0, timestamp_s=0.0, track_id=1, role="player",
            team_id=0, confidence=0.9, is_interpolated=False,
            x1=10.0, y1=20.0, x2=40.0, y2=90.0, x_2d=30.0, y_2d=34.0,
            homography_valid=True, in_bounds=True,
        ),
        TrackRecord(
            segment_id=0, frame_id=1, timestamp_s=0.2, track_id=1, role="player",
            team_id=0, confidence=0.9, is_interpolated=False,
            x1=12.0, y1=20.0, x2=42.0, y2=90.0, x_2d=31.0, y_2d=34.0,
            homography_valid=True, in_bounds=True,
        ),
    ]
    return write_tracks_parquet(recs, path)


def test_match_repository_persists_across_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "matches.db"
    repo = MatchRepository(db_path)
    repo.register_match(
        match_id="m-001",
        name="Final Clássico",
        source="local://clip.mp4",
        status="completed",
        model_path="weights/footballdetm2.pt",
        artifacts={"tracks_parquet": str(tmp_path / "tracks.parquet")},
    )
    repo.update_match("m-001", status="validated")

    # Simulate process restart by opening a brand new repository instance
    reopened = MatchRepository(db_path)
    matches = reopened.list_matches()
    assert len(matches) == 1
    assert matches[0].match_id == "m-001"
    assert matches[0].status == "validated"
    assert matches[0].model_path == "weights/footballdetm2.pt"


def test_reprocess_from_parquet_preserves_original_and_exports_reports(tmp_path: Path) -> None:
    pq_path = _sample_parquet(tmp_path / "tracks.parquet")
    original_sha = hashlib.sha256(pq_path.read_bytes()).hexdigest()

    res = reprocess_from_parquet(pq_path, overwrite=False, export_reports=True)
    after_sha = hashlib.sha256(pq_path.read_bytes()).hexdigest()

    assert after_sha == original_sha
    assert Path(res["artifacts"]["summary_json"]).exists()
    csv_path = Path(res["artifacts"]["report_csv"])
    pdf_path = Path(res["artifacts"]["report_pdf"])
    assert csv_path.exists() and "unique_player_tracks" in csv_path.read_text(encoding="utf-8")
    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-1.4") and b"%%EOF" in pdf_bytes


def test_reports_handle_minimal_summary_and_api_endpoints(tmp_path: Path) -> None:
    minimal_summary = {"total_segments": 1, "processed_frames": 10, "unique_player_tracks": 2}
    csv_p = export_metrics_csv(minimal_summary, tmp_path / "min.csv")
    pdf_p = export_summary_pdf(minimal_summary, tmp_path / "min.pdf")
    assert csv_p.exists() and pdf_p.read_bytes().startswith(b"%PDF-1.4")

    pq_path = _sample_parquet(tmp_path / "runs" / "job1" / "tracks.parquet")
    (tmp_path / "runs" / "job1" / "summary.json").write_text(
        json.dumps(minimal_summary), encoding="utf-8"
    )
    (tmp_path / "runs" / "job1" / "job.json").write_text(
        json.dumps(
            {
                "id": "job1",
                "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "video_id": "dQw4w9WgXcQ",
                "start_time": "00:00:00",
                "duration_s": 10.0,
                "preset": "default",
                "device": "cpu",
                "render_video": False,
                "status": "completed",
                "stage_message": "Concluído",
                "created_at": "2026-12-18T00:00:00Z",
                "updated_at": "2026-12-18T00:00:00Z",
                "summary": minimal_summary,
                "artifacts": {},
            }
        ),
        encoding="utf-8",
    )
    app = create_app(work_dir=tmp_path / "runs")
    client = TestClient(app)

    reg = client.post(
        "/api/matches",
        json={
            "match_id": "m-api",
            "name": "API Match",
            "source": "youtube://demo",
            "artifacts": {"tracks_parquet": str(pq_path)},
        },
    )
    assert reg.status_code == 201
    assert len(client.get("/api/matches").json()) == 1
    assert client.get("/api/matches/m-api").json()["name"] == "API Match"

    reproc = client.post("/api/matches/m-api/reprocess")
    assert reproc.status_code == 200
    assert Path(reproc.json()["artifacts"]["report_pdf"]).exists()

    # Check CSV/PDF download endpoints for job directories
    assert client.get("/api/jobs/job1/report.csv").status_code == 200
    r_pdf = client.get("/api/jobs/job1/report.pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF-1.4")
