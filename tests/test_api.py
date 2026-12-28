"""Tests for the PitchVision FastAPI backend."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pitchvision.api.app import create_app
from pitchvision.api.schemas import extract_youtube_video_id
from pitchvision.export import TrackRecord, write_summary_json, write_tracks_parquet
from pitchvision.pipeline import PipelineResult


def test_extract_youtube_video_id_variants() -> None:
    assert extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ?t=45") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://youtube.com/shorts/abc123XYZ") == "abc123XYZ"

    with pytest.raises(ValueError):
        extract_youtube_video_id("https://vimeo.com/123456")

    with pytest.raises(ValueError):
        extract_youtube_video_id("https://www.youtube.com/watch")


def test_api_job_lifecycle_tracks_and_range_stream(tmp_path: Path) -> None:
    def fake_runner(job, job_dir: Path, update_status):
        update_status("downloading", "Baixando teste")
        source = job_dir / "source_clip.mp4"
        source.write_bytes(b"0123456789ABCDEF")
        update_status("processing", "Processando teste")
        annotated = job_dir / "annotated.mp4"
        annotated.write_bytes(b"FAKE_MP4_PAYLOAD_0123456789")

        records = [
            TrackRecord(
                segment_id=0,
                frame_id=0,
                timestamp_s=0.0,
                track_id=1,
                role="player",
                team_id=0,
                confidence=0.9,
                is_interpolated=False,
                x1=10.0,
                y1=10.0,
                x2=30.0,
                y2=50.0,
                x_2d=52.5,
                y_2d=34.0,
                homography_valid=True,
                in_bounds=True,
            ),
            TrackRecord(
                segment_id=0,
                frame_id=1,
                timestamp_s=0.04,
                track_id=1,
                role="player",
                team_id=0,
                confidence=0.8,
                is_interpolated=False,
                x1=12.0,
                y1=10.0,
                x2=32.0,
                y2=50.0,
                x_2d=53.0,
                y_2d=34.5,
                homography_valid=True,
                in_bounds=True,
            ),
        ]
        parquet_path = write_tracks_parquet(records, job_dir / "tracks.parquet")
        summary = {
            "total_segments": 1,
            "wide_shot_segments": 1,
            "processed_frames": 2,
            "total_records": 2,
            "unique_player_tracks": 1,
            "team_0_tracks": 1,
            "team_1_tracks": 0,
            "ball_detection_rate": 0.0,
            "homography_valid_rate": 1.0,
            "team_possession_proxy_pct": {"team_0": 100.0, "team_1": 0.0},
        }
        summary_path = write_summary_json(summary, job_dir / "summary.json")
        return PipelineResult(
            input_video=source,
            output_dir=job_dir,
            segments=[],
            parquet_path=parquet_path,
            summary_path=summary_path,
            annotated_video_path=annotated,
            summary=summary,
        )

    app = create_app(work_dir=tmp_path, job_runner=fake_runner)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        bad = client.post(
            "/api/jobs",
            json={"youtube_url": "https://example.com/video", "start_time": "00:00:10", "duration_s": 10},
        )
        assert bad.status_code == 422

        created = client.post(
            "/api/jobs",
            json={
                "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "start_time": "00:00:10",
                "duration_s": 12,
                "preset": "default",
            },
        )
        assert created.status_code == 201
        job_id = created.json()["id"]

        # Wait briefly for background thread
        job_data = None
        for _ in range(40):
            resp = client.get(f"/api/jobs/{job_id}")
            assert resp.status_code == 200
            job_data = resp.json()
            if job_data["status"] == "completed":
                break
            time.sleep(0.05)

        assert job_data is not None
        assert job_data["status"] == "completed"
        assert job_data["summary"]["unique_player_tracks"] == 1
        assert job_data["artifacts"]["annotated_video_url"] is not None

        tracks_resp = client.get(f"/api/jobs/{job_id}/tracks")
        assert tracks_resp.status_code == 200
        tracks_payload = tracks_resp.json()
        assert tracks_payload["total_tracks"] == 1
        assert tracks_payload["rows"][0]["frames_seen"] == 2

        positions_resp = client.get(f"/api/jobs/{job_id}/positions")
        assert positions_resp.status_code == 200
        positions_payload = positions_resp.json()
        assert positions_payload["total_points"] == 2
        assert positions_payload["points"][0]["x_2d"] == 52.5
        assert positions_payload["points"][0]["in_bounds"] is True

        assert client.get(f"/api/jobs/{job_id}/positions?stride=0").status_code == 422
        assert client.get(f"/api/jobs/{job_id}/positions?start_s=0.1&end_s=0.0").status_code == 422
        missing = client.get("/api/jobs/nao-existe/positions")
        assert missing.status_code == 404

        range_resp = client.get(
            f"/api/jobs/{job_id}/video?kind=annotated",
            headers={"Range": "bytes=0-3"},
        )
        assert range_resp.status_code == 206
        assert range_resp.headers["content-range"].startswith("bytes 0-3/")
        assert range_resp.content == b"FAKE"

        deleted = client.delete(f"/api/jobs/{job_id}")
        assert deleted.status_code == 204
        assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_load_position_points_filters_window_stride_and_nulls(tmp_path: Path) -> None:
    from pitchvision.api.jobs import load_position_points

    def rec(frame_id: int, x: float | None) -> TrackRecord:
        return TrackRecord(
            segment_id=0,
            frame_id=frame_id,
            timestamp_s=round(frame_id * 0.5, 4),
            track_id=frame_id % 2,
            role="ball" if frame_id % 2 else "player",
            team_id=0,
            confidence=0.9,
            is_interpolated=False,
            x1=0.0,
            y1=0.0,
            x2=1.0,
            y2=1.0,
            x_2d=x,
            y_2d=None if x is None else 10.0,
            homography_valid=x is not None,
            in_bounds=x is not None,
        )

    records = [rec(0, 10.0), rec(1, 20.0), rec(2, None), rec(3, 30.0), rec(4, 40.0)]
    parquet_path = write_tracks_parquet(records, tmp_path / "tracks.parquet")

    all_points = load_position_points(parquet_path)
    assert [p.frame_id for p in all_points] == [0, 1, 3, 4]  # frame 2 has no projection

    stride_points = load_position_points(parquet_path, stride=2)
    assert [p.frame_id for p in stride_points] == [0, 4]

    window = load_position_points(parquet_path, start_s=0.5, end_s=1.5)
    assert [p.frame_id for p in window] == [1, 3]

    with pytest.raises(ValueError):
        load_position_points(parquet_path, stride=0)

    assert load_position_points(tmp_path / "missing.parquet") == []
