"""Tests for analysing a locally uploaded video (job source = upload)."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from pitchvision.api.app import create_app
from pitchvision.api.schemas import UploadJobRequest
from pitchvision.ingestion import cut_local_clip


def _fake_runner(job, job_dir: Path, update_status):
    """Stands in for the real pipeline: checks the upload is on disk and writes a fake result."""
    uploads = sorted(job_dir.glob("upload.*"))
    assert uploads, "uploaded file must exist before the job runs"
    update_status("processing", "Processando teste de upload")
    (job_dir / "source_clip.mp4").write_bytes(uploads[0].read_bytes())
    return type("R", (), {"summary": {"processed_frames": 0}})()


def _wait_for(client: TestClient, job_id: str, timeout_s: float = 10.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] in {"completed", "failed"}:
            return data
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_request_accepts_video_and_rejects_other_formats() -> None:
    UploadJobRequest(filename="jogo.MP4", duration_s=10)
    with pytest.raises(ValidationError):
        UploadJobRequest(filename="jogo.pdf", duration_s=10)
    with pytest.raises(ValidationError):
        UploadJobRequest(filename="jogo.mp4", start_time="-5")


def test_upload_endpoint_runs_the_job_and_keeps_source_metadata(tmp_path: Path) -> None:
    client = TestClient(create_app(work_dir=tmp_path / "runs", job_runner=_fake_runner))
    resp = client.post(
        "/api/jobs/upload",
        params={"filename": "meu jogo.mp4", "start_time": "00:00:05", "duration_s": 10},
        content=b"FAKE_VIDEO_BYTES_0123456789",
        headers={"Content-Type": "application/octet-stream"},
    )
    assert resp.status_code == 201, resp.text
    job = resp.json()
    assert job["source"] == "upload"
    assert job["upload_name"] == "meu jogo.mp4"
    assert job["youtube_url"] is None and job["video_id"] is None

    done = _wait_for(client, job["id"])
    assert done["status"] == "completed", done
    stored = tmp_path / "runs" / job["id"] / "upload.mp4"
    assert stored.read_bytes() == b"FAKE_VIDEO_BYTES_0123456789"


def test_upload_endpoint_rejects_unsupported_extension(tmp_path: Path) -> None:
    client = TestClient(create_app(work_dir=tmp_path / "runs", job_runner=_fake_runner))
    resp = client.post(
        "/api/jobs/upload",
        params={"filename": "documento.pdf", "duration_s": 10},
        content=b"x",
    )
    assert resp.status_code == 422
    assert "Formato não suportado" in resp.json()["detail"]


def test_upload_endpoint_rejects_empty_file(tmp_path: Path) -> None:
    client = TestClient(create_app(work_dir=tmp_path / "runs", job_runner=_fake_runner))
    resp = client.post("/api/jobs/upload", params={"filename": "vazio.mp4", "duration_s": 10}, content=b"")
    assert resp.status_code == 422
    jobs = client.get("/api/jobs").json()
    assert jobs and jobs[0]["status"] == "failed"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_cut_local_clip_produces_requested_duration(tmp_path: Path) -> None:
    src = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=4",
         "-pix_fmt", "yuv420p", "-y", str(src)],
        check=True,
    )
    out = cut_local_clip(src, tmp_path / "clip.mp4", start_time_s=1.0, duration_s=2.0)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(out)],
        capture_output=True, text=True, check=True,
    )
    assert float(probe.stdout.strip()) == pytest.approx(2.0, abs=0.2)
