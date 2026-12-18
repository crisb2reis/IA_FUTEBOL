"""Tests for tracking and detection benchmark metrics and CLI helpers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from pitchvision.export import TrackRecord, write_tracks_parquet
from pitchvision.tracking.benchmark import (
    BoxRecord,
    evaluate_benchmark,
    format_benchmark_report,
    load_mot_txt,
    load_tracks_parquet,
    load_yolo_annotations_dir,
    write_benchmark_json,
)


def _box(frame_id: int, track_id: int, x: float, y: float = 10.0, conf: float = 0.9) -> BoxRecord:
    return BoxRecord(
        frame_id=frame_id,
        track_id=track_id,
        x1=x,
        y1=y,
        x2=x + 40.0,
        y2=y + 80.0,
        confidence=conf,
    )


def test_evaluate_benchmark_perfect_match() -> None:
    gt = [_box(f, 1, 100.0 + f * 5.0) for f in range(5)]
    pred = [_box(f, 10, 100.0 + f * 5.0, conf=0.95) for f in range(5)]

    report = evaluate_benchmark(gt, pred)

    assert report["tracking"]["HOTA"] == 1.0
    assert report["tracking"]["AssA"] == 1.0
    assert report["tracking"]["IDF1"] == 1.0
    assert report["tracking"]["MOTA"] == 1.0
    assert report["tracking"]["IDSW"] == 0
    assert report["tracking"]["idsw_rate"] == 0.0
    assert report["detection"]["precision"] == 1.0
    assert report["detection"]["recall"] == 1.0
    assert report["detection"]["map50"] == 1.0
    assert report["detection"]["map50_95"] == 1.0


def test_evaluate_benchmark_detects_known_id_switch() -> None:
    # Arrange: GT track 1 appears in 6 frames; prediction switches from ID 10 to ID 20 at frame 3
    gt = [_box(f, 1, 50.0 + f * 4.0) for f in range(6)]
    pred = [_box(f, 10 if f < 3 else 20, 50.0 + f * 4.0, conf=0.9) for f in range(6)]

    # Act
    report = evaluate_benchmark(gt, pred)
    tr = report["tracking"]
    det = report["detection"]

    # Assert
    assert tr["IDSW"] == 1
    assert abs(tr["idsw_rate"] - (1.0 / 6.0)) < 1e-4
    assert abs(tr["MOTA"] - (5.0 / 6.0)) < 1e-3
    assert tr["IDF1"] == 0.5
    assert tr["AssA"] < 1.0
    assert tr["HOTA"] < 1.0
    assert det["precision"] == 1.0
    assert det["recall"] == 1.0
    assert det["map50"] == 1.0


def test_benchmark_loaders_report_and_json_export(tmp_path: Path) -> None:
    # Arrange: write tracks.parquet, MOT GT (including ignore row), and YOLO labels
    parquet_path = tmp_path / "tracks.parquet"
    write_tracks_parquet(
        [
            TrackRecord(
                segment_id=0, frame_id=0, timestamp_s=0.0, track_id=1, role="player",
                team_id=0, confidence=0.9, is_interpolated=False,
                x1=10.0, y1=20.0, x2=50.0, y2=100.0,
                x_2d=None, y_2d=None, homography_valid=False, in_bounds=False,
            ),
            TrackRecord(
                segment_id=0, frame_id=0, timestamp_s=0.0, track_id=-1, role="ball",
                team_id=-1, confidence=0.6, is_interpolated=False,
                x1=60.0, y1=60.0, x2=70.0, y2=70.0,
                x_2d=None, y_2d=None, homography_valid=False, in_bounds=False,
            ),
            # Same track_id=1 in segment 1 should remain distinct when loaded
            TrackRecord(
                segment_id=1, frame_id=1, timestamp_s=0.04, track_id=1, role="player",
                team_id=0, confidence=0.85, is_interpolated=False,
                x1=10.0, y1=20.0, x2=50.0, y2=100.0,
                x_2d=None, y_2d=None, homography_valid=False, in_bounds=False,
            ),
            # Low-confidence false positive in frame 1
            TrackRecord(
                segment_id=1, frame_id=1, timestamp_s=0.04, track_id=9, role="player",
                team_id=1, confidence=0.2, is_interpolated=False,
                x1=300.0, y1=300.0, x2=340.0, y2=380.0,
                x_2d=None, y_2d=None, homography_valid=False, in_bounds=False,
            ),
        ],
        parquet_path,
    )

    mot_gt_path = tmp_path / "gt.txt"
    mot_gt_path.write_text(
        "1,1,10,20,40,80,1,1,1.0\n"
        "2,1,10,20,40,80,1,1,1.0\n"
        "2,99,200,200,30,30,0,1,0.0\n",  # ignored GT row (conf=0)
        encoding="utf-8",
    )

    yolo_dir = tmp_path / "labels"
    yolo_dir.mkdir()
    (yolo_dir / "frame_0001.txt").write_text("0 0.3 0.6 0.4 0.8\n", encoding="utf-8")

    # Act
    preds = load_tracks_parquet(parquet_path, roles={"player"}, frame_offset=1)
    gt_mot = load_mot_txt(mot_gt_path, is_gt=True)
    gt_yolo = load_yolo_annotations_dir(yolo_dir, image_width=100, image_height=100)
    report = evaluate_benchmark(gt_mot, preds, metadata={"case": "unit"})
    text = format_benchmark_report(report)
    json_path = write_benchmark_json(report, tmp_path / "report.json")

    # Assert
    assert len(preds) == 3
    assert len({p.track_id for p in preds}) == 3
    assert len(gt_mot) == 2
    assert len(gt_yolo) == 1
    assert abs(gt_yolo[0].x1 - 10.0) < 1e-4
    assert abs(gt_yolo[0].y1 - 20.0) < 1e-4
    assert report["tracking"]["IDSW"] == 1
    assert report["detection"]["tp_50"] == 2
    assert report["detection"]["fp_50"] == 1
    assert report["detection"]["fn_50"] == 0
    assert report["detection"]["map50"] == 1.0  # FP has lower confidence than both TPs
    assert "HOTA:" in text
    assert "mAP@50-95:" in text

    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded_json["metadata"] == {"case": "unit"}
    assert loaded_json["tracking"]["IDSW"] == 1


def test_benchmark_cli_help() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_tracking.py"
    res = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--pred-parquet" in res.stdout
    assert "--gt-mot" in res.stdout
    assert "--output-json" in res.stdout
