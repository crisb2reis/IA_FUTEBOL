"""CLI benchmark tool for PitchVision tracking and detection evaluation.

Examples:
    # Evaluate tracks.parquet against MOTChallenge ground truth
    python scripts/benchmark_tracking.py \\
        --pred-parquet data/runs/clip/tracks.parquet \\
        --gt-mot data/eval/gt.txt \\
        --frame-offset 1 \\
        --output-json data/eval/report.json

    # Evaluate detection-only against YOLO annotations directory
    python scripts/benchmark_tracking.py \\
        --pred-parquet data/runs/clip/tracks.parquet \\
        --gt-yolo-dir data/eval/labels \\
        --img-width 1280 --img-height 720
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pitchvision.tracking.benchmark import (
    evaluate_benchmark,
    format_benchmark_report,
    load_mot_txt,
    load_tracks_parquet,
    load_yolo_annotations_dir,
    write_benchmark_json,
)


def _parse_roles(raw: str) -> set[str] | None:
    cleaned = raw.strip().lower()
    if cleaned in ("", "all", "*"):
        return None
    return {item.strip() for item in cleaned.split(",") if item.strip()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark PitchVision tracking (HOTA, AssA, IDF1, MOTA, IDSW) and detection (mAP)."
    )
    pred_group = parser.add_mutually_exclusive_group(required=True)
    pred_group.add_argument("--pred-parquet", type=Path, help="Predictions in tracks.parquet format.")
    pred_group.add_argument("--pred-mot", type=Path, help="Predictions in MOTChallenge .txt format.")

    gt_group = parser.add_mutually_exclusive_group(required=True)
    gt_group.add_argument("--gt-mot", type=Path, help="Ground truth in MOTChallenge .txt format.")
    gt_group.add_argument("--gt-yolo-dir", type=Path, help="Ground truth YOLO .txt labels directory.")

    parser.add_argument("--img-width", type=int, default=1280, help="Frame width for YOLO GT conversion.")
    parser.add_argument("--img-height", type=int, default=720, help="Frame height for YOLO GT conversion.")
    parser.add_argument(
        "--frame-offset",
        type=int,
        default=0,
        help="Offset added to predicted frame_id (e.g. 1 when parquet is 0-based and MOT GT is 1-based).",
    )
    parser.add_argument(
        "--roles",
        default="player,goalkeeper,referee",
        help="Comma-separated roles to evaluate from parquet (or 'all').",
    )
    parser.add_argument(
        "--exclude-interpolated",
        action="store_true",
        help="Ignore interpolated records when loading tracks.parquet.",
    )
    parser.add_argument("--min-conf", type=float, default=0.0, help="Minimum prediction confidence.")
    parser.add_argument("--iou-thresh", type=float, default=0.5, help="IoU threshold for MOTA/IDF1.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional output JSON report path.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    roles = _parse_roles(args.roles)

    if args.pred_parquet is not None:
        pred_records = load_tracks_parquet(
            args.pred_parquet,
            roles=roles,
            include_interpolated=not args.exclude_interpolated,
            frame_offset=args.frame_offset,
            min_conf=args.min_conf,
        )
        pred_source = str(args.pred_parquet)
    else:
        pred_records = load_mot_txt(
            args.pred_mot,
            is_gt=False,
            min_conf=args.min_conf,
            frame_offset=args.frame_offset,
        )
        pred_source = str(args.pred_mot)

    if args.gt_mot is not None:
        gt_records = load_mot_txt(args.gt_mot, is_gt=True)
        include_tracking = True
        gt_source = str(args.gt_mot)
    else:
        gt_records = load_yolo_annotations_dir(
            args.gt_yolo_dir,
            image_width=args.img_width,
            image_height=args.img_height,
        )
        include_tracking = False
        gt_source = str(args.gt_yolo_dir)

    report = evaluate_benchmark(
        gt_records=gt_records,
        pred_records=pred_records,
        iou_thresh=args.iou_thresh,
        include_tracking=include_tracking,
        metadata={
            "pred_source": pred_source,
            "gt_source": gt_source,
            "roles": sorted(roles) if roles is not None else "all",
            "frame_offset": args.frame_offset,
        },
    )
    print(format_benchmark_report(report))

    if args.output_json is not None:
        out = write_benchmark_json(report, args.output_json)
        print(f"\nRelatório JSON salvo em: {out}")


if __name__ == "__main__":
    main()
