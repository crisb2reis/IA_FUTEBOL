"""Tracking and detection benchmark suite (HOTA, AssA, IDF1, MOTA, IDSW, mAP)."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

DEFAULT_HOTA_ALPHAS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))
DEFAULT_MAP_THRESHOLDS: tuple[float, ...] = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))


@dataclass(frozen=True)
class BoxRecord:
    """Normalized bounding box observation for tracking/detection evaluation."""

    frame_id: int
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0
    role: str = "player"


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two ``(N, 4)`` and ``(M, 4)`` xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)

    inter_x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter_area

    return np.where(union > 0.0, inter_area / union, 0.0)


def load_tracks_parquet(
    path: str | Path,
    roles: set[str] | None = None,
    include_interpolated: bool = True,
    frame_offset: int = 0,
    min_conf: float = 0.0,
) -> list[BoxRecord]:
    """Load predictions from PitchVision ``tracks.parquet`` into ``BoxRecord`` objects."""
    df = pd.read_parquet(Path(path))
    if df.empty:
        return []

    if roles is not None:
        df = df[df["role"].isin(roles)]
    if not include_interpolated and "is_interpolated" in df.columns:
        df = df[~df["is_interpolated"].astype(bool)]
    if min_conf > 0.0 and "confidence" in df.columns:
        df = df[df["confidence"].astype(float) >= min_conf]

    records: list[BoxRecord] = []
    for row in df.itertuples(index=False):
        seg_id = int(getattr(row, "segment_id", 0))
        raw_tid = int(row.track_id)
        # Keep track IDs unique across segments if parquet combines multiple segments
        tid = raw_tid if raw_tid < 0 else (seg_id * 1_000_000 + raw_tid)
        records.append(
            BoxRecord(
                frame_id=int(row.frame_id) + frame_offset,
                track_id=tid,
                x1=float(row.x1),
                y1=float(row.y1),
                x2=float(row.x2),
                y2=float(row.y2),
                confidence=float(getattr(row, "confidence", 1.0)),
                role=str(getattr(row, "role", "player")),
            )
        )
    return records


def load_mot_txt(
    path: str | Path,
    is_gt: bool = False,
    min_conf: float = 0.0,
    frame_offset: int = 0,
    default_role: str = "player",
) -> list[BoxRecord]:
    """Load records from MOTChallenge CSV format: ``frame,id,x,y,w,h,conf,...``."""
    records: list[BoxRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            frame_id = int(float(parts[0])) + frame_offset
            track_id = int(float(parts[1]))
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            conf = float(parts[6]) if len(parts) >= 7 else 1.0

            if is_gt and conf <= 0.0:
                continue
            if not is_gt and conf < min_conf:
                continue
            if w <= 0.0 or h <= 0.0:
                continue

            records.append(
                BoxRecord(
                    frame_id=frame_id,
                    track_id=track_id,
                    x1=x,
                    y1=y,
                    x2=x + w,
                    y2=y + h,
                    confidence=conf,
                    role=default_role,
                )
            )
    return records


def _extract_frame_index(stem: str, fallback_idx: int) -> int:
    match = re.search(r"(\d+)$", stem)
    return int(match.group(1)) if match else fallback_idx


def load_yolo_annotations_dir(
    labels_dir: str | Path,
    image_width: int,
    image_height: int,
    class_map: dict[int, str] | None = None,
    roles: set[str] | None = None,
    frame_offset: int = 0,
) -> list[BoxRecord]:
    """Load per-frame YOLO ``.txt`` annotations (``cls cx cy w h [conf]``) as pixel boxes."""
    directory = Path(labels_dir)
    if not directory.exists():
        raise FileNotFoundError(f"YOLO labels directory not found: {directory}")

    txt_files = sorted(directory.glob("*.txt"))
    records: list[BoxRecord] = []
    for idx, txt_path in enumerate(txt_files):
        frame_id = _extract_frame_index(txt_path.stem, idx) + frame_offset
        with txt_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                role = class_map.get(cls_id, str(cls_id)) if class_map else str(cls_id)
                if roles is not None and role not in roles:
                    continue
                cx = float(parts[1]) * image_width
                cy = float(parts[2]) * image_height
                w = float(parts[3]) * image_width
                h = float(parts[4]) * image_height
                conf = float(parts[5]) if len(parts) >= 6 else 1.0
                if w <= 0.0 or h <= 0.0:
                    continue
                records.append(
                    BoxRecord(
                        frame_id=frame_id,
                        track_id=-1,
                        x1=cx - 0.5 * w,
                        y1=cy - 0.5 * h,
                        x2=cx + 0.5 * w,
                        y2=cy + 0.5 * h,
                        confidence=conf,
                        role=role,
                    )
                )
    return records


def _group_by_frame(records: list[BoxRecord]) -> dict[int, list[BoxRecord]]:
    grouped: dict[int, list[BoxRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.frame_id].append(rec)
    return grouped


def _boxes_array(records: list[BoxRecord]) -> np.ndarray:
    if not records:
        return np.empty((0, 4), dtype=np.float64)
    return np.array([[r.x1, r.y1, r.x2, r.y2] for r in records], dtype=np.float64)


def compute_clear_mot_metrics(
    gt_records: list[BoxRecord],
    pred_records: list[BoxRecord],
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    """Compute CLEAR MOT metrics (MOTA, IDSW count/rate, FP, FN)."""
    gt_by_frame = _group_by_frame(gt_records)
    pred_by_frame = _group_by_frame(pred_records)
    all_frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))

    last_matched_pred: dict[int, int] = {}
    total_gt = len(gt_records)
    total_pred = len(pred_records)
    total_tp = 0
    total_fp = 0
    total_fn = 0
    idsw = 0

    for fid in all_frames:
        gts = gt_by_frame.get(fid, [])
        preds = pred_by_frame.get(fid, [])
        if not gts:
            total_fp += len(preds)
            continue
        if not preds:
            total_fn += len(gts)
            continue

        iou_mat = compute_iou_matrix(_boxes_array(gts), _boxes_array(preds))
        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        frame_matches: list[tuple[int, int]] = []

        # Standard CLEAR MOT step 1: preserve previous-frame ID hypothesis if still valid
        for gi, g in enumerate(gts):
            prev_tid = last_matched_pred.get(g.track_id)
            if prev_tid is None:
                continue
            for pi, p in enumerate(preds):
                if p.track_id == prev_tid and pi not in matched_pred and iou_mat[gi, pi] >= iou_thresh:
                    matched_gt.add(gi)
                    matched_pred.add(pi)
                    frame_matches.append((gi, pi))
                    break

        # Step 2: Hungarian matching on remaining GT and predicted boxes
        rem_gt = [i for i in range(len(gts)) if i not in matched_gt]
        rem_pred = [j for j in range(len(preds)) if j not in matched_pred]
        if rem_gt and rem_pred:
            sub_iou = iou_mat[np.ix_(rem_gt, rem_pred)]
            row_ind, col_ind = linear_sum_assignment(-sub_iou)
            for ri, ci in zip(row_ind, col_ind):
                if sub_iou[ri, ci] >= iou_thresh:
                    frame_matches.append((rem_gt[ri], rem_pred[ci]))

        for gi, pi in frame_matches:
            gid = gts[gi].track_id
            pid = preds[pi].track_id
            if gid in last_matched_pred and last_matched_pred[gid] != pid:
                idsw += 1
            last_matched_pred[gid] = pid

        tp = len(frame_matches)
        total_tp += tp
        total_fp += len(preds) - tp
        total_fn += len(gts) - tp

    mota = 1.0 - (total_fp + total_fn + idsw) / float(total_gt) if total_gt > 0 else 0.0
    idsw_rate = idsw / float(total_gt) if total_gt > 0 else 0.0
    return {
        "MOTA": round(float(mota), 4),
        "IDSW": int(idsw),
        "idsw_rate": round(float(idsw_rate), 6),
        "TP": int(total_tp),
        "FP": int(total_fp),
        "FN": int(total_fn),
        "total_gt": int(total_gt),
        "total_pred": int(total_pred),
        "frames": len(all_frames),
    }


def compute_idf1_metrics(
    gt_records: list[BoxRecord],
    pred_records: list[BoxRecord],
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    """Compute global identity metrics (IDF1, IDTP, IDFP, IDFN)."""
    gt_ids = sorted({r.track_id for r in gt_records})
    pred_ids = sorted({r.track_id for r in pred_records})
    total_gt = len(gt_records)
    total_pred = len(pred_records)

    if not gt_ids or not pred_ids:
        return {
            "IDF1": 0.0,
            "IDTP": 0,
            "IDFP": int(total_pred),
            "IDFN": int(total_gt),
        }

    gt_idx = {tid: i for i, tid in enumerate(gt_ids)}
    pred_idx = {tid: i for i, tid in enumerate(pred_ids)}
    match_counts = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)

    gt_by_frame = _group_by_frame(gt_records)
    pred_by_frame = _group_by_frame(pred_records)
    for fid in set(gt_by_frame.keys()) & set(pred_by_frame.keys()):
        gts = gt_by_frame[fid]
        preds = pred_by_frame[fid]
        iou_mat = compute_iou_matrix(_boxes_array(gts), _boxes_array(preds))
        for gi, g in enumerate(gts):
            for pi, p in enumerate(preds):
                if iou_mat[gi, pi] >= iou_thresh:
                    match_counts[gt_idx[g.track_id], pred_idx[p.track_id]] += 1

    row_ind, col_ind = linear_sum_assignment(-match_counts)
    idtp = int(match_counts[row_ind, col_ind].sum())
    idfp = total_pred - idtp
    idfn = total_gt - idtp
    denom = 2 * idtp + idfp + idfn
    idf1 = (2.0 * idtp / float(denom)) if denom > 0 else 0.0
    return {
        "IDF1": round(float(idf1), 4),
        "IDTP": idtp,
        "IDFP": int(idfp),
        "IDFN": int(idfn),
    }


def compute_hota_metrics(
    gt_records: list[BoxRecord],
    pred_records: list[BoxRecord],
    alphas: tuple[float, ...] = DEFAULT_HOTA_ALPHAS,
) -> dict[str, Any]:
    """Compute HOTA, DetA, and AssA averaged across similarity thresholds ``alphas``."""
    gt_by_frame = _group_by_frame(gt_records)
    pred_by_frame = _group_by_frame(pred_records)
    common_frames = sorted(set(gt_by_frame.keys()) & set(pred_by_frame.keys()))

    total_gt = len(gt_records)
    total_pred = len(pred_records)
    if total_gt == 0 or total_pred == 0:
        return {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0}

    gt_counts: dict[int, int] = defaultdict(int)
    pred_counts: dict[int, int] = defaultdict(int)
    for g in gt_records:
        gt_counts[g.track_id] += 1
    for p in pred_records:
        pred_counts[p.track_id] += 1

    # Precompute IoU matrices per frame for reuse across all alphas
    frame_ious: list[tuple[list[BoxRecord], list[BoxRecord], np.ndarray]] = []
    potential_pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    for fid in common_frames:
        gts = gt_by_frame[fid]
        preds = pred_by_frame[fid]
        iou_mat = compute_iou_matrix(_boxes_array(gts), _boxes_array(preds))
        frame_ious.append((gts, preds, iou_mat))
        for gi, g in enumerate(gts):
            for pi, p in enumerate(preds):
                if iou_mat[gi, pi] > 0.0:
                    potential_pair_counts[(g.track_id, p.track_id)] += 1

    det_scores: list[float] = []
    ass_scores: list[float] = []
    hota_scores: list[float] = []

    for alpha in alphas:
        tpa: dict[tuple[int, int], int] = defaultdict(int)
        tp_total = 0

        for gts, preds, iou_mat in frame_ious:
            # Align matching score with HOTA's global association weighting while gating by alpha
            score = np.where(iou_mat >= alpha, iou_mat, -1e6)
            if np.max(score) < 0.0:
                continue
            for gi, g in enumerate(gts):
                for pi, p in enumerate(preds):
                    if iou_mat[gi, pi] >= alpha:
                        pc = potential_pair_counts.get((g.track_id, p.track_id), 0)
                        union_id = gt_counts[g.track_id] + pred_counts[p.track_id] - pc
                        assoc_prior = pc / float(max(1, union_id))
                        score[gi, pi] = assoc_prior + 1e-3 * iou_mat[gi, pi]

            row_ind, col_ind = linear_sum_assignment(-score)
            for gi, pi in zip(row_ind, col_ind):
                if iou_mat[gi, pi] >= alpha:
                    tp_total += 1
                    tpa[(gts[gi].track_id, preds[pi].track_id)] += 1

        fp_total = total_pred - tp_total
        fn_total = total_gt - tp_total
        denom = tp_total + fp_total + fn_total
        det_a = (tp_total / float(denom)) if denom > 0 else 0.0

        if tp_total > 0:
            ass_sum = 0.0
            for (gid, pid), count in tpa.items():
                pair_denom = gt_counts[gid] + pred_counts[pid] - count
                if pair_denom > 0:
                    ass_sum += (count * count) / float(pair_denom)
            ass_a = ass_sum / float(tp_total)
        else:
            ass_a = 0.0

        det_scores.append(det_a)
        ass_scores.append(ass_a)
        hota_scores.append(math.sqrt(max(0.0, det_a * ass_a)))

    return {
        "HOTA": round(float(np.mean(hota_scores)), 4),
        "DetA": round(float(np.mean(det_scores)), 4),
        "AssA": round(float(np.mean(ass_scores)), 4),
    }


def _compute_ap_at_iou(
    gt_by_frame: dict[int, list[BoxRecord]],
    sorted_preds: list[BoxRecord],
    total_gt: int,
    iou_thresh: float,
) -> tuple[float, int, int, int]:
    """Compute all-point interpolated Average Precision and TP/FP/FN at one IoU threshold."""
    if total_gt == 0:
        return 0.0, 0, len(sorted_preds), 0
    if not sorted_preds:
        return 0.0, 0, 0, total_gt

    matched_flags: dict[int, np.ndarray] = {
        fid: np.zeros(len(gts), dtype=bool) for fid, gts in gt_by_frame.items()
    }
    gt_boxes_cache: dict[int, np.ndarray] = {
        fid: _boxes_array(gts) for fid, gts in gt_by_frame.items()
    }

    tps = np.zeros(len(sorted_preds), dtype=np.float64)
    fps = np.zeros(len(sorted_preds), dtype=np.float64)

    for idx, pred in enumerate(sorted_preds):
        gt_boxes = gt_boxes_cache.get(pred.frame_id)
        if gt_boxes is None or len(gt_boxes) == 0:
            fps[idx] = 1.0
            continue
        p_box = np.array([[pred.x1, pred.y1, pred.x2, pred.y2]], dtype=np.float64)
        ious = compute_iou_matrix(p_box, gt_boxes)[0]
        best_idx = int(np.argmax(ious))
        if ious[best_idx] >= iou_thresh and not matched_flags[pred.frame_id][best_idx]:
            matched_flags[pred.frame_id][best_idx] = True
            tps[idx] = 1.0
        else:
            fps[idx] = 1.0

    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)
    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx_change = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx_change + 1] - mrec[idx_change]) * mpre[idx_change + 1]))

    tp_count = int(tps.sum())
    fp_count = int(fps.sum())
    fn_count = total_gt - tp_count
    return ap, tp_count, fp_count, fn_count


def compute_detection_metrics(
    gt_records: list[BoxRecord],
    pred_records: list[BoxRecord],
    iou_thresholds: tuple[float, ...] = DEFAULT_MAP_THRESHOLDS,
) -> dict[str, Any]:
    """Compute Precision, Recall, mAP@50, and mAP@50-95 across all frames."""
    gt_by_frame = _group_by_frame(gt_records)
    sorted_preds = sorted(pred_records, key=lambda r: r.confidence, reverse=True)
    total_gt = len(gt_records)

    aps: dict[float, float] = {}
    tp_50 = fp_50 = 0
    fn_50 = total_gt
    for thr in iou_thresholds:
        ap, tp, fp, fn = _compute_ap_at_iou(gt_by_frame, sorted_preds, total_gt, thr)
        aps[thr] = ap
        if abs(thr - 0.5) < 1e-6:
            tp_50, fp_50, fn_50 = tp, fp, fn

    if 0.5 not in aps and all(abs(t - 0.5) >= 1e-6 for t in iou_thresholds):
        ap_50, tp_50, fp_50, fn_50 = _compute_ap_at_iou(gt_by_frame, sorted_preds, total_gt, 0.5)
    else:
        ap_50 = next(v for k, v in aps.items() if abs(k - 0.5) < 1e-6)

    precision = tp_50 / float(tp_50 + fp_50) if (tp_50 + fp_50) > 0 else 0.0
    recall = tp_50 / float(total_gt) if total_gt > 0 else 0.0
    map_50_95 = float(np.mean(list(aps.values()))) if aps else 0.0

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "map50": round(float(ap_50), 4),
        "map50_95": round(float(map_50_95), 4),
        "tp_50": int(tp_50),
        "fp_50": int(fp_50),
        "fn_50": int(fn_50),
    }


def evaluate_benchmark(
    gt_records: list[BoxRecord],
    pred_records: list[BoxRecord],
    iou_thresh: float = 0.5,
    include_tracking: bool = True,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full tracking + detection benchmark and return a JSON-serializable report."""
    detection = compute_detection_metrics(gt_records, pred_records)
    tracking: dict[str, Any] | None = None
    if include_tracking:
        clear = compute_clear_mot_metrics(gt_records, pred_records, iou_thresh=iou_thresh)
        idf1 = compute_idf1_metrics(gt_records, pred_records, iou_thresh=iou_thresh)
        hota = compute_hota_metrics(gt_records, pred_records)
        tracking = {
            "HOTA": hota["HOTA"],
            "DetA": hota["DetA"],
            "AssA": hota["AssA"],
            "IDF1": idf1["IDF1"],
            "MOTA": clear["MOTA"],
            "IDSW": clear["IDSW"],
            "idsw_rate": clear["idsw_rate"],
            "TP": clear["TP"],
            "FP": clear["FP"],
            "FN": clear["FN"],
            "IDTP": idf1["IDTP"],
            "IDFP": idf1["IDFP"],
            "IDFN": idf1["IDFN"],
            "total_gt": clear["total_gt"],
            "total_pred": clear["total_pred"],
            "frames": clear["frames"],
        }

    return {
        "iou_threshold": float(iou_thresh),
        "tracking": tracking,
        "detection": detection,
        "metadata": metadata or {},
    }


def format_benchmark_report(report: dict[str, Any]) -> str:
    """Format benchmark report dictionary into a concise console summary."""
    lines = ["=== PitchVision Benchmark Report ==="]
    lines.append(f"IoU threshold: {report['iou_threshold']:.2f}")

    tracking = report.get("tracking")
    if tracking is not None:
        lines.append("")
        lines.append("Tracking Metrics:")
        lines.append(f"  HOTA:      {tracking['HOTA']:.4f}  (DetA={tracking['DetA']:.4f}, AssA={tracking['AssA']:.4f})")
        lines.append(f"  IDF1:      {tracking['IDF1']:.4f}  (IDTP={tracking['IDTP']}, IDFP={tracking['IDFP']}, IDFN={tracking['IDFN']})")
        lines.append(f"  MOTA:      {tracking['MOTA']:.4f}  (TP={tracking['TP']}, FP={tracking['FP']}, FN={tracking['FN']})")
        lines.append(f"  IDSW:      {tracking['IDSW']}  (rate={tracking['idsw_rate']:.4%})")
        lines.append(f"  Frames:    {tracking['frames']}  (GT={tracking['total_gt']}, Pred={tracking['total_pred']})")

    det = report["detection"]
    lines.append("")
    lines.append("Detection Metrics:")
    lines.append(f"  Precision: {det['precision']:.4f}")
    lines.append(f"  Recall:    {det['recall']:.4f}")
    lines.append(f"  mAP@50:    {det['map50']:.4f}")
    lines.append(f"  mAP@50-95: {det['map50_95']:.4f}")
    return "\n".join(lines)


def write_benchmark_json(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write benchmark report as formatted JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    return out
