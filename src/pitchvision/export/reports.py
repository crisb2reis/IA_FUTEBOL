"""CSV and dependency-free PDF report exporters for PitchVision."""

from __future__ import annotations

import csv
import textwrap
from pathlib import Path
from typing import Any

import pandas as pd


def export_metrics_csv(
    summary: dict[str, Any],
    output_path: str | Path,
    tracks_parquet_path: str | Path | None = None,
) -> Path:
    """Export consolidated match KPIs, player physical stats, and events to CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    scalar_keys = [
        "total_segments",
        "wide_shot_segments",
        "processed_frames",
        "total_records",
        "unique_player_tracks",
        "raw_player_tracks",
        "team_0_tracks",
        "team_1_tracks",
        "ball_detection_rate",
        "homography_valid_rate",
    ]
    for key in scalar_keys:
        if key in summary:
            rows.append(
                {
                    "section": "summary",
                    "metric": key,
                    "team_id": "",
                    "track_id": "",
                    "value": summary[key],
                    "extra": "",
                }
            )

    pos = summary.get("team_possession_proxy_pct")
    if isinstance(pos, dict):
        for team_key, pct in pos.items():
            rows.append(
                {
                    "section": "possession_proxy",
                    "metric": "possession_pct",
                    "team_id": team_key,
                    "track_id": "",
                    "value": pct,
                    "extra": "",
                }
            )

    analytics = summary.get("analytics") or {}
    physical = analytics.get("physical") or {}
    for player in physical.get("players", []) or []:
        rows.append(
            {
                "section": "physical_player",
                "metric": "distance_m",
                "team_id": player.get("team_id", ""),
                "track_id": player.get("track_id", ""),
                "value": player.get("distance_m", 0.0),
                "extra": (
                    f"max_speed={player.get('max_speed_mps', 0.0)};"
                    f"sprints={player.get('sprint_count', 0)};"
                    f"max_accel={player.get('max_accel_mps2', 0.0)}"
                ),
            }
        )

    events_block = summary.get("events") or {}
    for ev in events_block.get("events", []) or []:
        pos_m = ev.get("position_m") or {}
        rows.append(
            {
                "section": "event",
                "metric": ev.get("event_type", ""),
                "team_id": ev.get("team_id", ""),
                "track_id": ev.get("actor_track_id", ""),
                "value": ev.get("timestamp_s", 0.0),
                "extra": (
                    f"x={pos_m.get('x', '')};y={pos_m.get('y', '')};"
                    f"conf={ev.get('confidence', '')};status={ev.get('review_status', 'unreviewed')}"
                ),
            }
        )

    if tracks_parquet_path is not None:
        pq = Path(tracks_parquet_path)
        if pq.exists():
            df = pd.read_parquet(pq)
            rows.append(
                {
                    "section": "parquet",
                    "metric": "row_count",
                    "team_id": "",
                    "track_id": "",
                    "value": len(df),
                    "extra": pq.name,
                }
            )

    fieldnames = ["section", "metric", "team_id", "track_id", "value", "extra"]
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out


def _pdf_escape(text: str) -> str:
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_minimal_pdf(lines: list[str], page_width: int = 595, page_height: int = 842) -> bytes:
    """Build a valid multi-page PDF 1.4 document with Helvetica text lines."""
    lines_per_page = 48
    pages = [lines[i : i + lines_per_page] for i in range(0, max(1, len(lines)), lines_per_page)]

    objects: list[bytes] = []
    # Reserve object IDs: 1=Catalog, 2=Pages, 3=Font, then pairs of (Page, Content)
    page_ids: list[int] = []
    for idx in range(len(pages)):
        page_ids.append(4 + idx * 2)

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids).encode("ascii")
    objects.append(b"<< /Type /Pages /Kids [ " + kids + f" ] /Count {len(pages)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")

    for idx, page_lines in enumerate(pages):
        content_id = 5 + idx * 2
        stream_parts = [b"BT", b"/F1 10 Tf", b"42 800 Td", b"14 TL"]
        for line in page_lines:
            escaped = _pdf_escape(line).encode("latin-1")
            stream_parts.append(b"(" + escaped + b") Tj T*")
        stream_parts.append(b"ET")
        stream_bytes = b"\n".join(stream_parts)

        page_obj = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_width} {page_height}] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode("ascii")
        content_obj = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        pdf.extend(body)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(pdf)


def export_summary_pdf(
    summary: dict[str, Any],
    output_path: str | Path,
    title: str = "PitchVision - Relatório Técnico",
    match_meta: dict[str, Any] | None = None,
) -> Path:
    """Generate a structured PDF technical/executive report from summary metrics."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [title, "=" * 70, ""]
    if match_meta:
        lines.append("Identificação da Partida / Trecho:")
        for key, value in match_meta.items():
            lines.append(f"  - {key}: {value}")
        lines.append("")

    lines.append("Resumo Geral:")
    lines.append(
        f"  - Segmentos analisados: {summary.get('wide_shot_segments', 0)} / {summary.get('total_segments', 0)}"
    )
    lines.append(f"  - Quadros processados: {summary.get('processed_frames', 0)}")
    lines.append(f"  - Trajetórias únicas de jogadores: {summary.get('unique_player_tracks', 0)}")
    lines.append(f"  - Taxa de detecção da bola: {float(summary.get('ball_detection_rate', 0.0)) * 100:.1f}%")
    lines.append(
        f"  - Taxa de homografia 2D válida: {float(summary.get('homography_valid_rate', 0.0)) * 100:.1f}%"
    )
    pos = summary.get("team_possession_proxy_pct")
    if isinstance(pos, dict):
        lines.append(f"  - Posse estimada: Time 1 {pos.get('team_0', 0)}% | Time 2 {pos.get('team_1', 0)}%")
    lines.append("")

    analytics = summary.get("analytics") or {}
    physical = analytics.get("physical")
    if isinstance(physical, dict):
        lines.append("Métricas Físicas (estimadas):")
        lines.append(f"  - Distância total: {physical.get('total_distance_m', 0.0)} m")
        lines.append(f"  - Velocidade máx.: {physical.get('max_speed_mps', 0.0)} m/s")
        lines.append(f"  - Aceleração máx.: {physical.get('max_accel_mps2', 0.0)} m/s2")
        if physical.get("disclaimer"):
            lines.extend(textwrap.wrap(f"  Obs: {physical['disclaimer']}", width=88))
        lines.append("")

    pc = analytics.get("pitch_control")
    if isinstance(pc, dict):
        lines.append("Métricas Táticas:")
        lines.append(
            f"  - Pitch Control: Time 1 {pc.get('team_0_pct', 0)}% | Time 2 {pc.get('team_1_pct', 0)}% "
            f"(disputado {pc.get('contested_pct', 0)}%)"
        )
        lines.append("")

    events_block = summary.get("events")
    if isinstance(events_block, dict):
        lines.append("Eventos Detectados:")
        lines.append(f"  - Total: {events_block.get('total_events', 0)}")
        counts = events_block.get("counts_by_type") or {}
        if counts:
            lines.append(f"  - Por tipo: {counts}")
        xg = events_block.get("experimental_xg_xa") or {}
        if xg.get("status") == "experimental":
            lines.append(
                f"  - [EXPERIMENTAL] xG Time 1={xg.get('team_0', {}).get('xg', 0.0)} "
                f"| Time 2={xg.get('team_1', {}).get('xg', 0.0)}"
            )
        lines.append("")

    warnings = summary.get("framing_warnings") or (summary.get("camera_gate") or {}).get("warnings") or []
    if warnings:
        lines.append("Avisos de Enquadramento / Qualidade:")
        for w in warnings:
            lines.extend(textwrap.wrap(f"  - {w}", width=88))
        lines.append("")

    telemetry = summary.get("telemetry")
    if isinstance(telemetry, dict):
        lines.append("Telemetria:")
        lines.append(
            f"  - FPS efetivo: {telemetry.get('fps_effective', 0.0)} | "
            f"Tempo total: {telemetry.get('total_seconds', 0.0)}s | "
            f"Dispositivo: {telemetry.get('device', 'cpu')}"
        )

    out.write_bytes(_build_minimal_pdf(lines))
    return out
