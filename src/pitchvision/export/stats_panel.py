"""Statistics panel drawn over the annotated video (T2).

The panel shows cumulative match statistics up to the current frame. It is drawn in the
top-right corner so it does not cover the status badge (top-left) or the 2D minimap
(bottom-centre).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from pitchvision.config import StatsPanelConfig

PANEL_WIDTH_PX = 250
ROW_HEIGHT_PX = 22
PANEL_MARGIN_PX = 10
MISSING_VALUE = "-"


def build_panel_rows(stats: dict[str, Any], cfg: StatsPanelConfig) -> list[tuple[str, str]]:
    """Return (label, value) rows for the enabled items, in display order.

    ``stats`` uses the keys ``possession_pct`` (team -> percent), ``distance_km`` (team ->
    km), ``final_third_entries`` (team -> count) and ``shots`` (team -> count). Missing values
    are shown as ``-``, never as zero, so an unknown value is not mistaken for a real one.
    """

    def pair(key: str, fmt: str) -> str:
        values = stats.get(key) or {}
        out = []
        for team in ("team_0", "team_1"):
            v = values.get(team)
            out.append(MISSING_VALUE if v is None else fmt.format(v))
        return f"{out[0]}  |  {out[1]}"

    rows: list[tuple[str, str]] = []
    if cfg.show_possession:
        rows.append(("Posse de bola", pair("possession_pct", "{:.0f}%")))
    if cfg.show_distance:
        rows.append(("Distancia (km)", pair("distance_km", "{:.1f}")))
    if cfg.show_final_third_entries:
        rows.append(("Entradas no terco final", pair("final_third_entries", "{:d}")))
    if cfg.show_shots:
        rows.append(("Finalizacoes", pair("shots", "{:d}")))
    return rows


def draw_stats_panel(canvas: np.ndarray, rows: list[tuple[str, str]], opacity: float = 0.75) -> np.ndarray:
    """Draw ``rows`` in the top-right corner of ``canvas`` on a translucent dark box.

    Returns the same canvas array, modified in place. Nothing is drawn when there are no rows.
    """
    if not rows:
        return canvas
    fh, fw = canvas.shape[:2]
    width = min(PANEL_WIDTH_PX, max(0, fw - 2 * PANEL_MARGIN_PX))
    height = ROW_HEIGHT_PX * (len(rows) + 1) + 8
    if width < 120 or height + 2 * PANEL_MARGIN_PX >= fh:
        return canvas

    x0 = fw - width - PANEL_MARGIN_PX
    y0 = PANEL_MARGIN_PX
    roi = canvas[y0 : y0 + height, x0 : x0 + width]
    dark = np.full_like(roi, (20, 20, 20))
    canvas[y0 : y0 + height, x0 : x0 + width] = cv2.addWeighted(dark, opacity, roi, 1.0 - opacity, 0)

    cv2.putText(canvas, "Time A  |  Time B", (x0 + 8, y0 + ROW_HEIGHT_PX), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (240, 240, 240), 1, cv2.LINE_AA)
    for idx, (label, value) in enumerate(rows, start=1):
        y = y0 + ROW_HEIGHT_PX * (idx + 1)
        cv2.putText(canvas, label, (x0 + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    (200, 200, 200), 1, cv2.LINE_AA)
        (vw, _), _ = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(canvas, value, (x0 + width - vw - 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return canvas
