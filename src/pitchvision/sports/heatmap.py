"""Occupancy heatmaps per team and per player on the pitch (M3).

Each grid cell counts the frames a player spent inside it. Only frames with a valid
homography are used, so positions are in real pitch metres (105 x 68).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from pitchvision.sports.metrics import PITCH_LENGTH_M, PITCH_WIDTH_M, _records_to_df, _valid_projected_players

HEATMAP_CELL_M = 5.0
HEATMAP_DISCLAIMER = (
    "Mapa de calor de ocupação estimado a partir de posições projetadas no campo. "
    "Só usa quadros com homografia válida; a precisão depende da calibração."
)


def _grid_shape() -> tuple[int, int]:
    ny = math.ceil(PITCH_WIDTH_M / HEATMAP_CELL_M)
    nx = math.ceil(PITCH_LENGTH_M / HEATMAP_CELL_M)
    return ny, nx


def _count_grid(xs: np.ndarray, ys: np.ndarray, shape: tuple[int, int]) -> list[list[int]]:
    ny, nx = shape
    grid = np.zeros((ny, nx), dtype=int)
    if xs.size:
        ix = np.clip((xs / HEATMAP_CELL_M).astype(int), 0, nx - 1)
        iy = np.clip((ys / HEATMAP_CELL_M).astype(int), 0, ny - 1)
        np.add.at(grid, (iy, ix), 1)
    return grid.tolist()


def compute_heatmap(records: list[Any] | pd.DataFrame) -> dict[str, Any]:
    """Count frames per grid cell for each team and each player.

    Returns ``status: "sem dados"`` and empty grids when no projected players exist.
    Grids are indexed ``grid[row][col]`` with row = y (width) and col = x (length).
    """
    shape = _grid_shape()
    df = _records_to_df(records)
    players = _valid_projected_players(df)
    players = players[
        (players["x_2d"] >= 0)
        & (players["x_2d"] <= PITCH_LENGTH_M)
        & (players["y_2d"] >= 0)
        & (players["y_2d"] <= PITCH_WIDTH_M)
    ]
    base = {
        "disclaimer": HEATMAP_DISCLAIMER,
        "cell_m": HEATMAP_CELL_M,
        "grid_shape": list(shape),
        "pitch_m": {"length": PITCH_LENGTH_M, "width": PITCH_WIDTH_M},
    }
    if players.empty:
        return {
            **base,
            "status": "sem dados",
            "teams": {"team_0": None, "team_1": None},
            "players": [],
        }

    teams: dict[str, list[list[int]]] = {}
    for team_id in (0, 1):
        team_df = players[players["team_id"] == team_id]
        teams[f"team_{team_id}"] = _count_grid(
            team_df["x_2d"].to_numpy(dtype=float),
            team_df["y_2d"].to_numpy(dtype=float),
            shape,
        )

    player_rows: list[dict[str, Any]] = []
    for track_id, grp in players.groupby("track_id"):
        player_rows.append(
            {
                "track_id": int(track_id),
                "team_id": int(grp["team_id"].iloc[0]),
                "frames": int(len(grp)),
                "grid": _count_grid(
                    grp["x_2d"].to_numpy(dtype=float),
                    grp["y_2d"].to_numpy(dtype=float),
                    shape,
                ),
            }
        )
    player_rows.sort(key=lambda p: p["frames"], reverse=True)
    return {**base, "status": "ok", "teams": teams, "players": player_rows}
