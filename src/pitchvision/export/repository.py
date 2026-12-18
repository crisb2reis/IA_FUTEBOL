"""SQLite-backed match history repository for PitchVision."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class MatchRecord:
    """Persisted metadata record for a processed match or clip."""

    match_id: str
    name: str
    source: str
    status: str
    created_at: str
    updated_at: str
    model_path: str | None = None
    config_version: str = "1"
    params: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MatchRepository:
    """Decoupled match persistence backed by local SQLite (PostgreSQL-ready schema)."""

    def __init__(self, db_path: str | Path = Path("data/runs/matches.db")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS matches (
                    match_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    model_path TEXT,
                    config_version TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    artifacts_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def register_match(
        self,
        match_id: str,
        name: str,
        source: str,
        status: str = "registered",
        model_path: str | None = None,
        config_version: str = "1",
        params: dict[str, Any] | None = None,
        artifacts: dict[str, str] | None = None,
    ) -> MatchRecord:
        """Insert or replace a match metadata entry."""
        now = _utc_now_iso()
        record = MatchRecord(
            match_id=match_id,
            name=name,
            source=source,
            status=status,
            created_at=now,
            updated_at=now,
            model_path=model_path,
            config_version=config_version,
            params=params or {},
            artifacts=artifacts or {},
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO matches (
                    match_id, name, source, status, created_at, updated_at,
                    model_path, config_version, params_json, artifacts_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.match_id,
                    record.name,
                    record.source,
                    record.status,
                    record.created_at,
                    record.updated_at,
                    record.model_path,
                    record.config_version,
                    json.dumps(record.params, ensure_ascii=False),
                    json.dumps(record.artifacts, ensure_ascii=False),
                ),
            )
            conn.commit()
        return record

    def update_match(
        self,
        match_id: str,
        status: str | None = None,
        artifacts: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> MatchRecord | None:
        """Update status, artifacts, or parameters for an existing match."""
        current = self.get_match(match_id)
        if current is None:
            return None
        new_status = status if status is not None else current.status
        new_artifacts = {**current.artifacts, **(artifacts or {})}
        new_params = {**current.params, **(params or {})}
        updated_at = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE matches
                SET status = ?, updated_at = ?, params_json = ?, artifacts_json = ?
                WHERE match_id = ?
                """,
                (
                    new_status,
                    updated_at,
                    json.dumps(new_params, ensure_ascii=False),
                    json.dumps(new_artifacts, ensure_ascii=False),
                    match_id,
                ),
            )
            conn.commit()
        return self.get_match(match_id)

    def get_match(self, match_id: str) -> MatchRecord | None:
        """Fetch a single match record by ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM matches WHERE match_id = ?", (match_id,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_matches(self, limit: int = 100) -> list[MatchRecord]:
        """List matches ordered from most recently updated to oldest."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM matches ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def delete_match(self, match_id: str) -> bool:
        """Delete a match record by ID."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM matches WHERE match_id = ?", (match_id,))
            conn.commit()
            return cursor.rowcount > 0

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MatchRecord:
        return MatchRecord(
            match_id=str(row["match_id"]),
            name=str(row["name"]),
            source=str(row["source"]),
            status=str(row["status"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            model_path=str(row["model_path"]) if row["model_path"] is not None else None,
            config_version=str(row["config_version"]),
            params=json.loads(row["params_json"]),
            artifacts=json.loads(row["artifacts_json"]),
        )
