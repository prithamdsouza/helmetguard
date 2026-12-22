"""Thread-safe SQLite repository for confirmed incidents and safety ROI zones."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from backend.schemas import IncidentRecord, ZoneCreate, ZonePoint, ZoneRecord


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class IncidentStore:
    """Persists safety violation events and monitored polygon ROI zones."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS incidents (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        track_id INTEGER,
                        camera_id TEXT NOT NULL DEFAULT 'default',
                        zone_name TEXT NOT NULL DEFAULT 'full_frame',
                        severity TEXT NOT NULL DEFAULT 'high',
                        confidence REAL NOT NULL,
                        bbox_json TEXT NOT NULL,
                        consecutive_frames INTEGER NOT NULL DEFAULT 1,
                        acknowledged INTEGER NOT NULL DEFAULT 0,
                        notes TEXT,
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_incidents_created_at
                        ON incidents (created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_incidents_ack
                        ON incidents (acknowledged);

                    CREATE TABLE IF NOT EXISTS zones (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL UNIQUE,
                        points_json TEXT NOT NULL,
                        enabled INTEGER NOT NULL DEFAULT 1,
                        severity TEXT NOT NULL DEFAULT 'high',
                        created_at TEXT NOT NULL
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def record_incident(
        self,
        *,
        track_id: Optional[int],
        zone_name: str,
        severity: str,
        confidence: float,
        bbox: Tuple[float, float, float, float],
        consecutive_frames: int,
        camera_id: str = "default",
    ) -> IncidentRecord:
        """Insert a confirmed safety violation event and return the stored record."""
        created_at = _utc_now_iso()
        bbox_list = [round(float(v), 2) for v in bbox]
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO incidents (
                        track_id, camera_id, zone_name, severity, confidence,
                        bbox_json, consecutive_frames, acknowledged, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, NULL, ?)
                    """,
                    (
                        track_id,
                        camera_id,
                        zone_name,
                        severity,
                        round(float(confidence), 4),
                        json.dumps(bbox_list),
                        int(consecutive_frames),
                        created_at,
                    ),
                )
                conn.commit()
                incident_id = int(cur.lastrowid)
            finally:
                conn.close()

        return IncidentRecord(
            id=incident_id,
            track_id=track_id,
            camera_id=camera_id,
            zone_name=zone_name,
            severity=severity if severity in {"high", "medium", "low"} else "high",
            confidence=round(float(confidence), 4),
            bbox=(bbox_list[0], bbox_list[1], bbox_list[2], bbox_list[3]),
            consecutive_frames=int(consecutive_frames),
            acknowledged=False,
            notes=None,
            created_at=created_at,
        )

    def list_incidents(
        self,
        limit: int = 100,
        offset: int = 0,
        acknowledged: Optional[bool] = None,
        severity: Optional[str] = None,
        zone_name: Optional[str] = None,
    ) -> List[IncidentRecord]:
        """Query incidents newest-first with optional filters."""
        clauses: List[str] = []
        params: List[object] = []

        if acknowledged is not None:
            clauses.append("acknowledged = ?")
            params.append(1 if acknowledged else 0)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if zone_name:
            clauses.append("zone_name = ?")
            params.append(zone_name)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM incidents
            {where}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """
        params.extend([max(1, min(limit, 500)), max(0, offset)])

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                conn.close()

        return [self._row_to_incident(row) for row in rows]

    def count_incidents(self, acknowledged: Optional[bool] = None) -> int:
        sql = "SELECT COUNT(*) FROM incidents"
        params: List[object] = []
        if acknowledged is not None:
            sql += " WHERE acknowledged = ?"
            params.append(1 if acknowledged else 0)
        with self._lock:
            conn = self._connect()
            try:
                return int(conn.execute(sql, params).fetchone()[0])
            finally:
                conn.close()

    def acknowledge_incident(
        self, incident_id: int, acknowledged: bool = True, notes: Optional[str] = None
    ) -> Optional[IncidentRecord]:
        """Update acknowledgement status and optional operator note."""
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    UPDATE incidents
                    SET acknowledged = ?, notes = COALESCE(?, notes)
                    WHERE id = ?
                    """,
                    (1 if acknowledged else 0, notes, incident_id),
                )
                conn.commit()
                if cur.rowcount == 0:
                    return None
                row = conn.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
            finally:
                conn.close()
        return self._row_to_incident(row) if row else None

    def export_incidents_csv(self) -> str:
        """Export stored incidents as RFC-compliant CSV string."""
        items = self.list_incidents(limit=500, offset=0)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "created_at",
                "track_id",
                "camera_id",
                "zone_name",
                "severity",
                "confidence",
                "consecutive_frames",
                "acknowledged",
                "notes",
                "x1",
                "y1",
                "x2",
                "y2",
            ]
        )
        for item in items:
            writer.writerow(
                [
                    item.id,
                    item.created_at,
                    item.track_id if item.track_id is not None else "",
                    item.camera_id,
                    item.zone_name,
                    item.severity,
                    item.confidence,
                    item.consecutive_frames,
                    item.acknowledged,
                    item.notes or "",
                    item.bbox[0],
                    item.bbox[1],
                    item.bbox[2],
                    item.bbox[3],
                ]
            )
        return buf.getvalue()

    def upsert_zone(self, payload: ZoneCreate) -> ZoneRecord:
        """Create or update a named ROI safety zone."""
        points_data = [{"x": round(p.x, 4), "y": round(p.y, 4)} for p in payload.points]
        created_at = _utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO zones (name, points_json, enabled, severity, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(name) DO UPDATE SET
                        points_json = excluded.points_json,
                        enabled = excluded.enabled,
                        severity = excluded.severity
                    """,
                    (
                        payload.name.strip(),
                        json.dumps(points_data),
                        1 if payload.enabled else 0,
                        payload.severity,
                        created_at,
                    ),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM zones WHERE name = ?", (payload.name.strip(),)
                ).fetchone()
            finally:
                conn.close()
        return self._row_to_zone(row)

    def list_zones(self) -> List[ZoneRecord]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT * FROM zones ORDER BY id ASC").fetchall()
            finally:
                conn.close()
        return [self._row_to_zone(row) for row in rows]

    def get_zone_tuples(self) -> List[Tuple[str, Sequence[Tuple[float, float]], bool, str]]:
        """Return lightweight geometry tuples for the ComplianceEngine."""
        return [
            (z.name, [(p.x, p.y) for p in z.points], z.enabled, z.severity)
            for z in self.list_zones()
        ]

    def delete_zone(self, zone_id: int) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM zones WHERE id = ?", (zone_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    @staticmethod
    def _row_to_incident(row: sqlite3.Row) -> IncidentRecord:
        bbox = json.loads(row["bbox_json"])
        sev = row["severity"]
        return IncidentRecord(
            id=int(row["id"]),
            track_id=row["track_id"],
            camera_id=row["camera_id"],
            zone_name=row["zone_name"],
            severity=sev if sev in {"high", "medium", "low"} else "high",
            confidence=float(row["confidence"]),
            bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            consecutive_frames=int(row["consecutive_frames"]),
            acknowledged=bool(row["acknowledged"]),
            notes=row["notes"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_zone(row: sqlite3.Row) -> ZoneRecord:
        pts_raw = json.loads(row["points_json"])
        sev = row["severity"]
        return ZoneRecord(
            id=int(row["id"]),
            name=row["name"],
            points=[ZonePoint(x=float(p["x"]), y=float(p["y"])) for p in pts_raw],
            enabled=bool(row["enabled"]),
            severity=sev if sev in {"high", "medium", "low"} else "high",
            created_at=row["created_at"],
        )
