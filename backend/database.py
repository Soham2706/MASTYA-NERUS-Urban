import json
import sqlite3

from contextlib import contextmanager
from datetime import datetime, timezone

from backend.config import (
    DATABASE_PATH,
    DEFAULT_CAPACITY_CM,
    REPORTING_INTERVAL,
    WARNING_RATIO,
    CRITICAL_RATIO,
    INCIDENT_TRANSITIONS
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class Database:

    def __init__(self, db_path=None):
        self.db_path = str(db_path or DATABASE_PATH)
        self.initialize()

    @contextmanager
    def connect(self, write=False):
        conn = sqlite3.connect(
            self.db_path,
            timeout=30
        )

        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")

        try:
            if write:
                conn.execute("BEGIN IMMEDIATE")

            yield conn

            if write:
                conn.commit()

        except Exception:
            conn.rollback()
            raise

        finally:
            conn.close()

    def initialize(self):
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")

            conn.executescript("""
                CREATE TABLE IF NOT EXISTS stations (
                    station_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    capacity_cm REAL NOT NULL,
                    ward TEXT,
                    elevation_cm REAL DEFAULT 0,
                    warning_level_cm REAL NOT NULL,
                    critical_level_cm REAL NOT NULL,
                    reporting_interval_sec INTEGER DEFAULT 10,
                    active INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS telemetry (
                    reading_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    station_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    water_level_cm REAL NOT NULL,
                    critical_switch INTEGER NOT NULL,
                    battery_percent REAL NOT NULL,
                    rssi_dbm REAL,
                    rainfall_mm_h REAL,
                    sensor_status TEXT DEFAULT 'OK',
                    timestamp TEXT NOT NULL,
                    received_at TEXT NOT NULL,

                    FOREIGN KEY (station_id)
                        REFERENCES stations(station_id),

                    UNIQUE (station_id, sequence, source),

                    CHECK (source IN ('gateway', 'simulation')),
                    CHECK (water_level_cm >= 0),
                    CHECK (battery_percent BETWEEN 0 AND 100)
                );

                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reading_id INTEGER UNIQUE NOT NULL,
                    station_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    sensor_health TEXT NOT NULL,
                    anomaly TEXT NOT NULL,
                    classification TEXT NOT NULL,
                    network TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    timestamp TEXT NOT NULL,

                    FOREIGN KEY (reading_id)
                        REFERENCES telemetry(reading_id),

                    FOREIGN KEY (station_id)
                        REFERENCES stations(station_id)
                );

                CREATE TABLE IF NOT EXISTS workers (
                    worker_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    ward TEXT,
                    available INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    station_id TEXT NOT NULL,
                    segment_id TEXT,
                    worker_id INTEGER,
                    source TEXT NOT NULL,
                    status TEXT DEFAULT 'open',
                    severity TEXT NOT NULL,
                    severity_score REAL NOT NULL,
                    classification TEXT NOT NULL,
                    analysis TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    assigned_at TEXT,
                    acknowledged_at TEXT,
                    work_started_at TEXT,
                    completion_reported_at TEXT,
                    closed_at TEXT,
                    reopen_count INTEGER DEFAULT 0,

                    FOREIGN KEY (station_id)
                        REFERENCES stations(station_id),

                    FOREIGN KEY (worker_id)
                        REFERENCES workers(worker_id)
                );

                CREATE TABLE IF NOT EXISTS incident_timeline (
                    timeline_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    incident_id INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    notes TEXT,
                    timestamp TEXT NOT NULL,

                    FOREIGN KEY (incident_id)
                        REFERENCES incidents(incident_id)
                );

                CREATE TABLE IF NOT EXISTS verifications (
                    verification_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    incident_id INTEGER NOT NULL,
                    outcome TEXT NOT NULL,
                    result TEXT NOT NULL,
                    timestamp TEXT NOT NULL,

                    FOREIGN KEY (incident_id)
                        REFERENCES incidents(incident_id)
                );

                CREATE INDEX IF NOT EXISTS idx_telemetry_station
                ON telemetry(station_id, source, timestamp);

                CREATE INDEX IF NOT EXISTS idx_telemetry_received
                ON telemetry(station_id, source, received_at);

                CREATE INDEX IF NOT EXISTS idx_analyses_station
                ON analyses(station_id, source, timestamp);

                CREATE INDEX IF NOT EXISTS idx_incidents_status
                ON incidents(source, status);

                CREATE INDEX IF NOT EXISTS idx_timeline_incident
                ON incident_timeline(incident_id, timestamp);

                CREATE UNIQUE INDEX IF NOT EXISTS idx_active_incident
                ON incidents(
                    station_id,
                    source,
                    COALESCE(segment_id, '')
                )
                WHERE status != 'closed';

                CREATE UNIQUE INDEX IF NOT EXISTS idx_active_worker
                ON incidents(worker_id)
                WHERE worker_id IS NOT NULL
                AND status IN (
                    'assigned',
                    'acknowledged',
                    'inspection',
                    'in_progress',
                    'awaiting_verification'
                );
            """)

            conn.commit()
    @staticmethod
    def serialize(data):
        return json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False
        )

    @staticmethod
    def decode_row(row, json_fields=()):
        if row is None:
            return None

        result = dict(row)

        for field in json_fields:
            if result.get(field) is not None:
                result[field] = json.loads(result[field])

        for field in ("critical_switch", "active", "available"):
            if field in result:
                result[field] = bool(result[field])

        return result

    def health_check(self):
        with self.connect() as conn:
            conn.execute("SELECT 1").fetchone()

        return {
            "status": "healthy",
            "database": "SQLite",
            "timestamp": utc_now()
        }
    def create_station(self, data):
        capacity = float(
            data.get("capacity_cm", DEFAULT_CAPACITY_CM)
        )

        warning = float(
            data.get(
                "warning_level_cm",
                capacity * WARNING_RATIO
            )
        )

        critical = float(
            data.get(
                "critical_level_cm",
                capacity * CRITICAL_RATIO
            )
        )

        interval = int(
            data.get(
                "reporting_interval_sec",
                REPORTING_INTERVAL
            )
        )

        latitude = float(data["latitude"])
        longitude = float(data["longitude"])

        if not 0 < warning < critical <= capacity:
            raise ValueError("Invalid station thresholds")

        if interval <= 0:
            raise ValueError("Invalid reporting interval")

        if not -90 <= latitude <= 90:
            raise ValueError("Invalid latitude")

        if not -180 <= longitude <= 180:
            raise ValueError("Invalid longitude")

        with self.connect(write=True) as conn:
            conn.execute("""
                INSERT INTO stations (
                    station_id,
                    name,
                    latitude,
                    longitude,
                    capacity_cm,
                    ward,
                    elevation_cm,
                    warning_level_cm,
                    critical_level_cm,
                    reporting_interval_sec,
                    active,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                data["station_id"],
                data["name"],
                latitude,
                longitude,
                capacity,
                data.get("ward", "Unassigned"),
                data.get("elevation_cm", 0),
                warning,
                critical,
                interval,
                int(data.get("active", True)),
                utc_now()
            ))

        return self.get_station(data["station_id"])

    def get_station(self, station_id):
        with self.connect() as conn:
            row = conn.execute("""
                SELECT *
                FROM stations
                WHERE station_id = ?
            """, (station_id,)).fetchone()

        return self.decode_row(row)

    def get_all_stations(self):
        with self.connect() as conn:
            rows = conn.execute("""
                SELECT *
                FROM stations
                ORDER BY station_id
            """).fetchall()

        return [
            self.decode_row(row)
            for row in rows
        ]
    def telemetry_exists(self, station_id, sequence, source):
        with self.connect() as conn:
            row = conn.execute("""
                SELECT reading_id
                FROM telemetry
                WHERE station_id = ?
                AND sequence = ?
                AND source = ?
            """, (
                station_id,
                sequence,
                source
            )).fetchone()

        return row is not None

    def insert_telemetry(self, data):
        with self.connect(write=True) as conn:
            cursor = conn.execute("""
                INSERT INTO telemetry (
                    station_id,
                    sequence,
                    source,
                    water_level_cm,
                    critical_switch,
                    battery_percent,
                    rssi_dbm,
                    rainfall_mm_h,
                    sensor_status,
                    timestamp,
                    received_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                data["station_id"],
                data["sequence"],
                data["source"],
                data["water_level_cm"],
                int(data["critical_switch"]),
                data["battery_percent"],
                data.get("rssi_dbm"),
                data.get("rainfall_mm_h"),
                data.get("sensor_status", "OK"),
                data.get("timestamp", utc_now()),
                data.get("received_at", utc_now())
            ))

            return cursor.lastrowid

    def get_telemetry_history(
        self,
        station_id,
        limit=100,
        source="simulation"
    ):
        limit = max(1, min(int(limit), 10000))

        with self.connect() as conn:
            rows = conn.execute("""
                SELECT *
                FROM (
                    SELECT *
                    FROM telemetry
                    WHERE station_id = ?
                    AND source = ?
                    ORDER BY timestamp DESC, reading_id DESC
                    LIMIT ?
                )
                ORDER BY timestamp ASC, reading_id ASC
            """, (
                station_id,
                source,
                limit
            )).fetchall()

        return [
            self.decode_row(row)
            for row in rows
        ]

    def get_latest_readings(self, source="simulation"):
        with self.connect() as conn:
            rows = conn.execute("""
                SELECT
                    t.*,
                    s.name,
                    s.latitude,
                    s.longitude,
                    s.capacity_cm,
                    s.ward,
                    s.elevation_cm,
                    s.warning_level_cm,
                    s.critical_level_cm,
                    s.reporting_interval_sec

                FROM telemetry AS t

                JOIN stations AS s
                    ON t.station_id = s.station_id

                WHERE t.source = ?
                AND s.active = 1

                AND t.reading_id = (
                    SELECT t2.reading_id
                    FROM telemetry AS t2
                    WHERE t2.station_id = t.station_id
                    AND t2.source = t.source
                    ORDER BY
                        t2.timestamp DESC,
                        t2.reading_id DESC
                    LIMIT 1
                )

                ORDER BY t.station_id
            """, (source,)).fetchall()

        return [
            self.decode_row(row)
            for row in rows
        ]

    def get_readings_between(
        self,
        station_id,
        start_time,
        end_time,
        source="simulation"
    ):
        with self.connect() as conn:
            rows = conn.execute("""
                SELECT *
                FROM telemetry
                WHERE station_id = ?
                AND source = ?
                AND received_at >= ?
                AND received_at <= ?
                ORDER BY timestamp ASC, reading_id ASC
            """, (
                station_id,
                source,
                start_time,
                end_time
            )).fetchall()

        return [
            self.decode_row(row)
            for row in rows
        ]
    def save_analysis(self, data):
        with self.connect(write=True) as conn:
            cursor = conn.execute("""
                INSERT INTO analyses (
                    reading_id,
                    station_id,
                    source,
                    sensor_health,
                    anomaly,
                    classification,
                    network,
                    severity,
                    timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                data["reading_id"],
                data["station_id"],
                data["source"],
                self.serialize(data["sensor_health"]),
                self.serialize(data["anomaly"]),
                self.serialize(data["classification"]),
                self.serialize(data["network"]),
                self.serialize(data["severity"]),
                data.get("timestamp", utc_now())
            ))

            return cursor.lastrowid

    def get_latest_analysis(
        self,
        station_id,
        source="simulation"
    ):
        with self.connect() as conn:
            row = conn.execute("""
                SELECT a.*
                FROM analyses AS a

                JOIN telemetry AS t
                    ON a.reading_id = t.reading_id

                WHERE a.station_id = ?
                AND a.source = ?

                ORDER BY
                    t.timestamp DESC,
                    t.reading_id DESC

                LIMIT 1
            """, (
                station_id,
                source
            )).fetchone()

        return self.decode_row(
            row,
            (
                "sensor_health",
                "anomaly",
                "classification",
                "network",
                "severity"
            )
        )
    def create_worker(self, data):
        with self.connect(write=True) as conn:
            cursor = conn.execute("""
                INSERT INTO workers (
                    name,
                    ward,
                    available,
                    created_at
                )
                VALUES (?, ?, ?, ?)
            """, (
                data["name"],
                data.get("ward", "Unassigned"),
                1,
                utc_now()
            ))

            worker_id = cursor.lastrowid

        return self.get_worker(worker_id)

    def get_worker(self, worker_id):
        with self.connect() as conn:
            row = conn.execute("""
                SELECT *
                FROM workers
                WHERE worker_id = ?
            """, (worker_id,)).fetchone()

        return self.decode_row(row)

    def get_workers(self):
        with self.connect() as conn:
            rows = conn.execute("""
                SELECT *
                FROM workers
                ORDER BY available DESC, name ASC
            """).fetchall()

        return [
            self.decode_row(row)
            for row in rows
        ]
    def add_timeline(
        self,
        conn,
        incident_id,
        status,
        notes=None
    ):
        conn.execute("""
            INSERT INTO incident_timeline (
                incident_id,
                status,
                notes,
                timestamp
            )
            VALUES (?, ?, ?, ?)
        """, (
            incident_id,
            status,
            notes,
            utc_now()
        ))

    def get_incident_timeline(self, incident_id):
        with self.connect() as conn:
            rows = conn.execute("""
                SELECT *
                FROM incident_timeline
                WHERE incident_id = ?
                ORDER BY timeline_id ASC
            """, (incident_id,)).fetchall()

        return [dict(row) for row in rows]
    def upsert_active_incident(
        self,
        station_id,
        segment_id,
        severity,
        classification,
        analysis,
        source="simulation"
    ):
        now = utc_now()

        with self.connect(write=True) as conn:
            existing = conn.execute("""
                SELECT incident_id
                FROM incidents
                WHERE station_id = ?
                AND source = ?
                AND COALESCE(segment_id, '') = COALESCE(?, '')
                AND status != 'closed'
                LIMIT 1
            """, (
                station_id,
                source,
                segment_id
            )).fetchone()

            if existing:
                incident_id = existing["incident_id"]

                conn.execute("""
                    UPDATE incidents
                    SET severity = ?,
                        severity_score = ?,
                        classification = ?,
                        analysis = ?,
                        updated_at = ?
                    WHERE incident_id = ?
                """, (
                    severity["level"],
                    severity["score"],
                    self.serialize(classification),
                    self.serialize(analysis),
                    now,
                    incident_id
                ))

            else:
                cursor = conn.execute("""
                    INSERT INTO incidents (
                        station_id,
                        segment_id,
                        source,
                        status,
                        severity,
                        severity_score,
                        classification,
                        analysis,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    station_id,
                    segment_id,
                    source,
                    "open",
                    severity["level"],
                    severity["score"],
                    self.serialize(classification),
                    self.serialize(analysis),
                    now,
                    now
                ))

                incident_id = cursor.lastrowid

                self.add_timeline(
                    conn,
                    incident_id,
                    "open",
                    "Incident detected by MATSYA"
                )

        return self.get_incident(incident_id)

    def get_incident(self, incident_id):
        with self.connect() as conn:
            row = conn.execute("""
                SELECT
                    i.*,
                    s.name AS station_name,
                    s.ward,
                    s.latitude,
                    s.longitude,
                    w.name AS worker_name

                FROM incidents AS i

                JOIN stations AS s
                    ON i.station_id = s.station_id

                LEFT JOIN workers AS w
                    ON i.worker_id = w.worker_id

                WHERE i.incident_id = ?
            """, (incident_id,)).fetchone()

        return self.decode_row(
            row,
            ("classification", "analysis")
        )

    def get_incidents(
        self,
        status=None,
        severity=None,
        source="simulation"
    ):
        query = """
            SELECT
                i.*,
                s.name AS station_name,
                s.ward,
                s.latitude,
                s.longitude,
                w.name AS worker_name

            FROM incidents AS i

            JOIN stations AS s
                ON i.station_id = s.station_id

            LEFT JOIN workers AS w
                ON i.worker_id = w.worker_id

            WHERE i.source = ?
        """

        params = [source]

        if status:
            if status == "active":
                query += " AND i.status != 'closed'"
            else:
                query += " AND i.status = ?"
                params.append(status)

        if severity:
            query += " AND i.severity = ?"
            params.append(severity)

        query += """
            ORDER BY
                i.severity_score DESC,
                i.updated_at DESC
        """

        with self.connect() as conn:
            rows = conn.execute(
                query,
                params
            ).fetchall()

        return [
            self.decode_row(
                row,
                ("classification", "analysis")
            )
            for row in rows
        ]

    def get_active_incidents(self, source="simulation"):
        return self.get_incidents(
            status="active",
            source=source
        )
    def assign_worker(
        self,
        incident_id,
        worker_id,
        notes=None
    ):
        now = utc_now()

        with self.connect(write=True) as conn:
            incident = conn.execute("""
                SELECT *
                FROM incidents
                WHERE incident_id = ?
            """, (incident_id,)).fetchone()

            worker = conn.execute("""
                SELECT *
                FROM workers
                WHERE worker_id = ?
            """, (worker_id,)).fetchone()

            if incident is None:
                raise ValueError("Incident not found")

            if worker is None:
                raise ValueError("Worker not found")

            if incident["status"] not in ("open", "reopened"):
                raise ValueError(
                    "Incident cannot be assigned in its current state"
                )

            if not worker["available"]:
                raise ValueError("Worker is unavailable")

            conn.execute("""
                UPDATE incidents
                SET worker_id = ?,
                    status = 'assigned',
                    assigned_at = ?,
                    acknowledged_at = NULL,
                    work_started_at = NULL,
                    completion_reported_at = NULL,
                    closed_at = NULL,
                    updated_at = ?
                WHERE incident_id = ?
            """, (
                worker_id,
                now,
                now,
                incident_id
            ))

            conn.execute("""
                UPDATE workers
                SET available = 0
                WHERE worker_id = ?
            """, (worker_id,))

            self.add_timeline(
                conn,
                incident_id,
                "assigned",
                notes or f"Assigned to {worker['name']}"
            )

        return self.get_incident(incident_id)
    def update_incident_status(
        self,
        incident_id,
        status,
        notes=None
    ):
        now = utc_now()

        with self.connect(write=True) as conn:
            incident = conn.execute("""
                SELECT *
                FROM incidents
                WHERE incident_id = ?
            """, (incident_id,)).fetchone()

            if incident is None:
                raise ValueError("Incident not found")

            current_status = incident["status"]

            if status == current_status:
                return self.decode_row(
                    incident,
                    ("classification", "analysis")
                )

            allowed = INCIDENT_TRANSITIONS.get(
                current_status,
                ()
            )

            if status not in allowed:
                raise ValueError(
                    f"Invalid transition: "
                    f"{current_status} -> {status}"
                )

            if status == "assigned":
                raise ValueError(
                    "Use assign_worker to assign an incident"
                )

            if status in ("closed", "reopened"):
                verification = conn.execute("""
                    SELECT outcome, timestamp
                    FROM verifications
                    WHERE incident_id = ?
                    ORDER BY verification_id DESC
                    LIMIT 1
                """, (incident_id,)).fetchone()

                expected = (
                    "verified"
                    if status == "closed"
                    else "failed"
                )

                completed = incident["completion_reported_at"]

                if (
                    verification is None
                    or verification["outcome"] != expected
                    or completed is None
                    or verification["timestamp"] < completed
                ):
                    raise ValueError(
                        "Valid recovery verification required"
                    )

            fields = {
                "status": status,
                "updated_at": now
            }

            if status == "acknowledged":
                fields["acknowledged_at"] = now

            elif status == "in_progress":
                fields["work_started_at"] = now

            elif status == "awaiting_verification":
                if not notes or not notes.strip():
                    raise ValueError(
                        "Maintenance completion notes required"
                    )

                fields["completion_reported_at"] = now

            elif status == "closed":
                fields["closed_at"] = now

            elif status == "reopened":
                fields["reopen_count"] = (
                    incident["reopen_count"] + 1
                )

                fields["worker_id"] = None

            assignments = ", ".join(
                f"{key} = ?"
                for key in fields
            )

            values = list(fields.values())
            values.append(incident_id)

            conn.execute(
                f"""
                UPDATE incidents
                SET {assignments}
                WHERE incident_id = ?
                """,
                values
            )

            if status in ("closed", "reopened"):
                if incident["worker_id"] is not None:
                    conn.execute("""
                        UPDATE workers
                        SET available = 1
                        WHERE worker_id = ?
                    """, (incident["worker_id"],))

            self.add_timeline(
                conn,
                incident_id,
                status,
                notes
            )

        return self.get_incident(incident_id)
    def save_verification(self, incident_id, result):
        outcome = result.get("outcome", "pending")

        if outcome not in ("pending", "verified", "failed"):
            raise ValueError("Invalid verification outcome")

        with self.connect(write=True) as conn:
            incident = conn.execute("""
                SELECT status
                FROM incidents
                WHERE incident_id = ?
            """, (incident_id,)).fetchone()

            if incident is None:
                raise ValueError("Incident not found")

            if incident["status"] != "awaiting_verification":
                raise ValueError(
                    "Incident is not awaiting verification"
                )

            cursor = conn.execute("""
                INSERT INTO verifications (
                    incident_id,
                    outcome,
                    result,
                    timestamp
                )
                VALUES (?, ?, ?, ?)
            """, (
                incident_id,
                outcome,
                self.serialize(result),
                utc_now()
            ))

            self.add_timeline(
                conn,
                incident_id,
                f"verification_{outcome}",
                result.get("reason")
            )

            return cursor.lastrowid

    def get_verifications(self, incident_id):
        with self.connect() as conn:
            rows = conn.execute("""
                SELECT *
                FROM verifications
                WHERE incident_id = ?
                ORDER BY verification_id DESC
            """, (incident_id,)).fetchall()

        return [
            self.decode_row(row, ("result",))
            for row in rows
        ]
    def get_dashboard_stats(self, source="simulation"):
        with self.connect() as conn:
            stations = conn.execute("""
                SELECT COUNT(*) AS total
                FROM stations
                WHERE active = 1
            """).fetchone()["total"]

            telemetry = conn.execute("""
                SELECT COUNT(*) AS total
                FROM telemetry
                WHERE source = ?
            """, (source,)).fetchone()["total"]

            incidents = conn.execute("""
                SELECT
                    COUNT(*) AS total,

                    COALESCE(SUM(
                        CASE WHEN status != 'closed'
                        THEN 1 ELSE 0 END
                    ), 0) AS active,

                    COALESCE(SUM(
                        CASE WHEN status = 'closed'
                        THEN 1 ELSE 0 END
                    ), 0) AS closed,

                    COALESCE(SUM(
                        CASE WHEN severity = 'critical'
                        AND status != 'closed'
                        THEN 1 ELSE 0 END
                    ), 0) AS critical,

                    COALESCE(SUM(
                        CASE WHEN severity = 'high'
                        AND status != 'closed'
                        THEN 1 ELSE 0 END
                    ), 0) AS high,

                    COALESCE(SUM(
                        CASE WHEN status = 'awaiting_verification'
                        THEN 1 ELSE 0 END
                    ), 0) AS awaiting_verification

                FROM incidents
                WHERE source = ?
            """, (source,)).fetchone()

            workers = conn.execute("""
                SELECT
                    COUNT(*) AS total,
                    COALESCE(SUM(available), 0) AS available
                FROM workers
            """).fetchone()

        return {
            "total_stations": stations,
            "total_telemetry": telemetry,
            "total_incidents": incidents["total"],
            "active_incidents": incidents["active"],
            "closed_incidents": incidents["closed"],
            "critical_incidents": incidents["critical"],
            "high_incidents": incidents["high"],
            "awaiting_verification": incidents[
                "awaiting_verification"
            ],
            "total_workers": workers["total"],
            "available_workers": workers["available"],
            "source": source,
            "timestamp": utc_now()
        }
    def get_incident_statistics(self, source="simulation"):
        with self.connect() as conn:
            status_rows = conn.execute("""
                SELECT status, COUNT(*) AS count
                FROM incidents
                WHERE source = ?
                GROUP BY status
            """, (source,)).fetchall()

            severity_rows = conn.execute("""
                SELECT severity, COUNT(*) AS count
                FROM incidents
                WHERE source = ?
                GROUP BY severity
            """, (source,)).fetchall()

            daily_rows = conn.execute("""
                SELECT
                    DATE(created_at) AS date,
                    COUNT(*) AS count

                FROM incidents
                WHERE source = ?

                GROUP BY DATE(created_at)
                ORDER BY date ASC
            """, (source,)).fetchall()

        return {
            "by_status": {
                row["status"]: row["count"]
                for row in status_rows
            },
            "by_severity": {
                row["severity"]: row["count"]
                for row in severity_rows
            },
            "daily_incidents": [
                dict(row)
                for row in daily_rows
            ]
        }

    def get_recurring_blockages(self, source="simulation"):
        with self.connect() as conn:
            rows = conn.execute("""
                SELECT
                    station_id,
                    segment_id,
                    COUNT(*) AS incident_count,
                    SUM(reopen_count) AS total_reopens,
                    MAX(created_at) AS last_detected

                FROM incidents

                WHERE source = ?

                AND json_extract(
                    classification,
                    '$.label'
                ) IN (
                    'blockage',
                    'suspected_blockage',
                    'suspected blockage',
                    'localized_blockage'
                )

                GROUP BY station_id, segment_id

                HAVING COUNT(*) > 1
                    OR SUM(reopen_count) > 0

                ORDER BY
                    incident_count DESC,
                    total_reopens DESC
            """, (source,)).fetchall()

        return [dict(row) for row in rows]
    def get_response_metrics(self, source="simulation"):
        with self.connect() as conn:
            row = conn.execute("""
                SELECT
                    AVG(
                        CASE WHEN assigned_at IS NOT NULL
                        THEN (
                            julianday(assigned_at)
                            - julianday(created_at)
                        ) * 1440 END
                    ) AS assignment_minutes,

                    AVG(
                        CASE WHEN acknowledged_at IS NOT NULL
                        AND assigned_at IS NOT NULL
                        THEN (
                            julianday(acknowledged_at)
                            - julianday(assigned_at)
                        ) * 1440 END
                    ) AS acknowledgement_minutes,

                    AVG(
                        CASE WHEN completion_reported_at IS NOT NULL
                        AND work_started_at IS NOT NULL
                        THEN (
                            julianday(completion_reported_at)
                            - julianday(work_started_at)
                        ) * 1440 END
                    ) AS maintenance_minutes,

                    AVG(
                        CASE WHEN closed_at IS NOT NULL
                        THEN (
                            julianday(closed_at)
                            - julianday(created_at)
                        ) * 1440 END
                    ) AS resolution_minutes

                FROM incidents
                WHERE source = ?
            """, (source,)).fetchone()

        return {
            key: round(value, 2) if value is not None else None
            for key, value in dict(row).items()
        }
    def get_verification_metrics(self, source="simulation"):
        with self.connect() as conn:
            rows = conn.execute("""
                SELECT
                    v.outcome,
                    COUNT(*) AS count

                FROM verifications AS v

                JOIN incidents AS i
                    ON v.incident_id = i.incident_id

                WHERE i.source = ?
                GROUP BY v.outcome
            """, (source,)).fetchall()

            reopened = conn.execute("""
                SELECT COALESCE(
                    SUM(reopen_count), 0
                ) AS total

                FROM incidents
                WHERE source = ?
            """, (source,)).fetchone()["total"]

        outcomes = {
            "verified": 0,
            "failed": 0,
            "pending": 0
        }

        for row in rows:
            outcomes[row["outcome"]] = row["count"]

        completed = (
            outcomes["verified"] + outcomes["failed"]
        )

        success_rate = (
            outcomes["verified"] / completed * 100
            if completed > 0
            else None
        )

        return {
            "total_verifications": sum(outcomes.values()),
            "successful_verifications": outcomes["verified"],
            "failed_verifications": outcomes["failed"],
            "pending_verifications": outcomes["pending"],
            "reopened_incidents": reopened,
            "verification_success_rate": (
                round(success_rate, 2)
                if success_rate is not None
                else None
            )
        }