import sqlite3

from datetime import datetime, timezone
from math import isfinite

from flask import (
    Blueprint,
    request,
    jsonify,
    current_app
)

from backend.config import VALID_SOURCES


api = Blueprint(
    "api",
    __name__,
    url_prefix="/api"
)

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def get_db():
    return current_app.extensions["matsya_db"]


def get_engines():
    return current_app.extensions["matsya_engines"]


def success(message, data=None, status=200):
    return jsonify({
        "success": True,
        "message": message,
        "data": data
    }), status


def error(message, status=400):
    return jsonify({
        "success": False,
        "message": message,
        "data": None
    }), status


def valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def get_source():
    source = request.args.get(
        "source",
        "simulation"
    )

    if source not in VALID_SOURCES:
        raise ValueError("Invalid telemetry source")

    return source


def get_payload():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        raise ValueError("A valid JSON object is required")

    return data


def normalize_timestamp(value):
    if value is None:
        return utc_now()

    try:
        timestamp = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

        if timestamp.tzinfo is None:
            raise ValueError()

        return timestamp.astimezone(
            timezone.utc
        ).isoformat()

    except (ValueError, TypeError, AttributeError):
        raise ValueError(
            "Timestamp must use timezone-aware ISO format"
        )
@api.errorhandler(ValueError)
def handle_value_error(exc):
    return error(str(exc), 400)


@api.errorhandler(KeyError)
def handle_missing_field(exc):
    return error(
        f"Missing required field: {exc.args[0]}",
        400
    )


@api.errorhandler(sqlite3.IntegrityError)
def handle_database_conflict(exc):
    current_app.logger.warning(
        "Database integrity conflict: %s",
        exc
    )

    return error(
        "Duplicate record or database constraint violation",
        409
    )
def validate_telemetry(data):
    required_fields = (
        "station_id",
        "sequence",
        "water_level_cm",
        "critical_switch",
        "battery_percent"
    )

    for field in required_fields:
        if field not in data:
            raise ValueError(
                f"Missing required field: {field}"
            )

    station_id = data["station_id"]

    if (
        not isinstance(station_id, str)
        or not station_id.strip()
    ):
        raise ValueError("Invalid station ID")

    sequence = data["sequence"]

    if (
        not isinstance(sequence, int)
        or isinstance(sequence, bool)
        or sequence < 0
        or sequence > 9223372036854775807
    ):
        raise ValueError("Invalid packet sequence")

    level = data["water_level_cm"]

    if not valid_number(level) or level < 0:
        raise ValueError("Invalid water-level measurement")

    battery = data["battery_percent"]

    if (
        not valid_number(battery)
        or not 0 <= battery <= 100
    ):
        raise ValueError("Invalid battery percentage")

    if not isinstance(data["critical_switch"], bool):
        raise ValueError(
            "Critical switch must be true or false"
        )

    rssi = data.get("rssi_dbm")

    if rssi is not None:
        if (
            not valid_number(rssi)
            or not -150 <= rssi <= 0
        ):
            raise ValueError("Invalid RSSI measurement")

    rainfall = data.get("rainfall_mm_h")

    if rainfall is not None:
        if not valid_number(rainfall) or rainfall < 0:
            raise ValueError("Invalid rainfall measurement")

    source = data.get("source", "gateway")

    if source not in VALID_SOURCES:
        raise ValueError("Invalid telemetry source")

    sensor_status = data.get("sensor_status", "OK")

    if (
        not isinstance(sensor_status, str)
        or not sensor_status.strip()
    ):
        raise ValueError("Invalid sensor status")

    return {
        "station_id": station_id.strip(),
        "sequence": sequence,
        "water_level_cm": float(level),
        "critical_switch": data["critical_switch"],
        "battery_percent": float(battery),
        "rssi_dbm": rssi,
        "rainfall_mm_h": rainfall,
        "sensor_status": sensor_status.strip().upper(),
        "source": source,
        "timestamp": normalize_timestamp(
            data.get("timestamp")
        ),
        "received_at": utc_now()
    }

def get_reliable_readings(source):
    db = get_db()
    engines = get_engines()

    readings = db.get_latest_readings(
        source=source
    )

    reliable = []

    for reading in readings:
        station_id = reading["station_id"]

        station = db.get_station(station_id)

        if station is None:
            continue

        history = db.get_telemetry_history(
            station_id,
            limit=30,
            source=source
        )

        health = engines["sensor_health"].evaluate(
            reading,
            history,
            station
        )

        if health["usable_for_analysis"]:
            reliable.append({
                **reading,
                "usable_for_analysis": True,
                "sensor_confidence": health["confidence"]
            })

    return reliable

@api.get("/health")
def health_check():
    db = get_db()

    return success(
        "MATSYA backend is operational",
        {
            "service": "MATSYA Command",
            "status": "running",
            "database": db.health_check(),
            "timestamp": utc_now()
        }
    )

@api.get("/stations")
def get_stations():
    stations = get_db().get_all_stations()

    return success(
        "Stations retrieved successfully",
        stations
    )


@api.post("/stations")
def create_station():
    db = get_db()
    data = get_payload()

    required_fields = (
        "station_id",
        "name",
        "latitude",
        "longitude"
    )

    for field in required_fields:
        if field not in data:
            return error(
                f"Missing required field: {field}"
            )

    for field in ("station_id", "name"):
        if (
            not isinstance(data[field], str)
            or not data[field].strip()
        ):
            return error(f"Invalid {field}")

        data[field] = data[field].strip()

    for field in (
        "latitude",
        "longitude",
        "capacity_cm",
        "elevation_cm",
        "warning_level_cm",
        "critical_level_cm"
    ):
        if field in data:
            if not valid_number(data[field]):
                return error(f"Invalid {field}")

    if "reporting_interval_sec" in data:
        interval = data["reporting_interval_sec"]

        if (
            not isinstance(interval, int)
            or isinstance(interval, bool)
            or interval <= 0
        ):
            return error("Invalid reporting interval")

    if "active" in data:
        if not isinstance(data["active"], bool):
            return error("Active must be a boolean")

    if db.get_station(data["station_id"]):
        return error(
            "Station already exists",
            409
        )

    station = db.create_station(data)

    return success(
        "Station registered successfully",
        station,
        201
    )


@api.get("/stations/<station_id>")
def get_station(station_id):
    station = get_db().get_station(station_id)

    if station is None:
        return error("Station not found", 404)

    return success(
        "Station retrieved successfully",
        station
    )
@api.post("/telemetry")
def ingest_telemetry():
    db = get_db()
    engines = get_engines()

    data = validate_telemetry(
        get_payload()
    )

    station_id = data["station_id"]
    source = data["source"]

    station = db.get_station(station_id)

    if station is None:
        return error("Station not registered", 404)

    if not station.get("active", True):
        return error("Station is inactive", 409)

    if db.telemetry_exists(
        station_id,
        data["sequence"],
        source
    ):
        return success(
            "Duplicate telemetry ignored",
            {
                "duplicate": True,
                "station_id": station_id,
                "sequence": data["sequence"]
            }
        )

    try:
        reading_id = db.insert_telemetry(data)

    except sqlite3.IntegrityError:
        if db.telemetry_exists(
            station_id,
            data["sequence"],
            source
        ):
            return success(
                "Duplicate telemetry ignored",
                {
                    "duplicate": True,
                    "station_id": station_id,
                    "sequence": data["sequence"]
                }
            )

        raise

    history = db.get_telemetry_history(
        station_id,
        limit=30,
        source=source
    )

    health = engines["sensor_health"].evaluate(
        data,
        history,
        station
    )

    anomaly = engines["anomaly"].detect(
        data,
        history,
        health
    )

    reliable_readings = get_reliable_readings(
        source
    )

    network = engines["network"].station_analysis(
        reliable_readings,
        station_id
    )

    classification = engines["classifier"].predict(
        data,
        history,
        health,
        network
    )

    severity = engines["severity"].calculate(
        data,
        station,
        anomaly,
        network,
        health
    )
    analysis = {
        "reading_id": reading_id,
        "station_id": station_id,
        "source": source,
        "sensor_health": health,
        "anomaly": anomaly,
        "classification": classification,
        "network": network,
        "severity": severity,
        "timestamp": utc_now()
    }

    db.save_analysis(analysis)

    latest_readings = db.get_latest_readings(
        source=source
    )

    latest = next(
        (
            item for item in latest_readings
            if item["station_id"] == station_id
        ),
        None
    )

    is_latest = (
        latest is not None
        and latest["reading_id"] == reading_id
    )

    incident = None

    if is_latest and severity["requires_alert"]:
        incident = db.upsert_active_incident(
            station_id=station_id,
            segment_id=severity.get(
                "suspected_segment"
            ),
            severity=severity,
            classification=classification,
            analysis=analysis,
            source=source
        )

    return success(
        "Telemetry processed successfully",
        {
            "reading_id": reading_id,
            "duplicate": False,
            "is_latest": is_latest,
            "telemetry": data,
            "analysis": analysis,
            "incident": incident
        },
        201
    )
@api.get("/telemetry/latest")
def latest_telemetry():
    db = get_db()
    source = get_source()

    readings = db.get_latest_readings(
        source=source
    )

    return success(
        "Latest telemetry retrieved",
        readings
    )
@api.get("/telemetry/history/<station_id>")
def telemetry_history(station_id):
    db = get_db()
    source = get_source()

    if db.get_station(station_id) is None:
        return error("Station not found", 404)

    limit = request.args.get(
        "limit",
        default=100,
        type=int
    )

    limit = max(1, min(limit, 10000))

    history = db.get_telemetry_history(
        station_id,
        limit=limit,
        source=source
    )

    return success(
        "Telemetry history retrieved",
        history
    )
@api.get("/analysis/<station_id>")
def station_intelligence(station_id):
    db = get_db()
    source = get_source()

    if db.get_station(station_id) is None:
        return error("Station not found", 404)

    analysis = db.get_latest_analysis(
        station_id,
        source=source
    )

    if analysis is None:
        return error(
            "No intelligence analysis available",
            404
        )

    return success(
        "Station intelligence retrieved",
        analysis
    )
@api.get("/network")
def network_topology():
    engine = get_engines()["network"]

    return success(
        "Drainage topology retrieved",
        engine.get_topology()
    )
@api.get("/network/analysis")
def network_analysis():
    source = get_source()

    readings = get_reliable_readings(
        source
    )

    result = get_engines()["network"].analyze(
        readings
    )

    return success(
        "Drainage network analyzed",
        result
    )
@api.get("/network/analysis/<station_id>")
def station_network_analysis(station_id):
    db = get_db()
    source = get_source()

    if db.get_station(station_id) is None:
        return error("Station not found", 404)

    readings = get_reliable_readings(
        source
    )

    result = get_engines()["network"].station_analysis(
        readings,
        station_id
    )

    return success(
        "Station network analyzed",
        result
    )
@api.get("/network/health")
def network_health():
    db = get_db()
    engines = get_engines()

    source = get_source()

    stations = db.get_all_stations()

    readings = db.get_latest_readings(
        source=source
    )

    result = engines["sensor_health"].network_health(
        stations,
        readings
    )

    return success(
        "Sensor network health retrieved",
        result
    )
@api.get("/stations/<station_id>/health")
def station_health(station_id):
    db = get_db()
    engines = get_engines()

    source = get_source()

    station = db.get_station(station_id)

    if station is None:
        return error("Station not found", 404)

    history = db.get_telemetry_history(
        station_id,
        limit=30,
        source=source
    )

    if not history:
        return success(
            "No sensor telemetry available",
            {
                "station_id": station_id,
                "status": "offline",
                "confidence": 0,
                "usable_for_analysis": False
            }
        )

    result = engines["sensor_health"].evaluate(
        history[-1],
        history,
        station
    )

    return success(
        "Sensor health retrieved",
        result
    )
@api.get("/incidents")
def get_incidents():
    db = get_db()
    source = get_source()

    status = request.args.get("status")
    severity = request.args.get("severity")

    valid_statuses = (
        "active",
        "open",
        "assigned",
        "acknowledged",
        "inspection",
        "in_progress",
        "awaiting_verification",
        "closed",
        "reopened"
    )

    if status and status not in valid_statuses:
        return error("Invalid incident status")

    if severity and severity not in (
        "low",
        "moderate",
        "high",
        "critical"
    ):
        return error("Invalid severity level")

    incidents = db.get_incidents(
        status=status,
        severity=severity,
        source=source
    )

    return success(
        "Incidents retrieved successfully",
        incidents
    )


@api.get("/incidents/<int:incident_id>")
def get_incident(incident_id):
    incident = get_db().get_incident(
        incident_id
    )

    if incident is None:
        return error("Incident not found", 404)

    return success(
        "Incident retrieved successfully",
        incident
    )
@api.get("/incidents/<int:incident_id>/timeline")
def incident_timeline(incident_id):
    db = get_db()

    if db.get_incident(incident_id) is None:
        return error("Incident not found", 404)

    timeline = db.get_incident_timeline(
        incident_id
    )

    return success(
        "Incident timeline retrieved",
        timeline
    )
@api.get("/workers")
def get_workers():
    workers = get_db().get_workers()

    return success(
        "Municipal workers retrieved",
        workers
    )


@api.post("/workers")
def create_worker():
    db = get_db()
    data = get_payload()

    name = data.get("name")

    if (
        not isinstance(name, str)
        or not name.strip()
    ):
        return error("Worker name is required")

    ward = data.get("ward", "Unassigned")

    if not isinstance(ward, str):
        return error("Invalid ward")

    worker = db.create_worker({
        "name": name.strip(),
        "ward": ward.strip()
    })

    return success(
        "Municipal worker registered",
        worker,
        201
    )
@api.post("/incidents/<int:incident_id>/assign")
def assign_worker(incident_id):
    db = get_db()
    data = get_payload()

    worker_id = data.get("worker_id")
    notes = data.get("notes")

    if (
        not isinstance(worker_id, int)
        or isinstance(worker_id, bool)
        or worker_id <= 0
    ):
        return error("Valid worker ID required")

    if notes is not None:
        if not isinstance(notes, str):
            return error("Invalid assignment notes")

    if db.get_incident(incident_id) is None:
        return error("Incident not found", 404)

    if db.get_worker(worker_id) is None:
        return error("Worker not found", 404)

    try:
        incident = db.assign_worker(
            incident_id,
            worker_id,
            notes
        )

    except ValueError as exc:
        return error(str(exc), 409)

    return success(
        "Worker assigned successfully",
        incident
    )
@api.post("/incidents/<int:incident_id>/progress")
def update_progress(incident_id):
    db = get_db()
    data = get_payload()

    status = data.get("status")
    notes = data.get("notes")

    allowed_statuses = (
        "acknowledged",
        "inspection",
        "in_progress",
        "awaiting_verification"
    )

    if status not in allowed_statuses:
        return error("Invalid progress status")

    if notes is not None:
        if not isinstance(notes, str):
            return error("Invalid progress notes")

    if status == "awaiting_verification":
        if not notes or not notes.strip():
            return error(
                "Maintenance completion notes are required"
            )

    if db.get_incident(incident_id) is None:
        return error("Incident not found", 404)

    try:
        incident = db.update_incident_status(
            incident_id,
            status,
            notes
        )

    except ValueError as exc:
        return error(str(exc), 409)

    return success(
        "Incident progress updated",
        incident
    )
@api.post("/incidents/<int:incident_id>/verify")
def verify_recovery(incident_id):
    db = get_db()
    engines = get_engines()

    incident = db.get_incident(
        incident_id
    )

    if incident is None:
        return error("Incident not found", 404)

    if incident["status"] != "awaiting_verification":
        return error(
            "Incident is not awaiting verification",
            409
        )
    result = engines["recovery"].evaluate(
        incident,
        db
    )

    verification_id = db.save_verification(
        incident_id,
        result
    )

    outcome = result["outcome"]

    if outcome == "verified":
        incident = db.update_incident_status(
            incident_id,
            "closed",
            result["reason"]
        )

        message = (
            "Sensor-supported recovery verified. "
            "Incident closed."
        )

    elif outcome == "failed":
        incident = db.update_incident_status(
            incident_id,
            "reopened",
            result["reason"]
        )

        message = (
            "Recovery verification failed. "
            "Incident reopened."
        )

    else:
        incident = db.get_incident(
            incident_id
        )

        message = (
            "Recovery verification pending. "
            "Continue monitoring."
        )

    return success(
        message,
        {
            "verification_id": verification_id,
            "verification": result,
            "incident": incident
        }
    )
@api.get("/incidents/<int:incident_id>/verifications")
def verification_history(incident_id):
    db = get_db()

    if db.get_incident(incident_id) is None:
        return error("Incident not found", 404)

    verifications = db.get_verifications(
        incident_id
    )

    return success(
        "Recovery verification history retrieved",
        verifications
    )
@api.get("/dashboard")
def dashboard():
    db = get_db()
    engines = get_engines()

    source = get_source()

    stations = db.get_all_stations()

    readings = db.get_latest_readings(
        source=source
    )

    active_incidents = db.get_active_incidents(
        source=source
    )

    sensor_health = engines["sensor_health"].network_health(
        stations,
        readings
    )

    reliable_readings = get_reliable_readings(
        source
    )

    network = engines["network"].analyze(
        reliable_readings
    )

    return success(
        "Municipal dashboard retrieved",
        {
            "statistics": db.get_dashboard_stats(
                source=source
            ),
            "stations": stations,
            "latest_readings": readings,
            "active_incidents": active_incidents,
            "sensor_health": sensor_health,
            "network": network,
            "source": source,
            "timestamp": utc_now()
        }
    )
@api.get("/analytics")
def analytics():
    db = get_db()
    source = get_source()

    return success(
        "Municipal analytics retrieved",
        {
            "incident_statistics": (
                db.get_incident_statistics(
                    source=source
                )
            ),

            "recurring_blockages": (
                db.get_recurring_blockages(
                    source=source
                )
            ),

            "response_metrics": (
                db.get_response_metrics(
                    source=source
                )
            ),

            "verification_metrics": (
                db.get_verification_metrics(
                    source=source
                )
            ),

            "source": source,
            "timestamp": utc_now()
        }
    )

@api.get("/analytics/blockages")
def recurring_blockages():
    source = get_source()

    result = get_db().get_recurring_blockages(
        source=source
    )

    return success(
        "Recurring blockage locations retrieved",
        result
    )
@api.get("/analytics/response")
def response_metrics():
    source = get_source()

    result = get_db().get_response_metrics(
        source=source
    )

    return success(
        "Municipal response metrics retrieved",
        result
    )
@api.get("/analytics/recovery")
def recovery_metrics():
    source = get_source()

    result = get_db().get_verification_metrics(
        source=source
    )

    return success(
        "Recovery performance retrieved",
        result
    )

@api.get("/models/status")
def model_status():
    engines = get_engines()

    return success(
        "Machine learning model status retrieved",
        {
            "anomaly_detection": (
                engines["anomaly"].get_status()
            ),

            "blockage_classification": (
                engines["classifier"].get_status()
            ),

            "timestamp": utc_now()
        }
    )
@api.get("/intelligence/status")
def intelligence_status():
    engines = get_engines()

    return success(
        "Intelligence engine status retrieved",
        {
            "sensor_health": {
                "engine": "Sensor Reliability Engine",
                "status": "active"
            },

            "anomaly_detection": (
                engines["anomaly"].get_status()
            ),

            "blockage_classification": (
                engines["classifier"].get_status()
            ),

            "network_analysis": (
                engines["network"].get_status()
            ),

            "severity": (
                engines["severity"].get_status()
            ),

            "recovery": (
                engines["recovery"].get_status()
            ),

            "timestamp": utc_now()
        }
    )