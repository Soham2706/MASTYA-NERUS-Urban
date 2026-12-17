import json
import time
import logging

from datetime import datetime, timezone

from flask import (
    Blueprint,
    Response,
    request,
    jsonify,
    current_app,
    stream_with_context
)

from backend.config import (
    SSE_INTERVAL,
    VALID_SOURCES
)

from backend.routes import get_reliable_readings


logger = logging.getLogger(__name__)


realtime = Blueprint(
    "realtime",
    __name__,
    url_prefix="/api"
)
def utc_now():
    return datetime.now(timezone.utc).isoformat()


def format_event(data, event=None):
    payload = json.dumps(
        data,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":")
    )

    if event:
        return f"event: {event}\ndata: {payload}\n\n"

    return f"data: {payload}\n\n"
def build_snapshot(db, engines, source):
    stations = db.get_all_stations()

    readings = db.get_latest_readings(
        source=source
    )

    incidents = db.get_active_incidents(
        source=source
    )

    statistics = db.get_dashboard_stats(
        source=source
    )

    sensor_health = engines[
        "sensor_health"
    ].network_health(
        stations,
        readings
    )

    reliable_readings = get_reliable_readings(
        source
    )

    network = engines["network"].analyze(
        reliable_readings
    )

    return {
        "statistics": statistics,
        "stations": stations,
        "latest_readings": readings,
        "active_incidents": incidents,
        "sensor_health": sensor_health,
        "network": network,
        "source": source,
        "timestamp": utc_now()
    }

@realtime.get("/stream")
def stream():
    source = request.args.get(
        "source",
        "simulation"
    )

    if source not in VALID_SOURCES:
        return jsonify({
            "success": False,
            "message": "Invalid telemetry source",
            "data": None
        }), 400

    db = current_app.extensions["matsya_db"]

    engines = current_app.extensions[
        "matsya_engines"
    ]

    interval = max(
        1.0,
        float(SSE_INTERVAL)
    )

    @stream_with_context
    def generate():
        consecutive_errors = 0

        logger.info(
            "Dashboard stream connected | Source: %s",
            source
        )

        try:

            yield "retry: 3000\n\n"

            yield format_event(
                {
                    "status": "connected",
                    "source": source,
                    "timestamp": utc_now()
                },
                event="connected"
            )

            while True:

                try:

                    snapshot = build_snapshot(
                        db,
                        engines,
                        source
                    )

                    yield format_event(snapshot)

                    consecutive_errors = 0

                    time.sleep(interval)

                except GeneratorExit:
                    raise

                except Exception:
                    consecutive_errors += 1

                    logger.exception(
                        "Dashboard stream error | Source: %s",
                        source
                    )

                    yield format_event(
                        {
                            "status": "degraded",
                            "message": (
                                "Dashboard data temporarily unavailable"
                            ),
                            "source": source,
                            "timestamp": utc_now()
                        },
                        event="stream_error"
                    )

                    if consecutive_errors >= 5:
                        logger.warning(
                            "Closing stream after repeated errors"
                        )

                        break

                    retry_delay = min(
                        interval * (2 ** consecutive_errors),
                        30
                    )

                    time.sleep(retry_delay)

        except GeneratorExit:
            return

        finally:
            logger.info(
                "Dashboard stream disconnected | Source: %s",
                source
            )

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no"
        }
    )
@realtime.get("/stream/snapshot")
def stream_snapshot():
    source = request.args.get(
        "source",
        "simulation"
    )

    if source not in VALID_SOURCES:
        return jsonify({
            "success": False,
            "message": "Invalid telemetry source",
            "data": None
        }), 400

    db = current_app.extensions["matsya_db"]

    engines = current_app.extensions[
        "matsya_engines"
    ]

    snapshot = build_snapshot(
        db,
        engines,
        source
    )

    return jsonify({
        "success": True,
        "message": "Dashboard snapshot retrieved",
        "data": snapshot
    })
@realtime.get("/stream/status")
def stream_status():
    return jsonify({
        "success": True,
        "message": "Real-time streaming service available",

        "data": {
            "service": "MATSYA Real-Time Dashboard",
            "protocol": "Server-Sent Events",
            "status": "available",

            "update_interval_seconds": max(
                1.0,
                float(SSE_INTERVAL)
            ),

            "reconnection_interval_ms": 3000,

            "supported_sources": list(
                VALID_SOURCES
            ),

            "endpoints": {
                "stream": "/api/stream",
                "snapshot": "/api/stream/snapshot",
                "status": "/api/stream/status"
            },

            "timestamp": utc_now()
        }
    })