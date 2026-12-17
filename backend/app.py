import logging

from pathlib import Path
from datetime import datetime, timezone

from flask import (
    Flask,
    jsonify,
    send_from_directory,
    request
)

from flask_cors import CORS
from werkzeug.exceptions import HTTPException

from backend.config import (
    HOST,
    PORT,
    DATABASE_PATH,
    FRONTEND_DIR,
    TOPOLOGY_PATH,
    ANOMALY_MODEL,
    BLOCKAGE_MODEL
)

from backend.database import Database

from backend.intelligence.sensor_health import SensorHealth
from backend.intelligence.anomaly_detection import AnomalyDetector
from backend.intelligence.blockage_classifier import BlockageClassifier
from backend.intelligence.network_analysis import NetworkAnalyzer
from backend.intelligence.severity import SeverityEngine
from backend.intelligence.recovery import RecoveryEngine

from backend.routes import api
from backend.realtime import realtime


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("MATSYA")
def utc_now():
    return datetime.now(timezone.utc).isoformat()
def initialize_database(db_path=None):
    path = Path(
        db_path or DATABASE_PATH
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    database = Database(path)

    database.health_check()

    logger.info(
        "Database initialized: %s",
        path
    )

    return database
def initialize_engines(
    topology_path=None,
    anomaly_model_path=None,
    blockage_model_path=None
):
    engines = {
        "sensor_health": SensorHealth(),

        "anomaly": AnomalyDetector(
            model_path=(
                anomaly_model_path or ANOMALY_MODEL
            )
        ),

        "classifier": BlockageClassifier(
            model_path=(
                blockage_model_path or BLOCKAGE_MODEL
            )
        ),

        "network": NetworkAnalyzer(
            topology_path=(
                topology_path or TOPOLOGY_PATH
            )
        ),

        "severity": SeverityEngine(),

        "recovery": RecoveryEngine()
    }

    logger.info(
        "Sensor Reliability Engine initialized"
    )

    logger.info(
        "Anomaly Detection Engine initialized | Mode: %s",
        engines["anomaly"].get_status()["mode"]
    )

    logger.info(
        "Blockage Classification Engine initialized | Mode: %s",
        engines["classifier"].get_status()["mode"]
    )

    logger.info(
        "Drainage Network Engine initialized | Stations: %s | Segments: %s",
        engines["network"].graph.number_of_nodes(),
        engines["network"].graph.number_of_edges()
    )

    logger.info(
        "Severity Engine initialized"
    )

    logger.info(
        "Recovery Verification Engine initialized"
    )

    return engines
def create_app(
    db_path=None,
    testing=False,
    topology_path=None,
    anomaly_model_path=None,
    blockage_model_path=None
):
    app = Flask(
        __name__,
        static_folder=None
    )
    app.config.update(
        TESTING=testing,
        DEBUG=False,
        MAX_CONTENT_LENGTH=1024 * 1024,
        JSON_SORT_KEYS=False
    )

    app.json.sort_keys = False
    CORS(
        app,
        resources={
            r"/api/*": {
                "origins": [
                    "http://localhost:3000",
                    "http://127.0.0.1:3000",
                    "http://localhost:5173",
                    "http://127.0.0.1:5173",
                    "http://localhost:5500",
                    "http://127.0.0.1:5500",
                    f"http://localhost:{PORT}",
                    f"http://127.0.0.1:{PORT}"
                ],

                "methods": [
                    "GET",
                    "POST",
                    "OPTIONS"
                ],

                "allow_headers": [
                    "Content-Type"
                ]
            }
        }
    )
    database = initialize_database(
        db_path
    )
    engines = initialize_engines(
        topology_path=topology_path,
        anomaly_model_path=anomaly_model_path,
        blockage_model_path=blockage_model_path
    )
    app.extensions["matsya_db"] = database
    app.extensions["matsya_engines"] = engines
    app.register_blueprint(api)
    app.register_blueprint(realtime)
    logger.info(
        "REST API endpoints registered"
    )

    logger.info(
        "Real-time streaming endpoints registered"
    )

    frontend_directory = Path(
        FRONTEND_DIR
    ).resolve()

    @app.get("/")
    def index():
        index_file = (
            frontend_directory / "index.html"
        )

        if index_file.is_file():
            return send_from_directory(
                frontend_directory,
                "index.html"
            )

        return jsonify({
            "success": True,

            "message": (
                "MATSYA backend is operational"
            ),

            "data": {
                "project": "MATSYA NEREUS Urban",

                "description": (
                    "Intelligent Drainage Network "
                    "and Municipal Response System"
                ),

                "status": "running",
                "frontend_available": False,

                "endpoints": {
                    "health": "/api/health",
                    "dashboard": "/api/dashboard",
                    "stations": "/api/stations",
                    "telemetry": "/api/telemetry/latest",
                    "incidents": "/api/incidents",
                    "network": "/api/network",
                    "analytics": "/api/analytics",
                    "stream": "/api/stream",
                    "intelligence": "/api/intelligence/status",
                    "documentation": "/api"
                },

                "timestamp": utc_now()
            }
        })
    @app.get("/assets/<path:filename>")
    def frontend_assets(filename):
        return send_from_directory(
            frontend_directory / "assets",
            filename
        )

    @app.get("/css/<path:filename>")
    def frontend_css(filename):
        return send_from_directory(
            frontend_directory / "css",
            filename
        )

    @app.get("/js/<path:filename>")
    def frontend_javascript(filename):
        return send_from_directory(
            frontend_directory / "js",
            filename
        )

    @app.get("/images/<path:filename>")
    def frontend_images(filename):
        return send_from_directory(
            frontend_directory / "images",
            filename
        )

    @app.get("/style.css")
    def root_stylesheet():
        return send_from_directory(
            frontend_directory,
            "style.css"
        )

    @app.get("/script.js")
    def root_javascript():
        return send_from_directory(
            frontend_directory,
            "script.js"
        )

    @app.get("/app.js")
    def root_app_javascript():
        return send_from_directory(
            frontend_directory,
            "app.js"
        )

    @app.get("/favicon.ico")
    def favicon():
        return send_from_directory(
            frontend_directory,
            "favicon.ico"
        )
    @app.get("/api")
    def api_information():
        endpoints = []

        for rule in app.url_map.iter_rules():

            if not rule.rule.startswith("/api"):
                continue

            methods = sorted(
                rule.methods - {
                    "HEAD",
                    "OPTIONS"
                }
            )

            endpoints.append({
                "path": rule.rule,
                "methods": methods
            })

        endpoints.sort(
            key=lambda item: item["path"]
        )

        return jsonify({
            "success": True,
            "message": "MATSYA API information",

            "data": {
                "name": "MATSYA REST API",
                "version": "1.0.0",
                "status": "running",

                "total_endpoints": sum(
                    len(item["methods"])
                    for item in endpoints
                ),

                "supported_sources": [
                    "simulation",
                    "gateway"
                ],

                "endpoints": endpoints,

                "timestamp": utc_now()
            }
        })
    @app.after_request
    def add_response_headers(response):
        response.headers[
            "X-Content-Type-Options"
        ] = "nosniff"

        response.headers[
            "X-Frame-Options"
        ] = "DENY"

        response.headers[
            "Referrer-Policy"
        ] = "strict-origin-when-cross-origin"

        if request.path.startswith("/api"):
            response.headers.setdefault(
                "Cache-Control",
                "no-store"
            )

        return response
    @app.errorhandler(HTTPException)
    def handle_http_error(exc):
        return jsonify({
            "success": False,
            "message": exc.description,
            "data": None
        }), exc.code
    @app.errorhandler(Exception)
    def handle_unexpected_error(exc):

        if isinstance(exc, HTTPException):
            return handle_http_error(exc)

        if app.testing:
            raise exc

        logger.exception(
            "Unhandled application error"
        )

        return jsonify({
            "success": False,
            "message": "Internal server error",
            "data": None
        }), 500

    logger.info(
        "MATSYA application initialized successfully"
    )

    return app
def print_startup_information(app):
    engines = app.extensions[
        "matsya_engines"
    ]

    anomaly_status = engines[
        "anomaly"
    ].get_status()

    classifier_status = engines[
        "classifier"
    ].get_status()

    network_status = engines[
        "network"
    ].get_status()

    print()
    print("=" * 65)
    print("                  MATSYA NEREUS URBAN")
    print(" Intelligent Drainage Network & Municipal Response System")
    print("=" * 65)

    print(f" Server Address       : http://{HOST}:{PORT}")

    print(f" Database             : SQLite")

    print(
        f" Anomaly Detection    : "
        f"{anomaly_status['mode']}"
    )

    print(
        f" Blockage Classifier  : "
        f"{classifier_status['mode']}"
    )

    print(
        f" Drainage Stations    : "
        f"{network_status['total_stations']}"
    )

    print(
        f" Drainage Segments    : "
        f"{network_status['total_segments']}"
    )

    print(" Severity Engine      : Active")
    print(" Recovery Engine      : Active")
    print(" Sensor Health Engine : Active")
    print(" Real-Time Streaming  : Enabled")
    print(" MQTT Bridge          : Separate process")

    print("-" * 65)

    print(
        f" Dashboard            : http://{HOST}:{PORT}/"
    )

    print(
        f" API Information      : http://{HOST}:{PORT}/api"
    )

    print(
        f" Health Check         : http://{HOST}:{PORT}/api/health"
    )

    print(
        f" Live Stream          : http://{HOST}:{PORT}/api/stream"
    )

    print("=" * 65)
    print()
def main():
    app = create_app()

    print_startup_information(app)

    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        threaded=True,
        use_reloader=False
    )


if __name__ == "__main__":
    main()