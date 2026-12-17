import json
from datetime import datetime, timedelta, timezone
import pytest
from backend.app import create_app
STATION_IDS = (
    "BLG-S01",
    "BLG-S02",
    "BLG-S03",
    "BLG-S04",
    "BLG-S05",
    "BLG-S06"
)

API_PREFIX = "/api"
def utc_now():
    return datetime.now(timezone.utc)


def make_station(station_id="BLG-S03"):
    return {
        "station_id": station_id,
        "name": f"Test Station {station_id}",
        "latitude": 15.8475,
        "longitude": 74.5005,
        "ward": "Test Ward",
        "capacity_cm": 150.0,
        "elevation_cm": 0.0,
        "warning_level_cm": 105.0,
        "critical_level_cm": 135.0,
        "reporting_interval_sec": 10,
        "active": True
    }


def make_telemetry(
    station_id="BLG-S03",
    sequence=1,
    level=30.0,
    rainfall=0.0,
    battery=90.0,
    rssi=-85,
    critical_switch=None,
    sensor_status="OK",
    source="simulation",
    timestamp=None
):
    timestamp = timestamp or utc_now()

    if critical_switch is None:
        critical_switch = level >= 135.0

    return {
        "station_id": station_id,
        "sequence": sequence,
        "water_level_cm": level,
        "critical_switch": critical_switch,
        "battery_percent": battery,
        "rssi_dbm": rssi,
        "rainfall_mm_h": rainfall,
        "sensor_status": sensor_status,
        "source": source,
        "timestamp": timestamp.isoformat()
    }


def assert_success(response, status_code=200):
    assert response.status_code == status_code, (
        response.get_data(as_text=True)
    )

    payload = response.get_json()

    assert isinstance(payload, dict)
    assert payload["success"] is True
    assert "message" in payload
    assert "data" in payload

    return payload["data"]


def assert_error(response, status_code=400):
    assert response.status_code == status_code, (
        response.get_data(as_text=True)
    )

    payload = response.get_json()

    assert isinstance(payload, dict)
    assert payload["success"] is False
    assert "message" in payload

    return payload


def register_station(
    client,
    station_id="BLG-S03"
):
    response = client.post(
        f"{API_PREFIX}/stations",
        json=make_station(station_id)
    )

    return assert_success(
        response,
        201
    )


def register_network(client):
    return [
        register_station(
            client,
            station_id
        )
        for station_id in STATION_IDS
    ]


def submit_telemetry(
    client,
    **kwargs
):
    response = client.post(
        f"{API_PREFIX}/telemetry",
        json=make_telemetry(**kwargs)
    )

    return assert_success(
        response,
        201
    )


def create_worker(
    client,
    name="Test Municipal Worker",
    ward="Test Ward"
):
    response = client.post(
        f"{API_PREFIX}/workers",
        json={
            "name": name,
            "ward": ward
        }
    )

    return assert_success(
        response,
        201
    )


def create_critical_incident(
    client,
    station_id="BLG-S03",
    sequence=1,
    source="simulation"
):
    result = submit_telemetry(
        client,
        station_id=station_id,
        sequence=sequence,
        level=145.0,
        critical_switch=True,
        source=source
    )

    incident = result["incident"]

    assert incident is not None

    return incident


def assign_incident(
    client,
    incident_id,
    worker_id
):
    response = client.post(
        f"{API_PREFIX}/incidents/{incident_id}/assign",
        json={
            "worker_id": worker_id,
            "notes": "Assigned for drainage inspection"
        }
    )

    return assert_success(response)


def update_progress(
    client,
    incident_id,
    status,
    notes="Test progress update"
):
    response = client.post(
        f"{API_PREFIX}/incidents/{incident_id}/progress",
        json={
            "status": status,
            "notes": notes
        }
    )

    return assert_success(response)


def prepare_verification_incident(client):
    register_station(client)

    incident = create_critical_incident(
        client
    )

    worker = create_worker(client)

    incident_id = incident["incident_id"]

    assign_incident(
        client,
        incident_id,
        worker["worker_id"]
    )

    for status in (
        "acknowledged",
        "inspection",
        "in_progress"
    ):
        update_progress(
            client,
            incident_id,
            status
        )

    update_progress(
        client,
        incident_id,
        "awaiting_verification",
        notes="Maintenance completed and field inspection reported"
    )

    return incident_id, worker["worker_id"]
@pytest.fixture
def topology_path(tmp_path):

    topology = {
        "network_id": "MATSYA-API-TEST",
        "network_name": "API Test Drainage Network",
        "is_simulated": True,

        "nodes": [
            make_station(station_id)
            for station_id in STATION_IDS
        ],

        "edges": [
            {
                "segment_id": "D01",
                "source": "BLG-S01",
                "target": "BLG-S03",
                "normal_difference_cm": 0.0,
                "threshold_cm": 30.0
            },
            {
                "segment_id": "D02",
                "source": "BLG-S02",
                "target": "BLG-S03",
                "normal_difference_cm": 0.0,
                "threshold_cm": 30.0
            },
            {
                "segment_id": "D03",
                "source": "BLG-S03",
                "target": "BLG-S04",
                "normal_difference_cm": 0.0,
                "threshold_cm": 30.0
            },
            {
                "segment_id": "D04",
                "source": "BLG-S04",
                "target": "BLG-S05",
                "normal_difference_cm": 0.0,
                "threshold_cm": 30.0
            },
            {
                "segment_id": "D05",
                "source": "BLG-S04",
                "target": "BLG-S06",
                "normal_difference_cm": 0.0,
                "threshold_cm": 30.0
            }
        ]
    }

    path = tmp_path / "drainage_network.json"

    path.write_text(
        json.dumps(topology),
        encoding="utf-8"
    )

    return path


@pytest.fixture
def app(
    tmp_path,
    topology_path
):
    application = create_app(
        db_path=tmp_path / "test_matsya.db",
        testing=True,
        topology_path=topology_path,
        anomaly_model_path=tmp_path / "anomaly.pkl",
        blockage_model_path=tmp_path / "blockage.pkl"
    )

    yield application


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def db(app):
    return app.extensions["matsya_db"]


@pytest.fixture
def registered_client(client):
    register_station(client)

    return client


@pytest.fixture
def network_client(client):
    register_network(client)

    return client
class TestApplication:

    def test_application_created(self, app):
        assert app is not None
        assert app.config["TESTING"] is True

    def test_database_extension(self, app):
        assert "matsya_db" in app.extensions

    def test_intelligence_extensions(self, app):
        engines = app.extensions["matsya_engines"]

        expected = {
            "sensor_health",
            "anomaly",
            "classifier",
            "network",
            "severity",
            "recovery"
        }

        assert expected.issubset(
            engines.keys()
        )

    def test_health_endpoint(self, client):
        response = client.get(
            f"{API_PREFIX}/health"
        )

        data = assert_success(response)

        assert data["status"] == "running"
        assert "database" in data

    def test_api_discovery(self, client):
        response = client.get(
            API_PREFIX
        )

        assert response.status_code == 200
        assert response.is_json

    def test_unknown_endpoint(self, client):
        response = client.get(
            f"{API_PREFIX}/nonexistent"
        )

        assert response.status_code == 404

    def test_security_headers(self, client):
        response = client.get(
            f"{API_PREFIX}/health"
        )

        assert (
            response.headers.get(
                "X-Content-Type-Options"
            ) == "nosniff"
        )

        assert (
            response.headers.get(
                "X-Frame-Options"
            ) == "DENY"
        )

    def test_api_cache_control(self, client):
        response = client.get(
            f"{API_PREFIX}/health"
        )

        assert "no-store" in (
            response.headers.get(
                "Cache-Control",
                ""
            )
        )
class TestStations:

    def test_empty_station_list(self, client):
        response = client.get(
            f"{API_PREFIX}/stations"
        )

        assert assert_success(response) == []

    def test_station_registration(self, client):
        station = register_station(client)

        assert station["station_id"] == "BLG-S03"
        assert station["capacity_cm"] == 150.0

    def test_station_details(
        self,
        registered_client
    ):
        response = registered_client.get(
            f"{API_PREFIX}/stations/BLG-S03"
        )

        station = assert_success(response)

        assert station["station_id"] == "BLG-S03"

    def test_duplicate_station_registration(
        self,
        registered_client
    ):
        response = registered_client.post(
            f"{API_PREFIX}/stations",
            json=make_station()
        )

        assert_error(response, 409)

    def test_unknown_station(self, client):
        response = client.get(
            f"{API_PREFIX}/stations/UNKNOWN"
        )

        assert_error(response, 404)

    @pytest.mark.parametrize(
        "field",
        [
            "station_id",
            "name",
            "latitude",
            "longitude"
        ]
    )
    def test_missing_required_station_field(
        self,
        client,
        field
    ):
        payload = make_station()

        payload.pop(field)

        response = client.post(
            f"{API_PREFIX}/stations",
            json=payload
        )

        assert_error(response, 400)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("latitude", 100),
            ("longitude", 200),
            ("capacity_cm", -150),
            ("warning_level_cm", 145),
            ("critical_level_cm", 160),
            ("reporting_interval_sec", 0)
        ]
    )
    def test_invalid_station_configuration(
        self,
        client,
        field,
        value
    ):
        payload = make_station()

        payload[field] = value

        response = client.post(
            f"{API_PREFIX}/stations",
            json=payload
        )

        assert_error(response, 400)

    def test_register_all_network_stations(
        self,
        network_client
    ):
        response = network_client.get(
            f"{API_PREFIX}/stations"
        )

        stations = assert_success(response)

        assert len(stations) == 6

        assert {
            station["station_id"]
            for station in stations
        } == set(STATION_IDS)

    def test_station_database_persistence(
        self,
        registered_client,
        db
    ):
        station = db.get_station(
            "BLG-S03"
        )

        assert station is not None
        assert station["name"] == "Test Station BLG-S03"

    def test_station_health_with_telemetry(
        self,
        registered_client
    ):
        submit_telemetry(
            registered_client
        )

        response = registered_client.get(
            f"{API_PREFIX}/stations/BLG-S03/health",
            query_string={
                "source": "simulation"
            }
        )

        data = assert_success(response)

        assert data["status"] == "healthy"
class TestTelemetry:

    def test_normal_telemetry(
        self,
        registered_client
    ):
        result = submit_telemetry(
            registered_client,
            level=30
        )

        assert result["duplicate"] is False
        assert result["reading_id"] > 0

        assert (
            result["analysis"]["severity"]["level"]
            == "low"
        )

        assert result["incident"] is None

    def test_critical_telemetry(
        self,
        registered_client
    ):
        result = submit_telemetry(
            registered_client,
            level=145,
            critical_switch=True
        )

        severity = result["analysis"]["severity"]

        assert severity["level"] == "critical"
        assert severity["requires_alert"] is True
        assert result["incident"] is not None

    def test_unknown_station_telemetry(
        self,
        client
    ):
        response = client.post(
            f"{API_PREFIX}/telemetry",
            json=make_telemetry(
                station_id="UNKNOWN"
            )
        )

        assert_error(response, 404)

    @pytest.mark.parametrize(
        "field",
        [
            "station_id",
            "sequence",
            "water_level_cm",
            "critical_switch",
            "battery_percent"
        ]
    )
    def test_missing_telemetry_fields(
        self,
        registered_client,
        field
    ):
        payload = make_telemetry()

        payload.pop(field)

        response = registered_client.post(
            f"{API_PREFIX}/telemetry",
            json=payload
        )

        assert_error(response, 400)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("water_level_cm", -10),
            ("water_level_cm", "invalid"),
            ("water_level_cm", True),
            ("sequence", -1),
            ("sequence", 1.5),
            ("sequence", True),
            ("battery_percent", -5),
            ("battery_percent", 110),
            ("rssi_dbm", -200),
            ("rssi_dbm", 10),
            ("rainfall_mm_h", -1),
            ("critical_switch", "true"),
            ("critical_switch", 1),
            ("source", "unknown"),
            ("timestamp", "invalid")
        ]
    )
    def test_invalid_telemetry_values(
        self,
        registered_client,
        field,
        value
    ):
        payload = make_telemetry()

        payload[field] = value

        response = registered_client.post(
            f"{API_PREFIX}/telemetry",
            json=payload
        )

        assert_error(response, 400)

    def test_non_object_json(
        self,
        registered_client
    ):
        response = registered_client.post(
            f"{API_PREFIX}/telemetry",
            json=[1, 2, 3]
        )

        assert_error(response, 400)

    def test_duplicate_telemetry(
        self,
        registered_client,
        db
    ):
        payload = make_telemetry(
            sequence=10
        )

        first = registered_client.post(
            f"{API_PREFIX}/telemetry",
            json=payload
        )

        assert_success(first, 201)

        second = registered_client.post(
            f"{API_PREFIX}/telemetry",
            json=payload
        )

        result = assert_success(second)

        assert result["duplicate"] is True

        history = db.get_telemetry_history(
            "BLG-S03",
            source="simulation"
        )

        assert len(history) == 1

    def test_telemetry_persistence(
        self,
        registered_client,
        db
    ):
        submit_telemetry(
            registered_client,
            sequence=5,
            level=45
        )

        history = db.get_telemetry_history(
            "BLG-S03",
            source="simulation"
        )

        assert len(history) == 1
        assert history[0]["sequence"] == 5
        assert history[0]["water_level_cm"] == 45

    def test_analysis_persistence(
        self,
        registered_client,
        db
    ):
        result = submit_telemetry(
            registered_client
        )

        analysis = db.get_latest_analysis(
            "BLG-S03",
            source="simulation"
        )

        assert analysis is not None

        assert (
            analysis["reading_id"]
            == result["reading_id"]
        )

        assert "sensor_health" in analysis
        assert "anomaly" in analysis
        assert "classification" in analysis
        assert "network" in analysis
        assert "severity" in analysis

    def test_optional_rainfall(
        self,
        registered_client
    ):
        payload = make_telemetry()

        payload.pop("rainfall_mm_h")

        response = registered_client.post(
            f"{API_PREFIX}/telemetry",
            json=payload
        )

        assert_success(response, 201)

    def test_optional_timestamp(
        self,
        registered_client
    ):
        payload = make_telemetry()

        payload.pop("timestamp")

        response = registered_client.post(
            f"{API_PREFIX}/telemetry",
            json=payload
        )

        data = assert_success(response, 201)

        assert data["telemetry"]["timestamp"]

    def test_default_gateway_source(
        self,
        registered_client
    ):
        payload = make_telemetry()

        payload.pop("source")

        response = registered_client.post(
            f"{API_PREFIX}/telemetry",
            json=payload
        )

        data = assert_success(response, 201)

        assert data["telemetry"]["source"] == "gateway"

    def test_inactive_station_rejected(
        self,
        client
    ):
        station = make_station()

        station["active"] = False

        response = client.post(
            f"{API_PREFIX}/stations",
            json=station
        )

        assert_success(response, 201)

        response = client.post(
            f"{API_PREFIX}/telemetry",
            json=make_telemetry()
        )

        assert_error(response, 409)

    def test_old_reading_does_not_replace_latest(
        self,
        registered_client
    ):
        now = utc_now()

        submit_telemetry(
            registered_client,
            sequence=2,
            level=30,
            timestamp=now
        )

        result = submit_telemetry(
            registered_client,
            sequence=1,
            level=145,
            timestamp=(
                now - timedelta(seconds=20)
            )
        )

        assert result["is_latest"] is False
        assert result["incident"] is None

        response = registered_client.get(
            f"{API_PREFIX}/telemetry/latest"
        )

        readings = assert_success(response)

        assert readings[0]["sequence"] == 2

class TestTelemetryRetrieval:

    def test_empty_latest_readings(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/telemetry/latest"
        )

        assert assert_success(response) == []

    def test_latest_reading(
        self,
        registered_client
    ):
        now = utc_now()

        submit_telemetry(
            registered_client,
            sequence=1,
            level=30,
            timestamp=now - timedelta(seconds=10)
        )

        submit_telemetry(
            registered_client,
            sequence=2,
            level=35,
            timestamp=now
        )

        response = registered_client.get(
            f"{API_PREFIX}/telemetry/latest"
        )

        readings = assert_success(response)

        assert len(readings) == 1
        assert readings[0]["sequence"] == 2

    def test_telemetry_history_order(
        self,
        registered_client
    ):
        now = utc_now()

        for sequence in range(1, 6):

            submit_telemetry(
                registered_client,
                sequence=sequence,
                level=25 + sequence,
                timestamp=(
                    now - timedelta(
                        seconds=(5 - sequence) * 5
                    )
                )
            )

        response = registered_client.get(
            f"{API_PREFIX}/telemetry/history/BLG-S03"
        )

        history = assert_success(response)

        assert [
            item["sequence"]
            for item in history
        ] == [1, 2, 3, 4, 5]

    def test_history_limit(
        self,
        registered_client
    ):
        now = utc_now()

        for sequence in range(1, 6):

            submit_telemetry(
                registered_client,
                sequence=sequence,
                timestamp=(
                    now - timedelta(
                        seconds=5 - sequence
                    )
                )
            )

        response = registered_client.get(
            f"{API_PREFIX}/telemetry/history/BLG-S03",
            query_string={
                "limit": 2
            }
        )

        history = assert_success(response)

        assert len(history) == 2

        assert [
            item["sequence"]
            for item in history
        ] == [4, 5]

    @pytest.mark.parametrize(
        "limit",
        [0, -1, 10001, "invalid"]
    )
    def test_invalid_history_limit(
        self,
        registered_client,
        limit
    ):
        response = registered_client.get(
            f"{API_PREFIX}/telemetry/history/BLG-S03",
            query_string={
                "limit": limit
            }
        )

        assert_error(response, 400)

    def test_latest_analysis(
        self,
        registered_client
    ):
        submit_telemetry(
            registered_client
        )

        response = registered_client.get(
            f"{API_PREFIX}/analysis/BLG-S03"
        )

        analysis = assert_success(response)

        assert "severity" in analysis
        assert "classification" in analysis

    def test_missing_analysis(
        self,
        registered_client
    ):
        response = registered_client.get(
            f"{API_PREFIX}/analysis/BLG-S03"
        )

        assert_error(response, 404)
class TestSourceIsolation:

    def test_same_sequence_different_sources(
        self,
        registered_client
    ):
        submit_telemetry(
            registered_client,
            sequence=1,
            level=30,
            source="simulation"
        )

        submit_telemetry(
            registered_client,
            sequence=1,
            level=50,
            source="gateway"
        )

        for source, expected_level in (
            ("simulation", 30),
            ("gateway", 50)
        ):
            response = registered_client.get(
                f"{API_PREFIX}/telemetry/latest",
                query_string={
                    "source": source
                }
            )

            readings = assert_success(response)

            assert len(readings) == 1

            assert (
                readings[0]["water_level_cm"]
                == expected_level
            )

            assert readings[0]["source"] == source

    def test_history_source_isolation(
        self,
        registered_client
    ):
        submit_telemetry(
            registered_client,
            source="simulation"
        )

        submit_telemetry(
            registered_client,
            source="gateway"
        )

        response = registered_client.get(
            f"{API_PREFIX}/telemetry/history/BLG-S03",
            query_string={
                "source": "gateway"
            }
        )

        history = assert_success(response)

        assert len(history) == 1
        assert history[0]["source"] == "gateway"

    def test_incident_source_isolation(
        self,
        registered_client
    ):
        create_critical_incident(
            registered_client,
            source="simulation"
        )

        response = registered_client.get(
            f"{API_PREFIX}/incidents",
            query_string={
                "source": "gateway"
            }
        )

        assert assert_success(response) == []

    def test_analysis_source_isolation(
        self,
        registered_client
    ):
        submit_telemetry(
            registered_client,
            source="simulation"
        )

        response = registered_client.get(
            f"{API_PREFIX}/analysis/BLG-S03",
            query_string={
                "source": "gateway"
            }
        )

        assert_error(response, 404)

    def test_invalid_source_query(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/telemetry/latest",
            query_string={
                "source": "invalid"
            }
        )

        assert_error(response, 400)
class TestNetworkAPI:

    def test_network_topology(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/network"
        )

        topology = assert_success(response)

        assert len(topology["nodes"]) == 6
        assert len(topology["edges"]) == 5

    def test_network_without_telemetry(
        self,
        network_client
    ):
        response = network_client.get(
            f"{API_PREFIX}/network/analysis"
        )

        result = assert_success(response)

        assert result["valid_stations"] == 0
        assert result["blockage_detected"] is False

    def test_normal_network_analysis(
        self,
        network_client
    ):
        timestamp = utc_now()

        for station_id, level in zip(
            STATION_IDS,
            [25, 30, 28, 26, 24, 25]
        ):
            submit_telemetry(
                network_client,
                station_id=station_id,
                level=level,
                timestamp=timestamp
            )

        response = network_client.get(
            f"{API_PREFIX}/network/analysis"
        )

        result = assert_success(response)

        assert result["valid_stations"] == 6
        assert result["coverage_percent"] == 100
        assert result["blockage_detected"] is False

    def test_blockage_network_analysis(
        self,
        network_client
    ):
        timestamp = utc_now()

        for station_id, level in zip(
            STATION_IDS,
            [115, 120, 130, 25, 22, 24]
        ):
            submit_telemetry(
                network_client,
                station_id=station_id,
                level=level,
                rainfall=2,
                timestamp=timestamp
            )

        response = network_client.get(
            f"{API_PREFIX}/network/analysis"
        )

        result = assert_success(response)

        assert result["blockage_detected"] is True
        assert result["suspected_segment"] == "D03"
        assert result["affected_count"] == 3

    def test_heavy_rain_network_analysis(
        self,
        network_client
    ):
        timestamp = utc_now()

        for station_id, level in zip(
            STATION_IDS,
            [115, 120, 130, 125, 118, 120]
        ):
            submit_telemetry(
                network_client,
                station_id=station_id,
                level=level,
                rainfall=35,
                timestamp=timestamp
            )

        response = network_client.get(
            f"{API_PREFIX}/network/analysis"
        )

        result = assert_success(response)

        assert result["affected_count"] == 6
        assert result["blockage_detected"] is False

    def test_station_network_analysis(
        self,
        registered_client
    ):
        submit_telemetry(
            registered_client
        )

        response = registered_client.get(
            f"{API_PREFIX}/network/analysis/BLG-S03"
        )

        result = assert_success(response)

        assert result["station_id"] == "BLG-S03"

    def test_network_health(
        self,
        registered_client
    ):
        submit_telemetry(
            registered_client
        )

        response = registered_client.get(
            f"{API_PREFIX}/network/health"
        )

        result = assert_success(response)

        assert "network_status" in result
        assert "stations" in result
class TestWorkers:

    def test_empty_worker_list(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/workers"
        )

        assert assert_success(response) == []

    def test_worker_creation(
        self,
        client
    ):
        worker = create_worker(client)

        assert worker["worker_id"] > 0
        assert worker["available"] is True

    def test_worker_listing(
        self,
        client
    ):
        create_worker(
            client,
            name="Worker One"
        )

        create_worker(
            client,
            name="Worker Two"
        )

        response = client.get(
            f"{API_PREFIX}/workers"
        )

        workers = assert_success(response)

        assert len(workers) == 2

    def test_missing_worker_name(
        self,
        client
    ):
        response = client.post(
            f"{API_PREFIX}/workers",
            json={
                "ward": "Test Ward"
            }
        )

        assert_error(response, 400)

    def test_worker_persistence(
        self,
        client,
        db
    ):
        worker = create_worker(client)

        stored = db.get_worker(
            worker["worker_id"]
        )

        assert stored is not None

        assert (
            stored["name"]
            == worker["name"]
        )
class TestIncidents:

    def test_empty_incident_list(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/incidents"
        )

        assert assert_success(response) == []

    def test_automatic_incident_creation(
        self,
        registered_client
    ):
        incident = create_critical_incident(
            registered_client
        )

        assert incident["status"] == "open"
        assert incident["severity"] == "critical"

    def test_incident_details(
        self,
        registered_client
    ):
        incident = create_critical_incident(
            registered_client
        )

        incident_id = incident["incident_id"]

        response = registered_client.get(
            f"{API_PREFIX}/incidents/{incident_id}"
        )

        result = assert_success(response)

        assert result["incident_id"] == incident_id

    def test_unknown_incident(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/incidents/999999"
        )

        assert_error(response, 404)

    def test_repeated_alert_updates_incident(
        self,
        registered_client
    ):
        first = create_critical_incident(
            registered_client,
            sequence=1
        )

        second = create_critical_incident(
            registered_client,
            sequence=2
        )

        assert (
            first["incident_id"]
            == second["incident_id"]
        )

        response = registered_client.get(
            f"{API_PREFIX}/incidents"
        )

        incidents = assert_success(response)

        assert len(incidents) == 1

    def test_filter_by_severity(
        self,
        registered_client
    ):
        create_critical_incident(
            registered_client
        )

        response = registered_client.get(
            f"{API_PREFIX}/incidents",
            query_string={
                "severity": "critical"
            }
        )

        incidents = assert_success(response)

        assert len(incidents) == 1

        assert incidents[0]["severity"] == "critical"

    def test_filter_by_status(
        self,
        registered_client
    ):
        create_critical_incident(
            registered_client
        )

        response = registered_client.get(
            f"{API_PREFIX}/incidents",
            query_string={
                "status": "open"
            }
        )

        incidents = assert_success(response)

        assert len(incidents) == 1

    def test_invalid_status_filter(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/incidents",
            query_string={
                "status": "invalid"
            }
        )

        assert_error(response, 400)

    def test_invalid_severity_filter(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/incidents",
            query_string={
                "severity": "invalid"
            }
        )

        assert_error(response, 400)

    def test_faulty_sensor_critical_override(
        self,
        registered_client
    ):
        result = submit_telemetry(
            registered_client,
            level=145,
            critical_switch=False,
            battery=8,
            rssi=-125,
            sensor_status="FAULT"
        )

        analysis = result["analysis"]

        assert (
            analysis["sensor_health"][
                "usable_for_analysis"
            ] is False
        )

        assert (
            analysis["classification"]["label"]
            == "sensor_fault"
        )

        assert (
            analysis["severity"]["level"]
            == "critical"
        )

        assert result["incident"] is not None

class TestIncidentLifecycle:

    def test_worker_assignment(
        self,
        registered_client,
        db
    ):
        incident = create_critical_incident(
            registered_client
        )

        worker = create_worker(
            registered_client
        )

        incident_id = incident["incident_id"]

        assign_incident(
            registered_client,
            incident_id,
            worker["worker_id"]
        )

        stored = db.get_incident(
            incident_id
        )

        assert stored["status"] == "assigned"

        assert (
            stored["worker_id"]
            == worker["worker_id"]
        )

        assigned_worker = db.get_worker(
            worker["worker_id"]
        )

        assert assigned_worker["available"] is False

    def test_invalid_worker_id(
        self,
        registered_client
    ):
        incident = create_critical_incident(
            registered_client
        )

        response = registered_client.post(
            f"{API_PREFIX}/incidents/"
            f"{incident['incident_id']}/assign",
            json={
                "worker_id": -1
            }
        )

        assert_error(response, 400)

    def test_worker_double_assignment_prevented(
        self,
        client
    ):
        register_station(
            client,
            "BLG-S01"
        )

        register_station(
            client,
            "BLG-S02"
        )

        first = create_critical_incident(
            client,
            station_id="BLG-S01"
        )

        second = create_critical_incident(
            client,
            station_id="BLG-S02"
        )

        worker = create_worker(client)

        assign_incident(
            client,
            first["incident_id"],
            worker["worker_id"]
        )

        response = client.post(
            f"{API_PREFIX}/incidents/"
            f"{second['incident_id']}/assign",
            json={
                "worker_id": worker["worker_id"]
            }
        )

        assert_error(response, 409)

    def test_complete_progress_sequence(
        self,
        client,
        db
    ):
        incident_id, worker_id = (
            prepare_verification_incident(client)
        )

        incident = db.get_incident(
            incident_id
        )

        assert (
            incident["status"]
            == "awaiting_verification"
        )

        assert incident["assigned_at"] is not None
        assert incident["acknowledged_at"] is not None
        assert incident["work_started_at"] is not None

        assert (
            incident["completion_reported_at"]
            is not None
        )

    def test_invalid_progress_transition(
        self,
        registered_client
    ):
        incident = create_critical_incident(
            registered_client
        )

        response = registered_client.post(
            f"{API_PREFIX}/incidents/"
            f"{incident['incident_id']}/progress",
            json={
                "status": "in_progress",
                "notes": "Skipping required states"
            }
        )

        assert response.status_code in (
            400,
            409
        )

        assert response.get_json()["success"] is False

    def test_direct_closure_rejected(
        self,
        registered_client
    ):
        incident = create_critical_incident(
            registered_client
        )

        response = registered_client.post(
            f"{API_PREFIX}/incidents/"
            f"{incident['incident_id']}/progress",
            json={
                "status": "closed"
            }
        )

        assert_error(response, 400)

    def test_completion_notes_required(
        self,
        registered_client
    ):
        incident = create_critical_incident(
            registered_client
        )

        worker = create_worker(
            registered_client
        )

        incident_id = incident["incident_id"]

        assign_incident(
            registered_client,
            incident_id,
            worker["worker_id"]
        )

        for status in (
            "acknowledged",
            "inspection",
            "in_progress"
        ):
            update_progress(
                registered_client,
                incident_id,
                status
            )

        response = registered_client.post(
            f"{API_PREFIX}/incidents/{incident_id}/progress",
            json={
                "status": "awaiting_verification",
                "notes": ""
            }
        )

        assert_error(response, 400)

    def test_incident_timeline(
        self,
        client
    ):
        incident_id, _ = (
            prepare_verification_incident(client)
        )

        response = client.get(
            f"{API_PREFIX}/incidents/{incident_id}/timeline"
        )

        timeline = assert_success(response)

        statuses = [
            entry["status"]
            for entry in timeline
        ]

        for status in (
            "open",
            "assigned",
            "acknowledged",
            "inspection",
            "in_progress",
            "awaiting_verification"
        ):
            assert status in statuse

def seed_recovery_observations(
    db,
    incident_id,
    level=35.0,
    count=32,
    source="simulation"
):
    """
    Insert historical recovery observations into the
    isolated test database.

    This avoids waiting five real minutes while
    preserving the actual recovery observation rules.
    """

    now = utc_now()

    completed_at = (
        now - timedelta(minutes=6)
    )

    with db.connect(write=True) as connection:

        connection.execute(
            """
            UPDATE incidents
            SET completion_reported_at = ?
            WHERE incident_id = ?
            """,
            (
                completed_at.isoformat(),
                incident_id
            )
        )

    end_time = (
        now - timedelta(seconds=1)
    )

    for index in range(count):

        timestamp = (
            end_time - timedelta(
                seconds=10 * (
                    count - index - 1
                )
            )
        )

        water_level = (
            level + (index % 5) * 0.4
        )

        payload = make_telemetry(
            station_id="BLG-S03",
            sequence=100 + index,
            level=water_level,
            source=source,
            timestamp=timestamp
        )

        payload["received_at"] = (
            timestamp.isoformat()
        )

        db.insert_telemetry(payload)

class TestRecoveryAPI:

    def test_verification_before_completion_rejected(
        self,
        registered_client
    ):
        incident = create_critical_incident(
            registered_client
        )

        response = registered_client.post(
            f"{API_PREFIX}/incidents/"
            f"{incident['incident_id']}/verify",
            json={}
        )

        assert response.status_code in (
            400,
            409
        )

        assert response.get_json()["success"] is False

    def test_pending_recovery(
        self,
        client,
        db
    ):
        incident_id, worker_id = (
            prepare_verification_incident(client)
        )

        response = client.post(
            f"{API_PREFIX}/incidents/{incident_id}/verify",
            json={}
        )

        data = assert_success(response)

        assert (
            data["verification"]["outcome"]
            == "pending"
        )

        incident = db.get_incident(
            incident_id
        )

        assert (
            incident["status"]
            == "awaiting_verification"
        )

        worker = db.get_worker(worker_id)

        assert worker["available"] is False

    def test_successful_recovery_closes_incident(
        self,
        client,
        db
    ):
        incident_id, worker_id = (
            prepare_verification_incident(client)
        )

        seed_recovery_observations(
            db,
            incident_id,
            level=35,
            count=32
        )

        response = client.post(
            f"{API_PREFIX}/incidents/{incident_id}/verify",
            json={}
        )

        data = assert_success(response)

        assert (
            data["verification"]["outcome"]
            == "verified"
        )

        incident = db.get_incident(
            incident_id
        )

        assert incident["status"] == "closed"
        assert incident["closed_at"] is not None

        worker = db.get_worker(worker_id)

        assert worker["available"] is True

    def test_failed_recovery_reopens_incident(
        self,
        client,
        db
    ):
        incident_id, worker_id = (
            prepare_verification_incident(client)
        )

        seed_recovery_observations(
            db,
            incident_id,
            level=115,
            count=32
        )

        response = client.post(
            f"{API_PREFIX}/incidents/{incident_id}/verify",
            json={}
        )

        data = assert_success(response)

        assert (
            data["verification"]["outcome"]
            == "failed"
        )

        incident = db.get_incident(
            incident_id
        )

        assert incident["status"] == "reopened"
        assert incident["reopen_count"] >= 1

        worker = db.get_worker(worker_id)

        assert worker["available"] is True

    def test_reopened_incident_can_be_reassigned(
        self,
        client,
        db
    ):
        incident_id, worker_id = (
            prepare_verification_incident(client)
        )

        seed_recovery_observations(
            db,
            incident_id,
            level=115,
            count=32
        )

        response = client.post(
            f"{API_PREFIX}/incidents/{incident_id}/verify",
            json={}
        )

        assert_success(response)

        assign_incident(
            client,
            incident_id,
            worker_id
        )

        incident = db.get_incident(
            incident_id
        )

        assert incident["status"] == "assigned"

    def test_recovery_source_isolation(
        self,
        client,
        db
    ):
        incident_id, _ = (
            prepare_verification_incident(client)
        )

        seed_recovery_observations(
            db,
            incident_id,
            level=35,
            count=32,
            source="gateway"
        )

        response = client.post(
            f"{API_PREFIX}/incidents/{incident_id}/verify",
            json={}
        )

        data = assert_success(response)

        assert (
            data["verification"]["outcome"]
            != "verified"
        )

        incident = db.get_incident(
            incident_id
        )

        assert incident["status"] != "closed"

    def test_verification_history(
        self,
        client
    ):
        incident_id, _ = (
            prepare_verification_incident(client)
        )

        response = client.post(
            f"{API_PREFIX}/incidents/{incident_id}/verify",
            json={}
        )

        assert_success(response)

        response = client.get(
            f"{API_PREFIX}/incidents/{incident_id}/verifications"
        )

        history = assert_success(response)

        assert len(history) >= 1

    def test_database_prevents_unverified_closure(
        self,
        client,
        db
    ):
        incident_id, _ = (
            prepare_verification_incident(client)
        )

        with pytest.raises(ValueError):

            db.update_incident_status(
                incident_id,
                "closed"
            )

        incident = db.get_incident(
            incident_id
        )

        assert (
            incident["status"]
            == "awaiting_verification"
        )

class TestDashboard:

    def test_empty_dashboard(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/dashboard"
        )

        data = assert_success(response)

        assert data["statistics"]["total_stations"] == 0
        assert data["statistics"]["total_telemetry"] == 0
        assert data["active_incidents"] == []

    def test_dashboard_with_telemetry(
        self,
        registered_client
    ):
        submit_telemetry(
            registered_client
        )

        response = registered_client.get(
            f"{API_PREFIX}/dashboard"
        )

        data = assert_success(response)

        statistics = data["statistics"]

        assert statistics["total_stations"] == 1
        assert statistics["total_telemetry"] == 1
        assert len(data["latest_readings"]) == 1

    def test_dashboard_critical_incident(
        self,
        registered_client
    ):
        create_critical_incident(
            registered_client
        )

        response = registered_client.get(
            f"{API_PREFIX}/dashboard"
        )

        data = assert_success(response)

        statistics = data["statistics"]

        assert statistics["active_incidents"] == 1
        assert statistics["critical_incidents"] == 1

    def test_dashboard_source_isolation(
        self,
        registered_client
    ):
        submit_telemetry(
            registered_client,
            source="simulation"
        )

        response = registered_client.get(
            f"{API_PREFIX}/dashboard",
            query_string={
                "source": "gateway"
            }
        )

        data = assert_success(response)

        assert data["statistics"]["total_telemetry"] == 0
        assert data["latest_readings"] == []

    def test_analytics_endpoint(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/analytics"
        )

        data = assert_success(response)

        expected = {
            "incident_statistics",
            "recurring_blockages",
            "response_metrics",
            "verification_metrics"
        }

        assert expected.issubset(
            data.keys()
        )

    @pytest.mark.parametrize(
        "endpoint",
        [
            "/analytics/blockages",
            "/analytics/response",
            "/analytics/recovery"
        ]
    )
    def test_individual_analytics_endpoints(
        self,
        client,
        endpoint
    ):
        response = client.get(
            f"{API_PREFIX}{endpoint}"
        )

        assert_success(response)

    def test_recovery_analytics_after_closure(
        self,
        client,
        db
    ):
        incident_id, _ = (
            prepare_verification_incident(client)
        )

        seed_recovery_observations(
            db,
            incident_id,
            level=35
        )

        response = client.post(
            f"{API_PREFIX}/incidents/{incident_id}/verify",
            json={}
        )

        assert_success(response)

        response = client.get(
            f"{API_PREFIX}/analytics/recovery"
        )

        data = assert_success(response)

        assert data["total"] >= 1
        assert data["successful"] >= 1
class TestModelStatus:

    def test_models_status(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/models/status"
        )

        data = assert_success(response)

        assert "anomaly_detection" in data
        assert "blockage_classification" in data

    def test_missing_models_use_fallback(
        self,
        app
    ):
        engines = app.extensions[
            "matsya_engines"
        ]

        assert engines["anomaly"].model is None
        assert engines["classifier"].model is None

    def test_intelligence_status(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/intelligence/status"
        )

        data = assert_success(response)

        assert isinstance(data, dict)

        assert len(data) >= 6
class TestRealtime:

    def test_stream_status(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/stream/status"
        )

        data = assert_success(response)

        assert "protocol" in data
        assert "status" in data

    def test_stream_snapshot(
        self,
        registered_client
    ):
        submit_telemetry(
            registered_client
        )

        response = registered_client.get(
            f"{API_PREFIX}/stream/snapshot"
        )

        data = assert_success(response)

        assert "statistics" in data
        assert "latest_readings" in data
        assert "active_incidents" in data
        assert "network" in data

        assert len(data["latest_readings"]) == 1

    def test_stream_snapshot_source_isolation(
        self,
        registered_client
    ):
        submit_telemetry(
            registered_client,
            source="simulation"
        )

        response = registered_client.get(
            f"{API_PREFIX}/stream/snapshot",
            query_string={
                "source": "gateway"
            }
        )

        data = assert_success(response)

        assert data["latest_readings"] == []

    def test_sse_connection(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/stream",
            buffered=False
        )

        try:

            assert response.status_code == 200

            assert (
                response.mimetype
                == "text/event-stream"
            )

            iterator = iter(response.response)

            first_chunk = next(iterator)

            assert b"retry:" in first_chunk

        finally:

            response.close()

    def test_sse_initial_snapshot(
        self,
        registered_client
    ):
        submit_telemetry(
            registered_client
        )

        response = registered_client.get(
            f"{API_PREFIX}/stream",
            buffered=False
        )

        try:

            iterator = iter(response.response)

            retry_event = next(iterator)

            connected_event = next(iterator)

            snapshot_event = next(iterator)

            assert b"retry:" in retry_event

            assert (
                b"event: connected"
                in connected_event
            )

            assert b"data:" in snapshot_event

            event_text = snapshot_event.decode(
                "utf-8"
            )

            data_line = next(
                line
                for line in event_text.splitlines()
                if line.startswith("data:")
            )

            snapshot = json.loads(
                data_line[5:].strip()
            )

            assert "latest_readings" in snapshot

            assert len(
                snapshot["latest_readings"]
            ) == 1

        finally:

            response.close()

    def test_invalid_stream_source(
        self,
        client
    ):
        response = client.get(
            f"{API_PREFIX}/stream",
            query_string={
                "source": "invalid"
            }
        )

        assert_error(response, 400)

class TestDatabaseIntegration:

    def test_database_health(self, db):
        result = db.health_check()

        assert isinstance(result, dict)

    def test_database_tables_created(
        self,
        db
    ):
        with db.connect() as connection:

            rows = connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                """
            ).fetchall()

        tables = {
            row[0]
            for row in rows
        }

        expected = {
            "stations",
            "telemetry",
            "analyses",
            "workers",
            "incidents",
            "incident_timeline",
            "verifications"
        }

        assert expected.issubset(tables)

    def test_foreign_keys_enabled(
        self,
        db
    ):
        with db.connect() as connection:

            result = connection.execute(
                "PRAGMA foreign_keys"
            ).fetchone()

        assert result[0] == 1

    def test_database_transaction_rollback(
        self,
        db
    ):
        with pytest.raises(RuntimeError):

            with db.connect(write=True) as connection:

                connection.execute(
                    """
                    INSERT INTO workers (
                        name,
                        ward,
                        available,
                        created_at
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        "Rollback Worker",
                        "Test Ward",
                        1,
                        utc_now().isoformat()
                    )
                )

                raise RuntimeError(
                    "Intentional rollback"
                )

        workers = db.get_workers()

        assert not any(
            worker["name"] == "Rollback Worker"
            for worker in workers
        )

    def test_database_persistence_after_restart(
        self,
        tmp_path,
        topology_path
    ):
        database_path = (
            tmp_path / "persistent_test.db"
        )

        first_app = create_app(
            db_path=database_path,
            testing=True,
            topology_path=topology_path,
            anomaly_model_path=tmp_path / "anomaly.pkl",
            blockage_model_path=tmp_path / "blockage.pkl"
        )

        first_client = first_app.test_client()

        register_station(first_client)

        submit_telemetry(
            first_client,
            level=40
        )

        second_app = create_app(
            db_path=database_path,
            testing=True,
            topology_path=topology_path,
            anomaly_model_path=tmp_path / "anomaly.pkl",
            blockage_model_path=tmp_path / "blockage.pkl"
        )

        second_client = second_app.test_client()

        response = second_client.get(
            f"{API_PREFIX}/telemetry/latest"
        )

        readings = assert_success(response)

        assert len(readings) == 1

        assert (
            readings[0]["water_level_cm"]
            == 40
        )

class TestEndToEnd:

    def test_complete_municipal_response_workflow(
        self,
        client,
        db
    ):

        register_station(client)

        normal = submit_telemetry(
            client,
            sequence=1,
            level=30
        )

        assert normal["incident"] is None


        incident = create_critical_incident(
            client,
            sequence=2
        )

        incident_id = incident["incident_id"]


        worker = create_worker(client)

        worker_id = worker["worker_id"]

        assign_incident(
            client,
            incident_id,
            worker_id
        )


        for status in (
            "acknowledged",
            "inspection",
            "in_progress"
        ):
            update_progress(
                client,
                incident_id,
                status
            )


        update_progress(
            client,
            incident_id,
            "awaiting_verification",
            notes="Drain inspected and maintenance completed"
        )


        seed_recovery_observations(
            db,
            incident_id,
            level=35,
            count=32
        )


        response = client.post(
            f"{API_PREFIX}/incidents/{incident_id}/verify",
            json={}
        )

        verification = assert_success(response)

        assert (
            verification["verification"]["outcome"]
            == "verified"
        )

        stored_incident = db.get_incident(
            incident_id
        )

        assert stored_incident["status"] == "closed"

        stored_worker = db.get_worker(
            worker_id
        )

        assert stored_worker["available"] is True

        response = client.get(
            f"{API_PREFIX}/dashboard"
        )

        dashboard = assert_success(response)

        statistics = dashboard["statistics"]

        assert statistics["closed_incidents"] == 1
        assert statistics["active_incidents"] == 0

        response = client.get(
            f"{API_PREFIX}/incidents/{incident_id}/verifications"
        )

        history = assert_success(response)

        assert len(history) >= 1

    def test_network_blockage_to_dashboard(
        self,
        network_client
    ):
        timestamp = utc_now()

        measurements = [
            ("BLG-S05", 22),
            ("BLG-S06", 24),
            ("BLG-S04", 25),
            ("BLG-S01", 115),
            ("BLG-S02", 120),
            ("BLG-S03", 130)
        ]

        for station_id, level in measurements:

            submit_telemetry(
                network_client,
                station_id=station_id,
                level=level,
                rainfall=2,
                timestamp=timestamp
            )

        response = network_client.get(
            f"{API_PREFIX}/dashboard"
        )

        dashboard = assert_success(response)

        network = dashboard["network"]

        assert network["blockage_detected"] is True
        assert network["suspected_segment"] == "D03"

        assert (
            dashboard["statistics"]["active_incidents"]
            >= 1
        )

    def test_faulty_sensor_end_to_end(
        self,
        registered_client
    ):
        result = submit_telemetry(
            registered_client,
            level=145,
            battery=8,
            rssi=-125,
            critical_switch=False,
            sensor_status="FAULT"
        )

        analysis = result["analysis"]

        assert (
            analysis["sensor_health"][
                "usable_for_analysis"
            ] is False
        )

        assert (
            analysis["anomaly"]["status"]
            == "unreliable_data"
        )

        assert (
            analysis["classification"]["label"]
            == "sensor_fault"
        )

        assert (
            analysis["severity"]["level"]
            == "critical"
        )

        assert result["incident"] is not None

if __name__ == "__main__":
    raise SystemExit(
        pytest.main([__file__, "-v"])
    )