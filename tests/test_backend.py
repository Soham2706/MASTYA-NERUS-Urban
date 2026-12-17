import pytest
from datetime import datetime, timezone

from backend.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(
        str(tmp_path / "test.db")
    )

    app.config["TESTING"] = True

    return app.test_client()


@pytest.fixture
def station(client):
    data = {
        "station_id": "BLG-S01",
        "name": "Test Station",
        "latitude": 15.8497,
        "longitude": 74.4977,
        "capacity_cm": 150
    }

    response = client.post("/api/stations", json=data)

    assert response.status_code == 201

    return data


def telemetry(sequence=1, level=30, critical=False):
    return {
        "station_id": "BLG-S01",
        "sequence": sequence,
        "water_level_cm": level,
        "battery_percent": 90,
        "critical_switch": critical,
        "rssi_dbm": -85,
        "rainfall_mm_h": 0,
        "source": "simulation",
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    }


def test_health(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json["success"]


def test_station_registration(client, station):
    response = client.get("/api/stations/BLG-S01")

    assert response.status_code == 200


def test_normal_telemetry(client, station):
    response = client.post(
        "/api/telemetry", json=telemetry()
    )

    assert response.status_code == 201

    analysis = response.json["data"]["analysis"]

    assert analysis["severity"]["level"] == "low"


def test_invalid_telemetry(client, station):
    response = client.post(
        "/api/telemetry",
        json=telemetry(level=-10)
    )

    assert response.status_code == 400


def test_critical_alert(client, station):
    response = client.post(
        "/api/telemetry",
        json=telemetry(level=145, critical=True)
    )

    assert response.status_code == 201

    data = response.json["data"]

    assert data["analysis"]["severity"]["level"] == "critical"
    assert data["incident"] is not None


def test_duplicate_packet(client, station):
    data = telemetry()

    client.post("/api/telemetry", json=data)

    response = client.post(
        "/api/telemetry", json=data
    )

    assert response.json["data"]["duplicate"] is True


def test_dashboard(client):
    response = client.get("/api/dashboard")

    assert response.status_code == 200


def test_network(client):
    response = client.get("/api/network")

    assert response.status_code == 200
    assert len(response.json["data"]["nodes"]) == 6


def test_model_status(client):
    response = client.get("/api/models/status")

    assert response.status_code == 200


def test_worker_registration(client):
    response = client.post(
        "/api/workers",
        json={
            "name": "Demo Worker",
            "ward": "Demo Ward"
        }
    )

    assert response.status_code == 201