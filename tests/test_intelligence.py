import json

from copy import deepcopy
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from backend.intelligence.sensor_health import SensorHealth
from backend.intelligence.anomaly_detection import AnomalyDetector
from backend.intelligence.blockage_classifier import BlockageClassifier
from backend.intelligence.network_analysis import NetworkAnalyzer
from backend.intelligence.severity import SeverityEngine
from backend.intelligence.recovery import RecoveryEngine

STATION_IDS = (
    "BLG-S01",
    "BLG-S02",
    "BLG-S03",
    "BLG-S04",
    "BLG-S05",
    "BLG-S06"
)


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


def make_reading(
    station_id="BLG-S03",
    level=30.0,
    sequence=1,
    timestamp=None,
    rainfall=0.0,
    battery=90.0,
    rssi=-85,
    critical_switch=None,
    sensor_status="OK",
    source="simulation"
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
        "timestamp": timestamp.isoformat(),
        "received_at": timestamp.isoformat()
    }


def make_history(
    levels,
    station_id="BLG-S03",
    end_time=None,
    interval=10,
    source="simulation"
):
    end_time = end_time or utc_now()

    return [
        make_reading(
            station_id=station_id,
            level=level,
            sequence=index + 1,
            timestamp=(
                end_time - timedelta(
                    seconds=interval * (
                        len(levels) - index - 1
                    )
                )
            ),
            source=source
        )
        for index, level in enumerate(levels)
    ]


def make_network_readings(
    levels,
    rainfall=0.0,
    source="simulation"
):
    timestamp = utc_now()

    return [
        make_reading(
            station_id=station_id,
            level=level,
            sequence=1,
            timestamp=timestamp,
            rainfall=rainfall,
            source=source
        )
        for station_id, level in zip(
            STATION_IDS,
            levels
        )
    ]


def healthy_sensor():
    return {
        "status": "healthy",
        "confidence": 100,
        "usable_for_analysis": True,
        "requires_maintenance": False,
        "safety_alert": False
    }


def normal_anomaly():
    return {
        "is_anomaly": False,
        "score": 0,
        "rise_rate_cm_min": 0,
        "deviation_cm": 0
    }


def normal_network():
    return {
        "blockage_detected": False,
        "suspected_segment": None,
        "risk_score": 0,
        "level_difference_cm": 0,
        "affected_count": 0
    }
@pytest.fixture
def station():
    return make_station()


@pytest.fixture
def sensor_health():
    return SensorHealth()


@pytest.fixture
def anomaly_detector(tmp_path):
    return AnomalyDetector(
        model_path=tmp_path / "anomaly.pkl"
    )


@pytest.fixture
def blockage_classifier(tmp_path):
    return BlockageClassifier(
        model_path=tmp_path / "blockage.pkl"
    )


@pytest.fixture
def severity_engine():
    return SeverityEngine()


@pytest.fixture
def recovery_engine():
    return RecoveryEngine()


@pytest.fixture
def topology_path(tmp_path):
    topology = {
        "network_id": "TEST-NETWORK",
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
def network_analyzer(topology_path):
    return NetworkAnalyzer(
        topology_path=topology_path
    )
class TestSensorHealth:

    def test_healthy_sensor(
        self,
        sensor_health,
        station
    ):
        reading = make_reading()

        result = sensor_health.evaluate(
            reading,
            [],
            station
        )

        assert result["status"] == "healthy"
        assert result["confidence"] >= 90
        assert result["usable_for_analysis"] is True
        assert result["safety_alert"] is False

    def test_negative_water_level(
        self,
        sensor_health,
        station
    ):
        reading = make_reading(level=-10)

        result = sensor_health.evaluate(
            reading,
            [],
            station
        )

        assert result["usable_for_analysis"] is False
        assert result["issue_count"] > 0

    def test_non_finite_water_level(
        self,
        sensor_health,
        station
    ):
        reading = make_reading()

        reading["water_level_cm"] = float("nan")

        result = sensor_health.evaluate(
            reading,
            [],
            station
        )

        assert result["usable_for_analysis"] is False

    def test_low_battery(
        self,
        sensor_health,
        station
    ):
        reading = make_reading(battery=15)

        result = sensor_health.evaluate(
            reading,
            [],
            station
        )

        assert result["confidence"] < 100
        assert result["requires_maintenance"] is True

    def test_weak_signal(
        self,
        sensor_health,
        station
    ):
        reading = make_reading(rssi=-120)

        result = sensor_health.evaluate(
            reading,
            [],
            station
        )

        assert result["confidence"] < 100
        assert result["issue_count"] > 0

    def test_device_fault(
        self,
        sensor_health,
        station
    ):
        reading = make_reading(
            sensor_status="FAULT"
        )

        result = sensor_health.evaluate(
            reading,
            [],
            station
        )

        assert result["usable_for_analysis"] is False
        assert result["requires_maintenance"] is True

    def test_stale_telemetry(
        self,
        sensor_health,
        station
    ):
        reading = make_reading(
            timestamp=(
                utc_now() - timedelta(minutes=5)
            )
        )

        result = sensor_health.evaluate(
            reading,
            [],
            station
        )

        assert result["status"] == "stale"
        assert result["usable_for_analysis"] is False

    def test_future_timestamp(
        self,
        sensor_health,
        station
    ):
        reading = make_reading(
            timestamp=(
                utc_now() + timedelta(minutes=5)
            )
        )

        result = sensor_health.evaluate(
            reading,
            [],
            station
        )

        assert result["usable_for_analysis"] is False

    def test_out_of_range_measurement(
        self,
        sensor_health,
        station
    ):
        reading = make_reading(level=300)

        result = sensor_health.evaluate(
            reading,
            [],
            station
        )

        assert result["usable_for_analysis"] is False
        assert result["issue_count"] > 0

    def test_float_switch_disagreement(
        self,
        sensor_health,
        station
    ):
        reading = make_reading(
            level=145,
            critical_switch=False
        )

        result = sensor_health.evaluate(
            reading,
            [],
            station
        )

        assert result["usable_for_analysis"] is False
        assert result["safety_alert"] is True

    def test_critical_switch_safety_alert(
        self,
        sensor_health,
        station
    ):
        reading = make_reading(
            level=30,
            critical_switch=True
        )

        result = sensor_health.evaluate(
            reading,
            [],
            station
        )

        assert result["safety_alert"] is True

    def test_stuck_sensor(
        self,
        sensor_health,
        station
    ):
        history = make_history(
            [30.0] * 12
        )

        result = sensor_health.evaluate(
            history[-1],
            history[:-1],
            station
        )

        assert result["confidence"] < 100
        assert result["issue_count"] > 0

    def test_median_filter(
        self,
        sensor_health,
        station
    ):
        history = make_history(
            [29, 30, 31, 30, 80]
        )

        result = sensor_health.evaluate(
            history[-1],
            history[:-1],
            station
        )

        assert (
            29 <= result["filtered_water_level_cm"] <= 31
        )

    def test_packet_loss_detection(
        self,
        sensor_health,
        station
    ):
        history = make_history(
            [28, 29, 30, 31]
        )

        for reading, sequence in zip(
            history,
            [1, 2, 5, 6]
        ):
            reading["sequence"] = sequence

        result = sensor_health.evaluate(
            history[-1],
            history[:-1],
            station
        )

        packet_loss = result["packet_loss"]

        assert packet_loss["lost_packets"] == 2
        assert packet_loss["loss_percent"] > 0

    def test_network_health_summary(
        self,
        sensor_health
    ):
        stations = [
            make_station(station_id)
            for station_id in STATION_IDS
        ]

        readings = make_network_readings(
            [25, 30, 28, 26, 24, 25]
        )

        result = sensor_health.network_health(
            stations,
            readings
        )

        assert result["network_status"] == "healthy"

    def test_missing_station_readings(
        self,
        sensor_health
    ):
        stations = [
            make_station(station_id)
            for station_id in STATION_IDS
        ]

        result = sensor_health.network_health(
            stations,
            []
        )

        assert result["network_status"] == "unavailable"
class TestAnomalyDetection:

    def test_normal_measurement(
        self,
        anomaly_detector
    ):
        history = make_history(
            [29, 30, 31, 30]
        )

        result = anomaly_detector.detect(
            history[-1],
            history[:-1],
            healthy_sensor()
        )

        assert result["is_anomaly"] is False
        assert result["score"] < 25

    def test_abnormal_water_level(
        self,
        anomaly_detector
    ):
        history = make_history(
            [25, 27, 29, 30, 110]
        )

        result = anomaly_detector.detect(
            history[-1],
            history[:-1],
            healthy_sensor()
        )

        assert result["is_anomaly"] is True
        assert result["deviation_cm"] > 20
        assert result["score"] > 0

    def test_rapid_water_level_rise(
        self,
        anomaly_detector
    ):
        history = make_history(
            [30, 31, 32, 40]
        )

        result = anomaly_detector.detect(
            history[-1],
            history[:-1],
            healthy_sensor()
        )

        assert result["rise_rate_cm_min"] > 5
        assert result["is_anomaly"] is True

    def test_unreliable_sensor_skipped(
        self,
        anomaly_detector
    ):
        health = healthy_sensor()

        health["usable_for_analysis"] = False
        health["confidence"] = 20

        result = anomaly_detector.detect(
            make_reading(level=145),
            [],
            health
        )

        assert result["status"] == "unreliable_data"
        assert result["score"] == 0

    def test_missing_model_fallback(
        self,
        anomaly_detector
    ):
        assert anomaly_detector.model is None

        result = anomaly_detector.detect(
            make_reading(),
            [],
            healthy_sensor()
        )

        assert result["is_anomaly"] is False

    def test_missing_rainfall(
        self,
        anomaly_detector
    ):
        reading = make_reading(
            rainfall=None
        )

        result = anomaly_detector.detect(
            reading,
            [],
            healthy_sensor()
        )

        assert result["rainfall_mm_h"] == 0

    def test_source_isolation(
        self,
        anomaly_detector
    ):
        history = make_history(
            [120, 130, 140],
            source="gateway"
        )

        reading = make_reading(
            level=30,
            sequence=4,
            source="simulation"
        )

        result = anomaly_detector.detect(
            reading,
            history,
            healthy_sensor()
        )

        assert result["deviation_cm"] == 0
        assert result["rise_rate_cm_min"] == 0

    def test_anomaly_model_training(
        self,
        anomaly_detector
    ):
        rng = np.random.default_rng(42)

        samples = np.column_stack([
            rng.uniform(20, 40, 100),
            rng.uniform(-3, 3, 100),
            rng.uniform(-1, 1, 100),
            rng.uniform(0, 5, 100)
        ])

        anomaly_detector.train(samples)

        assert anomaly_detector.model is not None
        assert anomaly_detector.model.n_features_in_ == 4

    def test_anomaly_model_persistence(
        self,
        anomaly_detector,
        tmp_path
    ):
        rng = np.random.default_rng(42)

        samples = rng.normal(
            size=(100, 4)
        )

        anomaly_detector.train(samples)

        reloaded = AnomalyDetector(
            model_path=tmp_path / "anomaly.pkl"
        )

        assert reloaded.model is not None

        np.testing.assert_array_equal(
            anomaly_detector.model.predict(samples),
            reloaded.model.predict(samples)
        )

    def test_invalid_training_feature_count(
        self,
        anomaly_detector
    ):
        samples = np.zeros(
            (100, 3)
        )

        with pytest.raises(ValueError):
            anomaly_detector.train(samples)

class TestBlockageClassification:

    def test_normal_classification(
        self,
        blockage_classifier
    ):
        result = blockage_classifier.predict(
            make_reading(),
            [],
            healthy_sensor(),
            normal_network()
        )

        assert result["label"] == "normal"

    def test_suspected_blockage(
        self,
        blockage_classifier
    ):
        network = {
            "blockage_detected": True,
            "suspected_segment": "D03",
            "risk_score": 90,
            "level_difference_cm": 105,
            "affected_count": 3
        }

        result = blockage_classifier.predict(
            make_reading(
                level=130,
                rainfall=2
            ),
            [],
            healthy_sensor(),
            network
        )

        assert result["label"] == "suspected_blockage"
        assert result["suspected_segment"] == "D03"

    def test_rainfall_overload(
        self,
        blockage_classifier
    ):
        network = normal_network()

        network["affected_count"] = 6

        result = blockage_classifier.predict(
            make_reading(
                level=125,
                rainfall=35
            ),
            [],
            healthy_sensor(),
            network
        )

        assert result["label"] == "rainfall_overload"

    def test_sensor_fault_override(
        self,
        blockage_classifier
    ):
        health = healthy_sensor()

        health["confidence"] = 20
        health["usable_for_analysis"] = False

        result = blockage_classifier.predict(
            make_reading(
                level=145,
                sensor_status="FAULT"
            ),
            [],
            health,
            normal_network()
        )

        assert result["label"] == "sensor_fault"
        assert result["requires_maintenance"] is True

    def test_uncertain_critical_condition(
        self,
        blockage_classifier
    ):
        result = blockage_classifier.predict(
            make_reading(level=145),
            [],
            healthy_sensor(),
            normal_network()
        )

        assert result["label"] == "uncertain"

    def test_missing_rainfall_evidence(
        self,
        blockage_classifier
    ):
        network = normal_network()

        network["affected_count"] = 6

        result = blockage_classifier.predict(
            make_reading(
                level=125,
                rainfall=None
            ),
            [],
            healthy_sensor(),
            network
        )

        assert result["label"] != "rainfall_overload"

    def test_missing_model_fallback(
        self,
        blockage_classifier
    ):
        assert blockage_classifier.model is None

        result = blockage_classifier.predict(
            make_reading(),
            [],
            healthy_sensor(),
            normal_network()
        )

        assert result["label"] == "normal"

    def test_classifier_training(
        self,
        blockage_classifier
    ):
        rng = np.random.default_rng(42)

        samples = rng.uniform(
            0,
            100,
            size=(100, 7)
        )

        labels = (
            ["normal"] * 50
            + ["suspected_blockage"] * 50
        )

        blockage_classifier.train(
            samples,
            labels
        )

        assert blockage_classifier.model is not None
        assert blockage_classifier.model.n_features_in_ == 7

    def test_classifier_model_persistence(
        self,
        blockage_classifier,
        tmp_path
    ):
        rng = np.random.default_rng(42)

        samples = rng.uniform(
            0,
            100,
            size=(100, 7)
        )

        labels = (
            ["normal"] * 50
            + ["rainfall_overload"] * 50
        )

        blockage_classifier.train(
            samples,
            labels
        )

        reloaded = BlockageClassifier(
            model_path=tmp_path / "blockage.pkl"
        )

        assert reloaded.model is not None

        np.testing.assert_array_equal(
            blockage_classifier.model.predict(samples),
            reloaded.model.predict(samples)
        )

    def test_invalid_classifier_labels(
        self,
        blockage_classifier
    ):
        samples = np.zeros(
            (100, 7)
        )

        labels = ["invalid_label"] * 100

        with pytest.raises(ValueError):
            blockage_classifier.train(
                samples,
                labels
            )

class TestNetworkAnalysis:

    def test_topology_loading(
        self,
        network_analyzer
    ):
        assert (
            network_analyzer.graph.number_of_nodes() == 6
        )

        assert (
            network_analyzer.graph.number_of_edges() == 5
        )

    def test_normal_network(
        self,
        network_analyzer
    ):
        readings = make_network_readings(
            [25, 30, 28, 26, 24, 25]
        )

        result = network_analyzer.analyze(
            readings
        )

        assert result["blockage_detected"] is False
        assert result["affected_count"] == 0
        assert result["coverage_percent"] == 100

    def test_localized_blockage(
        self,
        network_analyzer
    ):
        readings = make_network_readings(
            [115, 120, 130, 25, 22, 24]
        )

        result = network_analyzer.analyze(
            readings
        )

        assert result["blockage_detected"] is True
        assert result["suspected_segment"] == "D03"
        assert result["affected_count"] == 3
        assert result["level_difference_cm"] == 105

    def test_heavy_rain_without_blockage(
        self,
        network_analyzer
    ):
        readings = make_network_readings(
            [115, 120, 130, 125, 118, 120],
            rainfall=35
        )

        result = network_analyzer.analyze(
            readings
        )

        assert result["affected_count"] == 6
        assert result["blockage_detected"] is False

    def test_upstream_risk_propagation(
        self,
        network_analyzer
    ):
        readings = make_network_readings(
            [115, 120, 130, 25, 22, 24]
        )

        result = network_analyzer.station_analysis(
            readings,
            "BLG-S01"
        )

        assert result["blockage_detected"] is True
        assert result["suspected_segment"] == "D03"

    def test_downstream_station_not_upstream_risk(
        self,
        network_analyzer
    ):
        readings = make_network_readings(
            [115, 120, 130, 25, 22, 24]
        )

        result = network_analyzer.station_analysis(
            readings,
            "BLG-S05"
        )

        assert result["blockage_detected"] is False

    def test_empty_network_data(
        self,
        network_analyzer
    ):
        result = network_analyzer.analyze([])

        assert result["blockage_detected"] is False
        assert result["valid_stations"] == 0
        assert result["coverage_percent"] == 0

    def test_partial_network_coverage(
        self,
        network_analyzer
    ):
        readings = make_network_readings(
            [25, 30, 28, 26, 24, 25]
        )

        result = network_analyzer.analyze(
            readings[:3]
        )

        assert result["valid_stations"] == 3
        assert result["coverage_percent"] == 50

    def test_faulty_reading_excluded(
        self,
        network_analyzer
    ):
        readings = make_network_readings(
            [25, 30, 145, 26, 24, 25]
        )

        readings[2]["sensor_status"] = "FAULT"

        result = network_analyzer.analyze(
            readings
        )

        assert result["valid_stations"] == 5
        assert result["blockage_detected"] is False

    def test_stale_readings_excluded(
        self,
        network_analyzer
    ):
        readings = make_network_readings(
            [115, 120, 130, 25, 22, 24]
        )

        old_timestamp = (
            utc_now() - timedelta(minutes=5)
        ).isoformat()

        for reading in readings:
            reading["timestamp"] = old_timestamp

        result = network_analyzer.analyze(
            readings
        )

        assert result["valid_stations"] == 0
        assert result["blockage_detected"] is False

    def test_mixed_sources_rejected(
        self,
        network_analyzer
    ):
        readings = make_network_readings(
            [25, 30, 28, 26, 24, 25]
        )

        readings[0]["source"] = "gateway"

        with pytest.raises(ValueError):
            network_analyzer.analyze(readings)

    def test_cyclic_topology_rejected(
        self,
        topology_path
    ):
        topology = json.loads(
            topology_path.read_text(
                encoding="utf-8"
            )
        )

        topology["edges"].append({
            "segment_id": "INVALID",
            "source": "BLG-S05",
            "target": "BLG-S01",
            "threshold_cm": 30.0
        })

        topology_path.write_text(
            json.dumps(topology),
            encoding="utf-8"
        )

        with pytest.raises(ValueError):
            NetworkAnalyzer(
                topology_path=topology_path
            )
class TestSeverity:

    def test_normal_low_severity(
        self,
        severity_engine,
        station
    ):
        result = severity_engine.calculate(
            make_reading(level=30),
            station,
            normal_anomaly(),
            normal_network(),
            healthy_sensor()
        )

        assert result["level"] == "low"
        assert result["requires_alert"] is False

    def test_warning_level(
        self,
        severity_engine,
        station
    ):
        result = severity_engine.calculate(
            make_reading(level=110),
            station,
            normal_anomaly(),
            normal_network(),
            healthy_sensor()
        )

        assert result["score"] >= 25

    def test_high_blockage_risk(
        self,
        severity_engine,
        station
    ):
        anomaly = {
            "is_anomaly": True,
            "score": 70,
            "rise_rate_cm_min": 5
        }

        network = {
            "blockage_detected": True,
            "suspected_segment": "D03",
            "risk_score": 80
        }

        result = severity_engine.calculate(
            make_reading(level=120),
            station,
            anomaly,
            network,
            healthy_sensor()
        )

        assert result["score"] >= 50
        assert result["requires_alert"] is True

    def test_critical_water_level(
        self,
        severity_engine,
        station
    ):
        result = severity_engine.calculate(
            make_reading(level=145),
            station,
            normal_anomaly(),
            normal_network(),
            healthy_sensor()
        )

        assert result["level"] == "critical"
        assert result["score"] >= 85
        assert result["requires_alert"] is True

    def test_float_switch_override(
        self,
        severity_engine,
        station
    ):
        result = severity_engine.calculate(
            make_reading(
                level=30,
                critical_switch=True
            ),
            station,
            normal_anomaly(),
            normal_network(),
            healthy_sensor()
        )

        assert result["level"] == "critical"
        assert result["safety_alert"] is True

    def test_unreliable_sensor_safety_override(
        self,
        severity_engine,
        station
    ):
        health = healthy_sensor()

        health["confidence"] = 10
        health["usable_for_analysis"] = False

        result = severity_engine.calculate(
            make_reading(level=145),
            station,
            normal_anomaly(),
            normal_network(),
            health
        )

        assert result["level"] == "critical"
        assert result["requires_alert"] is True
        assert result["requires_verification"] is True

    def test_unreliable_normal_measurement(
        self,
        severity_engine,
        station
    ):
        health = healthy_sensor()

        health["confidence"] = 20
        health["usable_for_analysis"] = False

        result = severity_engine.calculate(
            make_reading(level=30),
            station,
            normal_anomaly(),
            normal_network(),
            health
        )

        assert result["requires_maintenance"] is True

        assert (
            result["assessment_status"]
            == "unreliable_data"
        )

    def test_score_range(
        self,
        severity_engine,
        station
    ):
        result = severity_engine.calculate(
            make_reading(level=200),
            station,
            {
                "score": 1000,
                "rise_rate_cm_min": 1000
            },
            {
                "risk_score": 1000,
                "blockage_detected": True
            },
            healthy_sensor()
        )

        assert 0 <= result["score"] <= 100

    @pytest.mark.parametrize(
        "score, expected",
        [
            (0, "low"),
            (24, "low"),
            (25, "moderate"),
            (49, "moderate"),
            (50, "high"),
            (74, "high"),
            (75, "critical"),
            (100, "critical")
        ]
    )
    def test_severity_thresholds(
        self,
        severity_engine,
        score,
        expected
    ):
        assert (
            severity_engine.classify_severity(score)
            == expected
        )

class RecoveryTestDatabase:

    def __init__(
        self,
        station,
        readings
    ):
        self.station = deepcopy(station)
        self.readings = deepcopy(readings)

    def get_station(self, station_id):

        if self.station["station_id"] == station_id:
            return deepcopy(self.station)

        return None

    def get_telemetry_history(
        self,
        station_id,
        limit=100,
        source="simulation"
    ):
        readings = [
            reading
            for reading in self.readings

            if reading["station_id"] == station_id
            and reading["source"] == source
        ]

        readings.sort(
            key=lambda item: item["timestamp"]
        )

        return deepcopy(
            readings[-limit:]
        )

    def get_readings_between(
        self,
        station_id,
        start_time,
        end_time,
        source="simulation"
    ):
        if isinstance(start_time, datetime):
            start_time = start_time.isoformat()

        if isinstance(end_time, datetime):
            end_time = end_time.isoformat()

        readings = [
            reading
            for reading in self.readings

            if reading["station_id"] == station_id
            and reading["source"] == source
            and start_time <= reading["received_at"] <= end_time
        ]

        readings.sort(
            key=lambda item: item["timestamp"]
        )

        return deepcopy(readings)


def make_incident(
    completed_at=None,
    status="awaiting_verification"
):
    completed_at = (
        completed_at
        or utc_now() - timedelta(minutes=6)
    )

    return {
        "incident_id": 1,
        "station_id": "BLG-S03",
        "segment_id": "D03",
        "source": "simulation",
        "status": status,
        "severity": "high",
        "severity_score": 65,
        "completion_reported_at": (
            completed_at.isoformat()
        ),
        "classification": {
            "label": "suspected_blockage"
        }
    }


def make_recovery_history(
    level=35,
    count=32,
    source="simulation"
):
    end_time = utc_now() - timedelta(seconds=1)


    levels = [
        level + (index % 5) * 0.4
        for index in range(count)
    ]

    return make_history(
        levels,
        end_time=end_time,
        interval=10,
        source=source
    )

class TestRecovery:

    def test_no_recovery_readings(
        self,
        recovery_engine,
        station
    ):
        db = RecoveryTestDatabase(
            station,
            []
        )

        result = recovery_engine.evaluate(
            make_incident(),
            db
        )

        assert result["outcome"] == "pending"

    def test_insufficient_observation_window(
        self,
        recovery_engine,
        station
    ):
        readings = make_recovery_history(
            level=35,
            count=3
        )

        db = RecoveryTestDatabase(
            station,
            readings
        )

        result = recovery_engine.evaluate(
            make_incident(),
            db
        )

        assert result["outcome"] == "pending"

    def test_successful_recovery(
        self,
        recovery_engine,
        station
    ):
        readings = make_recovery_history(
            level=35,
            count=32
        )

        db = RecoveryTestDatabase(
            station,
            readings
        )

        result = recovery_engine.evaluate(
            make_incident(),
            db
        )

        assert result["outcome"] == "verified"
        assert result["verified"] is True

        assert (
            result["physical_blockage_removal_confirmed"]
            is False
        )

    def test_failed_recovery(
        self,
        recovery_engine,
        station
    ):
        readings = make_recovery_history(
            level=115,
            count=32
        )

        db = RecoveryTestDatabase(
            station,
            readings
        )

        result = recovery_engine.evaluate(
            make_incident(),
            db
        )

        assert result["outcome"] == "failed"

    def test_critical_water_after_maintenance(
        self,
        recovery_engine,
        station
    ):
        readings = make_recovery_history(
            level=145,
            count=32
        )

        db = RecoveryTestDatabase(
            station,
            readings
        )

        result = recovery_engine.evaluate(
            make_incident(),
            db
        )

        assert result["outcome"] == "failed"

    def test_faulty_sensor_prevents_verification(
        self,
        recovery_engine,
        station
    ):
        readings = make_recovery_history()

        readings[-1]["sensor_status"] = "FAULT"

        db = RecoveryTestDatabase(
            station,
            readings
        )

        result = recovery_engine.evaluate(
            make_incident(),
            db
        )

        assert result["outcome"] == "pending"

    def test_stale_recovery_telemetry(
        self,
        recovery_engine,
        station
    ):
        readings = make_history(
            [35 + index % 5 for index in range(32)],
            end_time=(
                utc_now() - timedelta(minutes=2)
            )
        )

        db = RecoveryTestDatabase(
            station,
            readings
        )

        incident = make_incident(
            completed_at=(
                utc_now() - timedelta(minutes=10)
            )
        )

        result = recovery_engine.evaluate(
            incident,
            db
        )

        assert result["outcome"] == "pending"

    def test_recovery_source_isolation(
        self,
        recovery_engine,
        station
    ):
        readings = make_recovery_history(
            source="gateway"
        )

        db = RecoveryTestDatabase(
            station,
            readings
        )

        result = recovery_engine.evaluate(
            make_incident(),
            db
        )

        assert result["outcome"] == "pending"

    def test_readings_before_completion_excluded(
        self,
        recovery_engine,
        station
    ):
        readings = make_recovery_history()

        db = RecoveryTestDatabase(
            station,
            readings
        )

        incident = make_incident(
            completed_at=(
                utc_now() - timedelta(seconds=5)
            )
        )

        result = recovery_engine.evaluate(
            incident,
            db
        )

        assert result["outcome"] == "pending"

    def test_invalid_recovery_configuration(self):

        with pytest.raises(ValueError):
            RecoveryEngine(
                minimum_readings=1
            )

    def test_invalid_recovery_ratio(self):

        with pytest.raises(ValueError):
            RecoveryEngine(
                recovery_ratio=1.5
            )

class TestIntelligencePipeline:

    def test_normal_drainage_pipeline(
        self,
        station,
        sensor_health,
        anomaly_detector,
        blockage_classifier,
        network_analyzer,
        severity_engine
    ):
        readings = make_network_readings(
            [25, 30, 28, 26, 24, 25]
        )

        reading = readings[2]

        health = sensor_health.evaluate(
            reading,
            [],
            station
        )

        anomaly = anomaly_detector.detect(
            reading,
            [],
            health
        )

        network = network_analyzer.station_analysis(
            readings,
            reading["station_id"]
        )

        classification = blockage_classifier.predict(
            reading,
            [],
            health,
            network
        )

        severity = severity_engine.calculate(
            reading,
            station,
            anomaly,
            network,
            health
        )

        assert health["usable_for_analysis"] is True
        assert anomaly["is_anomaly"] is False
        assert network["blockage_detected"] is False
        assert classification["label"] == "normal"
        assert severity["level"] == "low"

    def test_blockage_detection_pipeline(
        self,
        station,
        sensor_health,
        anomaly_detector,
        blockage_classifier,
        network_analyzer,
        severity_engine
    ):
        readings = make_network_readings(
            [115, 120, 130, 25, 22, 24],
            rainfall=2
        )

        reading = readings[2]

        health = sensor_health.evaluate(
            reading,
            [],
            station
        )

        anomaly = anomaly_detector.detect(
            reading,
            [],
            health
        )

        network = network_analyzer.station_analysis(
            readings,
            reading["station_id"]
        )

        classification = blockage_classifier.predict(
            reading,
            [],
            health,
            network
        )

        severity = severity_engine.calculate(
            reading,
            station,
            anomaly,
            network,
            health
        )

        assert network["suspected_segment"] == "D03"

        assert (
            classification["label"]
            == "suspected_blockage"
        )

        assert severity["score"] >= 50
        assert severity["requires_alert"] is True

    def test_fault_does_not_disable_safety_alert(
        self,
        station,
        sensor_health,
        anomaly_detector,
        blockage_classifier,
        severity_engine
    ):
        reading = make_reading(
            level=145,
            critical_switch=False,
            battery=8,
            rssi=-125,
            sensor_status="FAULT"
        )

        health = sensor_health.evaluate(
            reading,
            [],
            station
        )

        anomaly = anomaly_detector.detect(
            reading,
            [],
            health
        )

        classification = blockage_classifier.predict(
            reading,
            [],
            health,
            normal_network()
        )

        severity = severity_engine.calculate(
            reading,
            station,
            anomaly,
            normal_network(),
            health
        )

        assert health["usable_for_analysis"] is False
        assert classification["label"] == "sensor_fault"
        assert severity["level"] == "critical"
        assert severity["requires_alert"] is True

if __name__ == "__main__":
    raise SystemExit(
        pytest.main([__file__, "-v"])
    )