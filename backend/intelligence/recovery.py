from datetime import datetime, timezone
from math import isfinite, ceil
from statistics import median

from backend.config import (
    DEFAULT_CAPACITY_CM,
    REPORTING_INTERVAL,
    RECOVERY_RATIO,
    RECOVERY_MINUTES,
    MIN_RECOVERY_READINGS,
    CRITICAL_RATIO,
    STALE_MULTIPLIER
)

from backend.intelligence.sensor_health import SensorHealth


class RecoveryEngine:

    def __init__(
        self,
        minimum_readings=MIN_RECOVERY_READINGS,
        observation_minutes=RECOVERY_MINUTES,
        recovery_ratio=RECOVERY_RATIO
    ):
        if minimum_readings < 2:
            raise ValueError("At least two readings are required")

        if observation_minutes <= 0:
            raise ValueError("Invalid observation duration")

        if not 0 < recovery_ratio < 1:
            raise ValueError("Invalid recovery ratio")

        self.minimum_readings = minimum_readings
        self.observation_minutes = observation_minutes
        self.recovery_ratio = recovery_ratio

        self.sensor_health = SensorHealth()
    @staticmethod
    def parse_timestamp(value):
        try:
            timestamp = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )

            if timestamp.tzinfo is None:
                return None

            return timestamp.astimezone(timezone.utc)

        except (ValueError, TypeError, AttributeError):
            return None

    @staticmethod
    def valid_number(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and isfinite(value)
        )

    @staticmethod
    def pending(reason, **details):
        return {
            "outcome": "pending",
            "verified": False,
            "reason": reason,
            "recommended_action": "Continue recovery monitoring",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **details
        }
    def prepare_readings(
        self,
        readings,
        station,
        completed,
        now,
        source
    ):
        valid = {}

        capacity = station.get(
            "capacity_cm",
            DEFAULT_CAPACITY_CM
        )

        for reading in readings:

            if reading.get("station_id") != station["station_id"]:
                continue

            if reading.get("source") != source:
                continue

            if reading.get("sensor_status", "OK") != "OK":
                continue

            timestamp = self.parse_timestamp(
                reading.get("timestamp")
            )

            received_at = self.parse_timestamp(
                reading.get("received_at")
            )

            if timestamp is None or received_at is None:
                continue

            if not completed <= timestamp <= now:
                continue

            if not completed <= received_at <= now:
                continue

            level = reading.get("water_level_cm")

            if not self.valid_number(level):
                continue

            if not 0 <= level <= capacity * 1.5:
                continue

            if reading.get("critical_switch") not in (
                True, False, 0, 1
            ):
                continue

            valid[timestamp] = reading

        return [
            valid[timestamp]
            for timestamp in sorted(valid)
        ]
    def calculate_baseline(
        self,
        incident,
        db,
        completed
    ):
        history = db.get_telemetry_history(
            incident["station_id"],
            limit=1000,
            source=incident["source"]
        )

        levels = []

        for reading in history:

            timestamp = self.parse_timestamp(
                reading.get("timestamp")
            )

            if timestamp is None or timestamp >= completed:
                continue

            if reading.get("sensor_status", "OK") != "OK":
                continue

            level = reading.get("water_level_cm")

            if self.valid_number(level) and level >= 0:
                levels.append(level)

        if not levels:
            return None

        return round(
            median(levels[-10:]),
            2
        )
    def select_observation_window(self, readings):
        if not readings:
            return []

        latest_time = self.parse_timestamp(
            readings[-1]["timestamp"]
        )

        required_seconds = (
            self.observation_minutes * 60
        )

        selected = []

        for reading in reversed(readings):
            selected.append(reading)

            timestamp = self.parse_timestamp(
                reading["timestamp"]
            )

            duration = (
                latest_time - timestamp
            ).total_seconds()

            if duration >= required_seconds:
                break

        return list(reversed(selected))

    def check_continuity(self, readings, interval):
        maximum_gap = interval * STALE_MULTIPLIER

        for previous, current in zip(
            readings,
            readings[1:]
        ):
            previous_time = self.parse_timestamp(
                previous["timestamp"]
            )

            current_time = self.parse_timestamp(
                current["timestamp"]
            )

            gap = (
                current_time - previous_time
            ).total_seconds()

            if gap <= 0 or gap > maximum_gap:
                return False

        return True
    def evaluate(self, incident, db):
        now = datetime.now(timezone.utc)

        station_id = incident["station_id"]
        source = incident["source"]

        if incident.get("status") != "awaiting_verification":
            return self.pending(
                "Incident is not awaiting recovery verification"
            )

        station = db.get_station(station_id)

        if station is None:
            return self.pending(
                "Station configuration unavailable"
            )

        completed = self.parse_timestamp(
            incident.get("completion_reported_at")
        )

        if completed is None or completed > now:
            return self.pending(
                "Valid maintenance completion timestamp required"
            )

        capacity = station.get(
            "capacity_cm",
            DEFAULT_CAPACITY_CM
        )

        interval = station.get(
            "reporting_interval_sec",
            REPORTING_INTERVAL
        )

        if capacity <= 0 or interval <= 0:
            return self.pending(
                "Invalid station configuration"
            )

        critical_level = station.get(
            "critical_level_cm",
            capacity * CRITICAL_RATIO
        )

        recovery_threshold = (
            capacity * self.recovery_ratio
        )

        required_readings = max(
            self.minimum_readings,
            ceil(
                self.observation_minutes * 60 / interval
            ) + 1
        )
        readings = db.get_readings_between(
            station_id,
            completed.isoformat(),
            now.isoformat(),
            source=source
        )

        if not readings:
            return self.pending(
                "No post-maintenance telemetry received",
                station_id=station_id
            )
        latest_raw = readings[-1]

        latest_time = self.parse_timestamp(
            latest_raw.get("timestamp")
        )

        if latest_time is None:
            return self.pending(
                "Latest telemetry timestamp is invalid"
            )

        age_seconds = (
            now - latest_time
        ).total_seconds()

        if not 0 <= age_seconds <= interval * STALE_MULTIPLIER:
            return self.pending(
                "Latest sensor telemetry is stale or invalid"
            )
        health = self.sensor_health.evaluate(
            latest_raw,
            readings[-30:],
            station
        )
        if health.get("safety_alert", False):

            if not health.get("usable_for_analysis", False):
                return self.pending(
                    "Critical warning from an unreliable sensor",
                    safety_alert=True,
                    recommended_action=(
                        "Urgent independent field verification"
                    )
                )

            return {
                "outcome": "failed",
                "verified": False,
                "station_id": station_id,
                "source": source,
                "reason": (
                    "Critical water-level conditions persist "
                    "after maintenance"
                ),
                "safety_alert": True,
                "recommended_action": (
                    "Reopen incident and dispatch municipal workers"
                ),
                "timestamp": now.isoformat()
            }

        if not health.get("usable_for_analysis", False):
            return self.pending(
                "Sensor reliability is insufficient",
                sensor_confidence=health["confidence"],
                recommended_action=(
                    "Inspect sensor before closing incident"
                )
            )
        valid = self.prepare_readings(
            readings,
            station,
            completed,
            now,
            source
        )

        recent = self.select_observation_window(valid)

        if len(recent) < required_readings:
            return self.pending(
                "Insufficient post-maintenance observations",
                readings_available=len(recent),
                readings_required=required_readings
            )
        if not self.check_continuity(recent, interval):
            return self.pending(
                "Telemetry gaps prevent reliable verification",
                readings_available=len(recent)
            )

        first_time = self.parse_timestamp(
            recent[0]["timestamp"]
        )

        last_time = self.parse_timestamp(
            recent[-1]["timestamp"]
        )

        duration = (
            last_time - first_time
        ).total_seconds() / 60

        if duration < self.observation_minutes:
            return self.pending(
                "Recovery observation period is incomplete",
                observation_minutes=round(duration, 2),
                required_minutes=self.observation_minutes
            )
        for index, reading in enumerate(recent):

            history = [
                item for item in valid
                if self.parse_timestamp(item["timestamp"])
                <= self.parse_timestamp(reading["timestamp"])
            ][-30:]

            assessment = self.sensor_health.evaluate(
                reading,
                history,
                station
            )

            blocking_codes = {
                "INVALID_LEVEL",
                "OUT_OF_RANGE",
                "DEVICE_FAULT",
                "INVALID_TIMESTAMP",
                "FUTURE_TIMESTAMP",
                "FLOAT_SWITCH_MISMATCH"
            }

            issues = {
                issue["code"]
                for issue in assessment["issues"]
            }

            if issues.intersection(blocking_codes):
                return self.pending(
                    "Unreliable measurements in recovery window",
                    reading_sequence=reading.get("sequence")
                )
        levels = [
            reading["water_level_cm"]
            for reading in recent
        ]

        average_level = sum(levels) / len(levels)

        maximum_level = max(levels)
        minimum_level = min(levels)

        baseline = self.calculate_baseline(
            incident,
            db,
            completed
        )

        improvement_cm = (
            baseline - average_level
            if baseline is not None
            else None
        )

        improvement_percent = (
            improvement_cm / baseline * 100
            if baseline is not None and baseline > 0
            else None
        )

        critical_switch_active = any(
            bool(reading["critical_switch"])
            for reading in recent
        )

        safe_readings = sum(
            level < recovery_threshold
            for level in levels
        )

        safe_reading_percent = (
            safe_readings / len(levels) * 100
        )
        sustained_recovery = (
            maximum_level < recovery_threshold
            and not critical_switch_active
        )

        persistent_high_water = (
            all(
                level >= recovery_threshold
                for level in levels
            )
        )

        result = {
            "station_id": station_id,
            "incident_id": incident.get("incident_id"),
            "source": source,

            "baseline_water_level_cm": baseline,

            "average_water_level_cm": round(
                average_level, 2
            ),

            "maximum_water_level_cm": round(
                maximum_level, 2
            ),

            "minimum_water_level_cm": round(
                minimum_level, 2
            ),

            "recovery_threshold_cm": round(
                recovery_threshold, 2
            ),

            "critical_level_cm": critical_level,

            "improvement_cm": (
                round(improvement_cm, 2)
                if improvement_cm is not None
                else None
            ),

            "improvement_percent": (
                round(improvement_percent, 2)
                if improvement_percent is not None
                else None
            ),

            "safe_reading_percent": round(
                safe_reading_percent, 2
            ),

            "readings_checked": len(recent),
            "readings_required": required_readings,

            "observation_minutes": round(
                duration, 2
            ),

            "sensor_confidence": health["confidence"],

            "critical_switch_active": critical_switch_active,

            "safety_alert": (
                critical_switch_active
                or maximum_level >= critical_level
            ),

            "verification_type": "sensor_supported_recovery",

            "physical_blockage_removal_confirmed": False,

            "timestamp": now.isoformat()
        }

        if sustained_recovery:
            result.update({
                "outcome": "verified",
                "verified": True,
                "reason": (
                    "Water levels remained below the recovery "
                    "threshold throughout the observation period"
                ),
                "recommended_action": (
                    "Close incident and continue monitoring"
                )
            })

        elif persistent_high_water:
            result.update({
                "outcome": "failed",
                "verified": False,
                "reason": (
                    "Abnormal water accumulation persists "
                    "after maintenance"
                ),
                "recommended_action": (
                    "Reopen incident for further inspection"
                )
            })

        else:
            result.update({
                "outcome": "pending",
                "verified": False,
                "reason": (
                    "Water levels have not stabilized "
                    "below the recovery threshold"
                ),
                "recommended_action": (
                    "Continue monitoring before closure"
                )
            })

        return result
    def get_status(self):
        return {
            "engine": "Sensor-Supported Recovery Engine",
            "status": "active",

            "minimum_readings": self.minimum_readings,

            "observation_minutes": (
                self.observation_minutes
            ),

            "recovery_threshold_percent": (
                self.recovery_ratio * 100
            ),

            "sensor_health_integration": True,
            "telemetry_continuity_check": True,
            "critical_safety_override": True,
            "baseline_comparison": True,
            "incident_reopening_support": True
        }