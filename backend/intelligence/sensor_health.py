from datetime import datetime, timezone
from math import isfinite
from statistics import median

from backend.config import (
    DEFAULT_CAPACITY_CM,
    REPORTING_INTERVAL,
    CRITICAL_RATIO,
    LOW_BATTERY_THRESHOLD,
    CRITICAL_BATTERY_THRESHOLD,
    WEAK_SIGNAL_THRESHOLD,
    CRITICAL_SIGNAL_THRESHOLD,
    STALE_MULTIPLIER,
    MIN_SENSOR_CONFIDENCE
)


class SensorHealth:

    def __init__(
        self,
        filter_window=5,
        stuck_window=10,
        stuck_tolerance_cm=0.1
    ):
        self.filter_window = filter_window
        self.stuck_window = stuck_window
        self.stuck_tolerance_cm = stuck_tolerance_cm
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
    def is_valid_number(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and isfinite(value)
        )

    @staticmethod
    def add_issue(
        issues,
        code,
        message,
        severity,
        penalty
    ):
        issues.append({
            "code": code,
            "message": message,
            "severity": severity,
            "penalty": penalty
        })
    def prepare_history(self, reading, history):
        current_time = self.parse_timestamp(
            reading.get("timestamp")
        )

        valid = {}

        for item in history:
            if item.get("station_id") != reading.get("station_id"):
                continue

            if item.get("source") != reading.get("source"):
                continue

            if item.get("sensor_status", "OK") != "OK":
                continue

            level = item.get("water_level_cm")

            if not self.is_valid_number(level) or level < 0:
                continue

            timestamp = self.parse_timestamp(
                item.get("timestamp")
            )

            if timestamp is None:
                continue

            if current_time and timestamp > current_time:
                continue

            sequence = item.get("sequence")

            if not isinstance(sequence, int):
                continue

            valid[sequence] = item

        return sorted(
            valid.values(),
            key=lambda item: self.parse_timestamp(
                item["timestamp"]
            )
        )

    def filter_water_level(self, reading, history):
        level = reading.get("water_level_cm")

        if not self.is_valid_number(level) or level < 0:
            return None

        previous = [
            item["water_level_cm"]
            for item in history
            if item.get("sequence") != reading.get("sequence")
        ]

        values = (
            previous[-(self.filter_window - 1):]
            if self.filter_window > 1
            else []
        )

        values.append(level)

        return round(median(values), 2)
    def calculate_packet_loss(self, history):
        sequences = sorted({
            item["sequence"]
            for item in history
            if isinstance(item.get("sequence"), int)
        })

        received = len(sequences)

        if received < 2:
            return {
                "received_packets": received,
                "expected_packets": received,
                "lost_packets": 0,
                "loss_percent": 0.0
            }

        expected = sequences[-1] - sequences[0] + 1
        lost = max(0, expected - received)

        loss_percent = (
            lost / expected * 100
            if expected > 0
            else 0
        )

        return {
            "received_packets": received,
            "expected_packets": expected,
            "lost_packets": lost,
            "loss_percent": round(loss_percent, 2)
        }

    def evaluate(self, reading, history, station):
        issues = []
        now = datetime.now(timezone.utc)

        station_id = reading.get("station_id")

        capacity = station.get(
            "capacity_cm",
            DEFAULT_CAPACITY_CM
        )

        critical_level = station.get(
            "critical_level_cm",
            capacity * CRITICAL_RATIO
        )

        interval = station.get(
            "reporting_interval_sec",
            REPORTING_INTERVAL
        )

        level = reading.get("water_level_cm")
        battery = reading.get("battery_percent")
        rssi = reading.get("rssi_dbm")
        switch = bool(reading.get("critical_switch", False))

        timestamp = self.parse_timestamp(
            reading.get("timestamp")
        )

        history = self.prepare_history(
            reading,
            history
        )
        valid_level = (
            self.is_valid_number(level)
            and level >= 0
        )

        if not valid_level:
            self.add_issue(
                issues,
                "INVALID_LEVEL",
                "Invalid water-level measurement",
                "critical",
                100
            )

        elif level > capacity * 1.5:
            self.add_issue(
                issues,
                "OUT_OF_RANGE",
                "Water level exceeds configured sensor range",
                "critical",
                60
            )

        if reading.get("sensor_status", "OK") != "OK":
            self.add_issue(
                issues,
                "DEVICE_FAULT",
                "Sensor reported a hardware fault",
                "critical",
                70
            )

        if (
            not self.is_valid_number(battery)
            or not 0 <= battery <= 100
        ):
            self.add_issue(
                issues,
                "INVALID_BATTERY",
                "Invalid battery measurement",
                "warning",
                15
            )

        elif battery <= CRITICAL_BATTERY_THRESHOLD:
            self.add_issue(
                issues,
                "CRITICAL_BATTERY",
                "Sensor battery critically low",
                "critical",
                30
            )

        elif battery <= LOW_BATTERY_THRESHOLD:
            self.add_issue(
                issues,
                "LOW_BATTERY",
                "Sensor battery requires replacement",
                "warning",
                15
            )
        if self.is_valid_number(rssi):

            if rssi <= CRITICAL_SIGNAL_THRESHOLD:
                self.add_issue(
                    issues,
                    "CRITICAL_SIGNAL",
                    "Very weak LoRa signal",
                    "critical",
                    25
                )

            elif rssi <= WEAK_SIGNAL_THRESHOLD:
                self.add_issue(
                    issues,
                    "WEAK_SIGNAL",
                    "Weak LoRa signal",
                    "warning",
                    10
                )
        age_seconds = None

        if timestamp is None:
            self.add_issue(
                issues,
                "INVALID_TIMESTAMP",
                "Invalid sensor timestamp",
                "critical",
                60
            )

        else:
            age_seconds = (
                now - timestamp
            ).total_seconds()

            if age_seconds < -30:
                self.add_issue(
                    issues,
                    "FUTURE_TIMESTAMP",
                    "Sensor clock is ahead of server time",
                    "critical",
                    60
                )

            elif age_seconds > interval * STALE_MULTIPLIER:
                self.add_issue(
                    issues,
                    "STALE_TELEMETRY",
                    "Sensor telemetry is outdated",
                    "critical",
                    60
                )
        recent = history[-self.stuck_window:]

        if len(recent) >= self.stuck_window:
            levels = [
                item["water_level_cm"]
                for item in recent
            ]

            variation = max(levels) - min(levels)

            if variation <= self.stuck_tolerance_cm:
                self.add_issue(
                    issues,
                    "POSSIBLE_STUCK_SENSOR",
                    "Sensor readings show unusually low variation",
                    "warning",
                    20
                )
        previous = [
            item
            for item in history
            if item.get("sequence") != reading.get("sequence")
        ]

        if valid_level and previous and timestamp:
            last = previous[-1]

            last_time = self.parse_timestamp(
                last["timestamp"]
            )

            elapsed = (
                timestamp - last_time
            ).total_seconds()

            difference = abs(
                level - last["water_level_cm"]
            )

            if (
                0 < elapsed <= interval * 2
                and difference > capacity * 0.5
            ):
                self.add_issue(
                    issues,
                    "SUDDEN_LEVEL_CHANGE",
                    "Sudden water-level change requires confirmation",
                    "warning",
                    15
                )
        if valid_level:
            tolerance = 5.0

            if switch and level < critical_level - tolerance:
                self.add_issue(
                    issues,
                    "FLOAT_SWITCH_MISMATCH",
                    "Float switch indicates high water but ultrasonic reading is low",
                    "critical",
                    40
                )

            elif (
                not switch
                and level > critical_level + tolerance
            ):
                self.add_issue(
                    issues,
                    "FLOAT_SWITCH_MISMATCH",
                    "Ultrasonic reading is high but float switch is inactive",
                    "critical",
                    40
                )
        packet_loss = self.calculate_packet_loss(history)

        if packet_loss["loss_percent"] > 30:
            self.add_issue(
                issues,
                "HIGH_PACKET_LOSS",
                "Significant telemetry packet loss",
                "warning",
                20
            )

        elif packet_loss["loss_percent"] > 10:
            self.add_issue(
                issues,
                "PACKET_LOSS",
                "Intermittent telemetry packet loss",
                "warning",
                10
            )

        total_penalty = sum(
            issue["penalty"]
            for issue in issues
        )

        confidence = max(
            0,
            min(100, 100 - total_penalty)
        )

        issue_codes = {
            issue["code"]
            for issue in issues
        }

        blocking_issues = {
            "INVALID_LEVEL",
            "OUT_OF_RANGE",
            "DEVICE_FAULT",
            "INVALID_TIMESTAMP",
            "FUTURE_TIMESTAMP",
            "STALE_TELEMETRY",
            "FLOAT_SWITCH_MISMATCH"
        }

        usable = (
            confidence >= MIN_SENSOR_CONFIDENCE
            and not issue_codes.intersection(blocking_issues)
        )
        safety_alert = (
            switch
            or (
                valid_level
                and level >= critical_level
            )
        )

        if "STALE_TELEMETRY" in issue_codes:
            status = "stale"

        elif not usable:
            status = "faulty"

        elif confidence >= 90:
            status = "healthy"

        elif confidence >= 75:
            status = "warning"

        else:
            status = "degraded"

        if confidence >= 85:
            confidence_label = "high"

        elif confidence >= 60:
            confidence_label = "moderate"

        elif confidence >= 30:
            confidence_label = "low"

        else:
            confidence_label = "unreliable"

        if safety_alert and not usable:
            recommendation = (
                "Urgent independent field verification"
            )

        elif safety_alert:
            recommendation = (
                "Immediate drainage inspection"
            )

        elif not usable:
            recommendation = (
                "Inspect and recalibrate sensor"
            )

        elif issues:
            recommendation = (
                "Schedule sensor maintenance"
            )

        else:
            recommendation = (
                "Continue normal monitoring"
            )

        return {
            "station_id": station_id,
            "status": status,
            "confidence": confidence,
            "confidence_label": confidence_label,

            "raw_water_level_cm": (
                level if valid_level else None
            ),

            "filtered_water_level_cm": (
                self.filter_water_level(reading, history)
                if usable
                else None
            ),

            "battery_percent": battery,
            "rssi_dbm": rssi,

            "age_seconds": (
                round(age_seconds, 2)
                if age_seconds is not None
                else None
            ),

            "packet_loss": packet_loss,
            "issues": issues,
            "issue_count": len(issues),
            "usable_for_analysis": usable,
            "requires_maintenance": bool(issues),
            "safety_alert": safety_alert,
            "recommendation": recommendation,
            "evaluated_at": now.isoformat()
        }
    def network_health(self, stations, readings):
        latest = {
            item["station_id"]: item
            for item in readings
        }

        results = []

        summary = {
            "total": 0,
            "healthy": 0,
            "warning": 0,
            "degraded": 0,
            "faulty": 0,
            "stale": 0,
            "offline": 0
        }

        for station in stations:

            if not station.get("active", True):
                continue

            sid = station["station_id"]

            summary["total"] += 1

            reading = latest.get(sid)

            if reading is None:
                result = {
                    "station_id": sid,
                    "status": "offline",
                    "confidence": 0,
                    "usable_for_analysis": False,
                    "requires_maintenance": True,
                    "safety_alert": False,
                    "recommendation": (
                        "No telemetry received"
                    )
                }

            else:
                result = self.evaluate(
                    reading,
                    [reading],
                    station
                )

            summary[result["status"]] += 1
            results.append(result)

        if summary["total"] == 0:
            network_status = "unavailable"

        elif summary["healthy"] == summary["total"]:
            network_status = "healthy"

        elif (
            summary["faulty"]
            + summary["offline"]
            + summary["stale"]
        ) > 0:
            network_status = "degraded"

        else:
            network_status = "warning"

        return {
            "network_status": network_status,
            "summary": summary,
            "stations": results,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat()
        }