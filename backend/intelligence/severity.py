from math import isfinite

from backend.config import (
    DEFAULT_CAPACITY_CM,
    WARNING_RATIO,
    CRITICAL_RATIO,
    MODERATE_SEVERITY,
    HIGH_SEVERITY,
    CRITICAL_SEVERITY
)


class SeverityEngine:

    WEIGHTS = {
        "water_level": 0.40,
        "rate_of_rise": 0.20,
        "anomaly": 0.20,
        "network": 0.20
    }
    @staticmethod
    def clamp(value, minimum=0, maximum=100):
        return max(minimum, min(maximum, value))

    @staticmethod
    def safe_number(value, default=0.0):
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and isfinite(value)
        ):
            return float(value)

        return float(default)
    def calculate_water_risk(self, level, capacity):
        if capacity <= 0:
            return 0.0

        return self.clamp(
            level / capacity * 100
        )

    def calculate_rise_risk(self, anomaly):
        rise_rate = self.safe_number(
            anomaly.get("rise_rate_cm_min")
        )

        return self.clamp(
            max(0.0, rise_rate) * 10
        )

    def calculate_anomaly_risk(self, anomaly):
        return self.clamp(
            self.safe_number(
                anomaly.get("score")
            )
        )

    def calculate_network_risk(self, network):
        return self.clamp(
            self.safe_number(
                network.get("risk_score")
            )
        )
    @staticmethod
    def classify_severity(score):
        if score >= CRITICAL_SEVERITY:
            return "critical"

        if score >= HIGH_SEVERITY:
            return "high"

        if score >= MODERATE_SEVERITY:
            return "moderate"

        return "low"
    @staticmethod
    def recommend_action(severity, reliable, safety_alert):
        if safety_alert and not reliable:
            return (
                "Urgent independent field verification "
                "and drainage inspection"
            )

        if safety_alert:
            return "Immediate municipal field inspection"

        if not reliable:
            return "Inspect sensor and verify measurements"

        actions = {
            "critical": "Immediate municipal response",
            "high": "Prioritize drainage inspection",
            "moderate": "Monitor and schedule inspection",
            "low": "Continue routine monitoring"
        }

        return actions.get(
            severity,
            "Continue monitoring"
        )
    def calculate(
        self,
        reading,
        station,
        anomaly,
        network,
        health
    ):
        reasons = []

        level = max(
            0.0,
            self.safe_number(
                reading.get("water_level_cm")
            )
        )

        capacity = self.safe_number(
            station.get("capacity_cm"),
            DEFAULT_CAPACITY_CM
        )

        if capacity <= 0:
            capacity = DEFAULT_CAPACITY_CM

        warning_level = self.safe_number(
            station.get("warning_level_cm"),
            capacity * WARNING_RATIO
        )

        critical_level = self.safe_number(
            station.get("critical_level_cm"),
            capacity * CRITICAL_RATIO
        )

        confidence = self.clamp(
            self.safe_number(
                health.get("confidence"),
                0
            )
        )

        reliable = health.get(
            "usable_for_analysis",
            False
        )

        critical_switch = bool(
            reading.get("critical_switch", False)
        )
        safety_alert = (
            critical_switch
            or level >= critical_level
            or health.get("safety_alert", False)
        )
        water_risk = self.calculate_water_risk(
            level,
            capacity
        )

        rise_risk = self.calculate_rise_risk(
            anomaly
        )

        anomaly_risk = self.calculate_anomaly_risk(
            anomaly
        )

        network_risk = self.calculate_network_risk(
            network
        )
        if not reliable:
            water_risk = 0.0
            rise_risk = 0.0
            anomaly_risk = 0.0
            network_risk = 0.0

            reasons.append(
                "Sensor measurements require verification"
            )
        components = {
            "water_level": water_risk,
            "rate_of_rise": rise_risk,
            "anomaly": anomaly_risk,
            "network": network_risk
        }

        score = sum(
            components[name] * weight
            for name, weight in self.WEIGHTS.items()
        )
        if reliable and level >= warning_level:
            score = max(
                score,
                MODERATE_SEVERITY
            )

            reasons.append(
                "Water level exceeds warning threshold"
            )
        if reliable and rise_risk >= 50:
            reasons.append(
                "Rapid water-level increase detected"
            )
        if reliable and anomaly.get("is_anomaly", False):
            reasons.append(
                "Abnormal drainage behaviour detected"
            )
        if reliable and network.get(
            "blockage_detected",
            False
        ):
            reasons.append(
                "Connected drainage segment shows blockage evidence"
            )

            if level >= warning_level:
                score = max(
                    score,
                    HIGH_SEVERITY
                )
        if safety_alert:
            score = max(
                score,
                85.0,
                CRITICAL_SEVERITY
            )

            if critical_switch:
                reasons.append(
                    "Critical float switch activated"
                )

            if level >= critical_level:
                reasons.append(
                    "Water level exceeds critical threshold"
                )

            if not reliable:
                reasons.append(
                    "Critical warning requires independent confirmation"
                )
        score = round(
            self.clamp(score),
            2
        )

        severity = self.classify_severity(
            score
        )


        requires_alert = (
            safety_alert
            or (
                reliable
                and score >= HIGH_SEVERITY
            )
        )

        requires_maintenance = (
            not reliable
            or health.get(
                "requires_maintenance",
                False
            )
        )

        recommended_action = self.recommend_action(
            severity,
            reliable,
            safety_alert
        )

        if not reasons:
            reasons.append(
                "No significant drainage risk detected"
            )

        return {
            "station_id": reading.get("station_id"),

            "score": score,
            "level": severity,
            "confidence": round(confidence, 2),

            "assessment_status": (
                "reliable"
                if reliable
                else "unreliable_data"
            ),

            "water_level_cm": round(level, 2),
            "capacity_cm": round(capacity, 2),

            "fill_percent": round(
                level / capacity * 100,
                2
            ),

            "warning_level_cm": warning_level,
            "critical_level_cm": critical_level,

            "requires_alert": requires_alert,

            "requires_maintenance": (
                requires_maintenance
            ),

            "requires_verification": not reliable,
            "safety_alert": safety_alert,

            "suspected_segment": (
                network.get("suspected_segment")
                if reliable
                else None
            ),

            "recommended_action": recommended_action,
            "reasons": reasons,

            "components": {
                name: round(value, 2)
                for name, value in components.items()
            },

            "weights": dict(self.WEIGHTS)
        }
    def get_status(self):
        return {
            "engine": "Weighted Severity Engine",
            "status": "active",

            "weights": dict(self.WEIGHTS),

            "thresholds": {
                "low": 0,
                "moderate": MODERATE_SEVERITY,
                "high": HIGH_SEVERITY,
                "critical": CRITICAL_SEVERITY
            },

            "safety_override": True,
            "sensor_health_integration": True,
            "network_risk_integration": True
        }