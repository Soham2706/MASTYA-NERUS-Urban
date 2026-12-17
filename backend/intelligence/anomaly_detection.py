from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from statistics import median

import joblib
import numpy as np

from sklearn.ensemble import IsolationForest

from backend.config import ANOMALY_MODEL, RANDOM_STATE


class AnomalyDetector:

    FEATURE_NAMES = (
        "water_level_cm",
        "deviation_cm",
        "rise_rate_cm_min",
        "rainfall_mm_h"
    )

    def __init__(self, model_path=None):
        self.model_path = Path(model_path or ANOMALY_MODEL)
        self.model = None

        self.load_model()
    def load_model(self):
        if not self.model_path.exists():
            return False

        model = joblib.load(self.model_path)

        if not isinstance(model, IsolationForest):
            raise ValueError("Invalid anomaly detection model")

        if model.n_features_in_ != len(self.FEATURE_NAMES):
            raise ValueError("Anomaly model feature mismatch")

        self.model = model

        return True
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
    def clamp(value, minimum=0, maximum=100):
        return max(minimum, min(maximum, value))

    def prepare_history(self, reading, history):
        current_time = self.parse_timestamp(
            reading.get("timestamp")
        )

        if current_time is None:
            return []

        valid = {}

        for item in history:

            if item.get("station_id") != reading.get("station_id"):
                continue

            if item.get("source") != reading.get("source"):
                continue

            if item.get("sequence") == reading.get("sequence"):
                continue

            if item.get("sensor_status", "OK") != "OK":
                continue

            level = item.get("water_level_cm")

            if not self.valid_number(level) or level < 0:
                continue

            timestamp = self.parse_timestamp(
                item.get("timestamp")
            )

            if timestamp is None or timestamp >= current_time:
                continue

            valid[item["sequence"]] = item

        ordered = sorted(
            valid.values(),
            key=lambda item: self.parse_timestamp(
                item["timestamp"]
            )
        )

        return ordered[-10:]
    def features(self, reading, history):
        level = float(reading["water_level_cm"])

        if not isfinite(level) or level < 0:
            raise ValueError("Invalid water-level measurement")

        previous = self.prepare_history(
            reading,
            history
        )

        baseline = (
            median([
                item["water_level_cm"]
                for item in previous
            ])
            if previous
            else level
        )

        deviation = level - baseline
        rise_rate = 0.0

        if previous:
            last = previous[-1]

            previous_time = self.parse_timestamp(
                last["timestamp"]
            )

            current_time = self.parse_timestamp(
                reading["timestamp"]
            )

            if previous_time and current_time:
                elapsed_minutes = (
                    current_time - previous_time
                ).total_seconds() / 60

                if elapsed_minutes > 0:
                    rise_rate = (
                        level - last["water_level_cm"]
                    ) / elapsed_minutes

        rainfall = reading.get("rainfall_mm_h")

        if not self.valid_number(rainfall):
            rainfall = 0.0

        rainfall = max(0.0, float(rainfall))

        return [
            level,
            float(deviation),
            float(rise_rate),
            rainfall
        ]

    def train(self, samples):
        samples = np.asarray(
            samples,
            dtype=float
        )

        if samples.ndim != 2:
            raise ValueError("Training samples must be two-dimensional")

        if samples.shape[1] != len(self.FEATURE_NAMES):
            raise ValueError("Invalid training feature count")

        if len(samples) < 20:
            raise ValueError("Insufficient training samples")

        if not np.isfinite(samples).all():
            raise ValueError("Training samples contain invalid values")

        self.model = IsolationForest(
            n_estimators=100,
            contamination=0.05,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        self.model.fit(samples)

        self.model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            self.model,
            self.model_path
        )

        return {
            "model": "Isolation Forest",
            "trained": True,
            "training_samples": len(samples),
            "features": list(self.FEATURE_NAMES),
            "model_path": str(self.model_path)
        }
    def detect(self, reading, history, health=None):
        reasons = []

        if health is not None:
            if not health.get("usable_for_analysis", True):
                return {
                    "is_anomaly": False,
                    "score": 0.0,
                    "water_level_cm": reading.get(
                        "water_level_cm"
                    ),
                    "deviation_cm": 0.0,
                    "rise_rate_cm_min": 0.0,
                    "rainfall_mm_h": reading.get(
                        "rainfall_mm_h"
                    ),
                    "ml_anomaly": False,
                    "decision_score": None,
                    "reasons": [
                        "Unreliable sensor data excluded from anomaly detection"
                    ],
                    "method": "skipped",
                    "status": "unreliable_data"
                }

        features = self.features(
            reading,
            history
        )

        level, deviation, rise_rate, rainfall = features
        if deviation > 20:
            reasons.append(
                "Unusual water accumulation detected"
            )

        if rise_rate > 5:
            reasons.append(
                "Rapid water-level rise detected"
            )

        if deviation < -30:
            reasons.append(
                "Sudden water-level reduction detected"
            )
        ml_anomaly = False
        decision_score = None
        method = "rule_based"

        if self.model is not None:
            sample = np.asarray(
                [features],
                dtype=float
            )

            prediction = self.model.predict(sample)[0]

            decision_score = float(
                self.model.decision_function(sample)[0]
            )

            ml_anomaly = bool(prediction == -1)

            method = "isolation_forest"

            if ml_anomaly:
                reasons.append(
                    "Isolation Forest detected abnormal behaviour"
                )
        deviation_score = max(
            0.0,
            deviation
        ) * 2

        rise_score = max(
            0.0,
            rise_rate
        ) * 5

        score = self.clamp(
            deviation_score + rise_score
        )

        if ml_anomaly and (deviation > 0 or rise_rate > 0):
            score = max(score, 60.0)
        return {
            "is_anomaly": bool(reasons),
            "score": round(float(score), 2),
            "water_level_cm": round(level, 2),
            "deviation_cm": round(deviation, 2),
            "rise_rate_cm_min": round(rise_rate, 2),
            "rainfall_mm_h": round(rainfall, 2),
            "ml_anomaly": ml_anomaly,

            "decision_score": (
                round(decision_score, 4)
                if decision_score is not None
                else None
            ),

            "reasons": reasons,
            "method": method,
            "status": "analyzed"
        }
    def get_status(self):
        return {
            "model": "Isolation Forest",
            "trained": self.model is not None,

            "mode": (
                "machine_learning"
                if self.model is not None
                else "rule_based"
            ),

            "features": list(self.FEATURE_NAMES),
            "feature_count": len(self.FEATURE_NAMES),
            "model_path": str(self.model_path)
        }