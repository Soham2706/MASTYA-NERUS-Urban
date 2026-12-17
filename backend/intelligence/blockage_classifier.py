from pathlib import Path
from statistics import median
from math import isfinite

import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier

from backend.config import (
    BLOCKAGE_MODEL,
    RANDOM_STATE,
    CLASSIFICATION_CONFIDENCE,
    BLOCKAGE_THRESHOLD_CM
)

from backend.intelligence.anomaly_detection import AnomalyDetector


class BlockageClassifier:

    FEATURE_NAMES = (
        "water_level_cm",
        "deviation_cm",
        "rainfall_mm_h",
        "critical_switch",
        "sensor_confidence",
        "level_difference_cm",
        "affected_count"
    )

    VALID_LABELS = (
        "normal",
        "suspected_blockage",
        "rainfall_overload",
        "sensor_fault",
        "uncertain"
    )

    LABEL_DESCRIPTIONS = {
        "normal": "Normal drainage conditions",
        "suspected_blockage": "Possible localized drainage obstruction",
        "rainfall_overload": "Widespread rainfall-related accumulation",
        "sensor_fault": "Sensor measurements require verification",
        "uncertain": "Insufficient evidence for reliable classification"
    }

    def __init__(self, model_path=None):
        self.model_path = Path(model_path or BLOCKAGE_MODEL)
        self.model = None

        self.load_model()

    def load_model(self):
        if not self.model_path.exists():
            return False

        model = joblib.load(self.model_path)

        if not isinstance(model, RandomForestClassifier):
            raise ValueError("Invalid blockage classification model")

        if model.n_features_in_ != len(self.FEATURE_NAMES):
            raise ValueError("Classifier feature mismatch")

        if not set(model.classes_).issubset(self.VALID_LABELS):
            raise ValueError("Invalid model classification labels")

        self.model = model

        return True
    @staticmethod
    def valid_number(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and isfinite(value)
        )

    @classmethod
    def safe_number(cls, value, default=0.0):
        if cls.valid_number(value):
            return float(value)

        return float(default)

    @staticmethod
    def clamp(value, minimum=0, maximum=100):
        return max(minimum, min(maximum, value))
    def prepare_history(self, reading, history):
        current_time = AnomalyDetector.parse_timestamp(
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

            timestamp = AnomalyDetector.parse_timestamp(
                item.get("timestamp")
            )

            if timestamp is None or timestamp >= current_time:
                continue

            sequence = item.get("sequence")

            if not isinstance(sequence, int):
                continue

            valid[sequence] = item

        ordered = sorted(
            valid.values(),
            key=lambda item: AnomalyDetector.parse_timestamp(
                item["timestamp"]
            )
        )

        return ordered[-10:]

    def features(self, reading, history, health, network):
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

        rainfall = max(
            0.0,
            self.safe_number(
                reading.get("rainfall_mm_h")
            )
        )

        critical_switch = int(
            bool(reading.get("critical_switch", False))
        )

        confidence = self.clamp(
            self.safe_number(
                health.get("confidence"),
                default=0
            )
        )

        level_difference = max(
            0.0,
            self.safe_number(
                network.get("level_difference_cm")
            )
        )

        affected_count = max(
            0,
            int(self.safe_number(
                network.get("affected_count")
            ))
        )

        return [
            level,
            float(deviation),
            rainfall,
            critical_switch,
            confidence,
            level_difference,
            affected_count
        ]
    def train(self, samples, labels):
        samples = np.asarray(
            samples,
            dtype=float
        )

        labels = np.asarray(labels)

        if samples.ndim != 2:
            raise ValueError(
                "Training samples must be two-dimensional"
            )

        if samples.shape[1] != len(self.FEATURE_NAMES):
            raise ValueError("Invalid training feature count")

        if labels.ndim != 1:
            raise ValueError("Labels must be one-dimensional")

        if len(samples) != len(labels):
            raise ValueError(
                "Sample and label counts do not match"
            )

        if len(samples) < 20:
            raise ValueError("Insufficient training samples")

        if not np.isfinite(samples).all():
            raise ValueError(
                "Training samples contain invalid values"
            )

        unique_labels = set(labels.tolist())

        if not unique_labels.issubset(self.VALID_LABELS):
            raise ValueError("Unsupported classification labels")

        if len(unique_labels) < 2:
            raise ValueError(
                "At least two classification classes are required"
            )

        self.model = RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        self.model.fit(
            samples,
            labels
        )

        self.model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            self.model,
            self.model_path
        )

        return {
            "model": "Random Forest",
            "trained": True,
            "training_samples": len(samples),
            "classes": self.model.classes_.tolist(),
            "features": list(self.FEATURE_NAMES),
            "model_path": str(self.model_path)
        }
    def rule_based_prediction(
        self,
        features,
        reading,
        network
    ):
        (
            level,
            deviation,
            rainfall,
            critical_switch,
            confidence,
            level_difference,
            affected_count
        ) = features

        rainfall_available = (
            reading.get("rainfall_mm_h") is not None
        )

        blockage_detected = network.get(
            "blockage_detected",
            False
        )

        if (
            blockage_detected
            and level_difference >= BLOCKAGE_THRESHOLD_CM
        ):
            return (
                "suspected_blockage",
                "Abnormal upstream water accumulation "
                "across a connected drainage segment"
            )

        if (
            rainfall_available
            and rainfall >= 15
            and affected_count >= 2
        ):
            return (
                "rainfall_overload",
                "Heavy rainfall and elevated water levels "
                "across multiple drainage stations"
            )

        if (
            critical_switch
            or deviation > 20
            or level_difference > BLOCKAGE_THRESHOLD_CM
        ):
            return (
                "uncertain",
                "Abnormal drainage conditions require "
                "additional evidence"
            )

        return (
            "normal",
            "No significant abnormal drainage pattern detected"
        )

    def predict(self, reading, history, health, network):
        probabilities = {}
        confidence = None
        predicted_label = None
        if not health.get("usable_for_analysis", False):
            return {
                "label": "sensor_fault",
                "predicted_label": None,
                "reason": (
                    "Sensor measurements are unreliable "
                    "and require independent verification"
                ),
                "confidence": None,
                "probabilities": {},
                "method": "sensor_health_override",
                "requires_inspection": True,
                "requires_maintenance": True,
                "suspected_segment": None,
                "rainfall_available": (
                    reading.get("rainfall_mm_h") is not None
                )
            }

        features = self.features(
            reading,
            history,
            health,
            network
        )
        if self.model is not None:
            sample = np.asarray(
                [features],
                dtype=float
            )

            prediction = self.model.predict(sample)[0]

            prediction_probabilities = (
                self.model.predict_proba(sample)[0]
            )

            probabilities = {
                str(label): round(float(probability) * 100, 2)

                for label, probability in zip(
                    self.model.classes_,
                    prediction_probabilities
                )
            }

            predicted_label = str(prediction)

            confidence = float(
                max(prediction_probabilities)
            )

            method = "random_forest"

            if confidence < CLASSIFICATION_CONFIDENCE:
                label = "uncertain"

                reason = (
                    "Model confidence is below "
                    "the classification threshold"
                )

            else:
                label = predicted_label

                reason = self.LABEL_DESCRIPTIONS.get(
                    label,
                    "Unknown drainage condition"
                )
        else:
            label, reason = self.rule_based_prediction(
                features,
                reading,
                network
            )

            method = "rule_based"
        if label == "suspected_blockage":
            if not network.get("blockage_detected", False):
                label = "uncertain"

                reason = (
                    "Possible blockage predicted, but "
                    "connected-station evidence is insufficient"
                )

        if label == "rainfall_overload":
            if reading.get("rainfall_mm_h") is None:
                label = "uncertain"

                reason = (
                    "Rainfall measurements are unavailable"
                )

        if label == "normal":
            if health.get("safety_alert", False):
                label = "uncertain"

                reason = (
                    "Critical water-level warning requires "
                    "independent field inspection"
                )

            elif network.get("blockage_detected", False):
                label = "uncertain"

                reason = (
                    "Network blockage evidence conflicts "
                    "with normal classification"
                )


        return {
            "label": label,
            "predicted_label": predicted_label,
            "reason": reason,

            "confidence": (
                round(confidence * 100, 2)
                if confidence is not None
                else None
            ),

            "probabilities": probabilities,
            "method": method,

            "requires_inspection": (
                label != "normal"
            ),

            "requires_maintenance": (
                label == "sensor_fault"
                or health.get("requires_maintenance", False)
            ),

            "suspected_segment": (
                network.get("suspected_segment")
                if label == "suspected_blockage"
                else None
            ),

            "rainfall_available": (
                reading.get("rainfall_mm_h") is not None
            ),

            "features": {
                name: round(float(value), 2)

                for name, value in zip(
                    self.FEATURE_NAMES,
                    features
                )
            }
        }
    def get_status(self):
        return {
            "model": "Random Forest",
            "trained": self.model is not None,

            "mode": (
                "machine_learning"
                if self.model is not None
                else "rule_based"
            ),

            "classes": (
                self.model.classes_.tolist()
                if self.model is not None
                else list(self.VALID_LABELS)
            ),

            "features": list(self.FEATURE_NAMES),
            "feature_count": len(self.FEATURE_NAMES),

            "confidence_threshold": (
                CLASSIFICATION_CONFIDENCE * 100
            ),

            "model_path": str(self.model_path)
        }