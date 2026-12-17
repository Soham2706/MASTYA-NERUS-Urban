import argparse
import json
import logging

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from backend.config import (
    DATASET_PATH,
    MODEL_DIR,
    ANOMALY_MODEL,
    BLOCKAGE_MODEL,
    RANDOM_STATE,
    CLASSIFICATION_CONFIDENCE
)

from backend.intelligence.anomaly_detection import (
    AnomalyDetector
)

from backend.intelligence.blockage_classifier import (
    BlockageClassifier
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("MATSYA-Training")

DEFAULT_TEST_SIZE = 0.20

EVALUATION_REPORT_PATH = (
    MODEL_DIR / "evaluation_report.json"
)

ANOMALY_FEATURES = list(
    AnomalyDetector.FEATURE_NAMES
)

CLASSIFIER_FEATURES = list(
    BlockageClassifier.FEATURE_NAMES
)

CLASS_LABELS = list(
    BlockageClassifier.VALID_LABELS
)

REQUIRED_COLUMNS = list(
    dict.fromkeys(
        ANOMALY_FEATURES
        + CLASSIFIER_FEATURES
        + ["label"]
    )
)
class ModelTrainer:

    def __init__(
        self,
        dataset_path=DATASET_PATH,
        anomaly_model_path=ANOMALY_MODEL,
        blockage_model_path=BLOCKAGE_MODEL,
        report_path=EVALUATION_REPORT_PATH,
        test_size=DEFAULT_TEST_SIZE,
        seed=RANDOM_STATE
    ):
        if not 0.10 <= test_size <= 0.40:
            raise ValueError(
                "Test size must be between 0.10 and 0.40"
            )

        if seed < 0:
            raise ValueError(
                "Random seed must be non-negative"
            )

        self.dataset_path = Path(
            dataset_path
        )

        self.anomaly_model_path = Path(
            anomaly_model_path
        )

        self.blockage_model_path = Path(
            blockage_model_path
        )

        self.report_path = Path(
            report_path
        )

        self.test_size = test_size

        self.seed = seed

        self.dataset = None

        self.train_data = None

        self.test_data = None

        self.anomaly_detector = None

        self.blockage_classifier = None

        self.evaluation = {}

    @staticmethod
    def utc_now():
        return datetime.now(
            timezone.utc
        ).isoformat()

    @staticmethod
    def rounded(value):
        return round(
            float(value),
            6
        )
    def load_dataset(self):

        if not self.dataset_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {self.dataset_path}. "
                "Run python -m simulation.generate_dataset first."
            )

        dataset = pd.read_csv(
            self.dataset_path
        )

        self.validate_dataset(
            dataset
        )

        original_size = len(dataset)

        dataset = dataset.drop_duplicates(
            subset=REQUIRED_COLUMNS
        ).reset_index(drop=True)

        removed = original_size - len(dataset)

        if removed:
            logger.warning(
                "Removed %s duplicate observations",
                removed
            )

        self.validate_dataset(
            dataset
        )

        self.dataset = dataset

        logger.info(
            "Dataset loaded | Observations: %s",
            len(dataset)
        )

        return dataset
    @staticmethod
    def validate_dataset(dataset):

        if dataset.empty:
            raise ValueError(
                "Training dataset is empty"
            )

        missing_columns = set(
            REQUIRED_COLUMNS
        ) - set(dataset.columns)

        if missing_columns:
            raise ValueError(
                f"Missing dataset columns: "
                f"{sorted(missing_columns)}"
            )

        if dataset[
            REQUIRED_COLUMNS
        ].isnull().any().any():

            raise ValueError(
                "Dataset contains missing values"
            )

        numeric_columns = [
            column
            for column in REQUIRED_COLUMNS
            if column != "label"
        ]

        numeric_data = dataset[
            numeric_columns
        ].to_numpy(dtype=float)

        if not np.isfinite(
            numeric_data
        ).all():

            raise ValueError(
                "Dataset contains non-finite values"
            )

        actual_labels = set(
            dataset["label"].unique()
        )

        if actual_labels != set(CLASS_LABELS):
            raise ValueError(
                "Dataset must contain all supported classes. "
                f"Found: {sorted(actual_labels)}"
            )

        counts = dataset[
            "label"
        ].value_counts()

        for label in CLASS_LABELS:

            if counts.get(label, 0) < 30:
                raise ValueError(
                    f"Insufficient observations for {label}. "
                    "At least 30 are required."
                )

        if not dataset["critical_switch"].isin(
            [0, 1]
        ).all():

            raise ValueError(
                "Critical switch values must be 0 or 1"
            )

        if not dataset["sensor_confidence"].between(
            0, 100
        ).all():

            raise ValueError(
                "Sensor confidence must be between 0 and 100"
            )

        if not dataset["affected_count"].between(
            0, 6
        ).all():

            raise ValueError(
                "Affected count must be between 0 and 6"
            )

        affected = dataset[
            "affected_count"
        ].to_numpy(dtype=float)

        if not np.equal(
            affected,
            np.floor(affected)
        ).all():

            raise ValueError(
                "Affected count must contain integers"
            )

        for column in (
            "water_level_cm",
            "rainfall_mm_h",
            "level_difference_cm"
        ):
            if (dataset[column] < 0).any():
                raise ValueError(
                    f"Negative values detected in {column}"
                )

        return True

    def split_dataset(self):

        if self.dataset is None:
            raise RuntimeError(
                "Load the dataset before splitting"
            )

        self.train_data, self.test_data = train_test_split(
            self.dataset,
            test_size=self.test_size,
            random_state=self.seed,
            stratify=self.dataset["label"]
        )

        self.train_data = (
            self.train_data.reset_index(drop=True)
        )

        self.test_data = (
            self.test_data.reset_index(drop=True)
        )

        normal_count = int(
            (
                self.train_data["label"] == "normal"
            ).sum()
        )

        if normal_count < 20:
            raise ValueError(
                "Insufficient normal observations "
                "for Isolation Forest training"
            )

        logger.info(
            "Dataset split | Training: %s | Testing: %s",
            len(self.train_data),
            len(self.test_data)
        )

        logger.info(
            "Normal training observations: %s",
            normal_count
        )

        return self.train_data, self.test_data
    def train_anomaly_model(self):

        if self.train_data is None:
            raise RuntimeError(
                "Split the dataset before training"
            )

        logger.info(
            "Training Isolation Forest"
        )

        normal_data = self.train_data[
            self.train_data["label"] == "normal"
        ]

        samples = normal_data[
            ANOMALY_FEATURES
        ].to_numpy(dtype=float)

        self.anomaly_model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.anomaly_detector = AnomalyDetector(
            model_path=self.anomaly_model_path
        )

        training_result = (
            self.anomaly_detector.train(samples)
        )

        logger.info(
            "Isolation Forest training completed"
        )

        return training_result
    def evaluate_anomaly_model(self):

        if (
            self.anomaly_detector is None
            or self.anomaly_detector.model is None
        ):
            raise RuntimeError(
                "Anomaly model has not been trained"
            )

        model = self.anomaly_detector.model

        samples = self.test_data[
            ANOMALY_FEATURES
        ].to_numpy(dtype=float)

        y_true = (
            self.test_data["label"] != "normal"
        ).astype(int).to_numpy()

        raw_predictions = model.predict(
            samples
        )

        y_pred = (
            raw_predictions == -1
        ).astype(int)
        anomaly_scores = -model.decision_function(
            samples
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )

        tn, fp, fn, tp = matrix.ravel()

        false_positive_rate = (
            fp / (fp + tn)
            if fp + tn > 0
            else 0.0
        )

        false_negative_rate = (
            fn / (fn + tp)
            if fn + tp > 0
            else 0.0
        )

        per_class_detection = {}

        labels = self.test_data[
            "label"
        ].to_numpy()

        for label in CLASS_LABELS:

            mask = labels == label

            detection_rate = (
                float(y_pred[mask].mean())
                if mask.any()
                else 0.0
            )

            per_class_detection[label] = {
                "samples": int(mask.sum()),

                "outlier_rate": self.rounded(
                    detection_rate
                )
            }

        result = {
            "model": "Isolation Forest",

            "evaluation_scope": (
                "raw_model_on_held_out_synthetic_features"
            ),

            "training_samples": int(
                (
                    self.train_data["label"] == "normal"
                ).sum()
            ),

            "testing_samples": len(
                self.test_data
            ),

            "features": ANOMALY_FEATURES,

            "accuracy": self.rounded(
                accuracy_score(y_true, y_pred)
            ),

            "balanced_accuracy": self.rounded(
                balanced_accuracy_score(y_true, y_pred)
            ),

            "precision": self.rounded(
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )
            ),

            "recall": self.rounded(
                recall_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )
            ),

            "f1_score": self.rounded(
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )
            ),

            "roc_auc": self.rounded(
                roc_auc_score(
                    y_true,
                    anomaly_scores
                )
            ),

            "false_positive_rate": self.rounded(
                false_positive_rate
            ),

            "false_negative_rate": self.rounded(
                false_negative_rate
            ),

            "confusion_matrix": {
                "labels": ["normal", "non_normal"],

                "matrix": matrix.tolist(),

                "true_negative": int(tn),

                "false_positive": int(fp),

                "false_negative": int(fn),

                "true_positive": int(tp)
            },

            "per_class_outlier_detection": (
                per_class_detection
            ),

            "classification_report": (
                classification_report(
                    y_true,
                    y_pred,
                    labels=[0, 1],
                    target_names=[
                        "normal",
                        "non_normal"
                    ],
                    output_dict=True,
                    zero_division=0
                )
            ),

            "model_path": str(
                self.anomaly_model_path
            )
        }

        self.evaluation[
            "anomaly_detection"
        ] = result

        logger.info(
            "Isolation Forest evaluation completed | "
            "F1: %.4f | ROC-AUC: %.4f",

            result["f1_score"],

            result["roc_auc"]
        )

        return result
    def train_blockage_model(self):

        if self.train_data is None:
            raise RuntimeError(
                "Split the dataset before training"
            )

        logger.info(
            "Training Random Forest classifier"
        )

        samples = self.train_data[
            CLASSIFIER_FEATURES
        ].to_numpy(dtype=float)

        labels = self.train_data[
            "label"
        ].to_numpy()

        self.blockage_model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.blockage_classifier = BlockageClassifier(
            model_path=self.blockage_model_path
        )

        training_result = (
            self.blockage_classifier.train(
                samples,
                labels
            )
        )

        logger.info(
            "Random Forest training completed"
        )

        return training_result
    def evaluate_blockage_model(self):

        if (
            self.blockage_classifier is None
            or self.blockage_classifier.model is None
        ):
            raise RuntimeError(
                "Blockage model has not been trained"
            )

        model = self.blockage_classifier.model

        samples = self.test_data[
            CLASSIFIER_FEATURES
        ].to_numpy(dtype=float)

        y_true = self.test_data[
            "label"
        ].to_numpy()
        y_pred = model.predict(
            samples
        )

        probabilities = model.predict_proba(
            samples
        )

        confidence = probabilities.max(
            axis=1
        )
        guarded_predictions = np.where(
            confidence >= CLASSIFICATION_CONFIDENCE,
            y_pred,
            "uncertain"
        )

        low_confidence_mask = (
            confidence < CLASSIFICATION_CONFIDENCE
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=CLASS_LABELS
        )

        guarded_matrix = confusion_matrix(
            y_true,
            guarded_predictions,
            labels=CLASS_LABELS
        )

        feature_importance = {
            feature: self.rounded(importance)

            for feature, importance in zip(
                CLASSIFIER_FEATURES,
                model.feature_importances_
            )
        }

        feature_importance = dict(
            sorted(
                feature_importance.items(),
                key=lambda item: item[1],
                reverse=True
            )
        )

        result = {
            "model": "Random Forest",

            "evaluation_scope": (
                "raw_model_and_confidence_threshold_"
                "on_held_out_synthetic_features"
            ),

            "training_samples": len(
                self.train_data
            ),

            "testing_samples": len(
                self.test_data
            ),

            "features": CLASSIFIER_FEATURES,

            "classes": CLASS_LABELS,

            "accuracy": self.rounded(
                accuracy_score(y_true, y_pred)
            ),

            "balanced_accuracy": self.rounded(
                balanced_accuracy_score(y_true, y_pred)
            ),

            "macro_precision": self.rounded(
                precision_score(
                    y_true,
                    y_pred,
                    labels=CLASS_LABELS,
                    average="macro",
                    zero_division=0
                )
            ),

            "macro_recall": self.rounded(
                recall_score(
                    y_true,
                    y_pred,
                    labels=CLASS_LABELS,
                    average="macro",
                    zero_division=0
                )
            ),

            "macro_f1_score": self.rounded(
                f1_score(
                    y_true,
                    y_pred,
                    labels=CLASS_LABELS,
                    average="macro",
                    zero_division=0
                )
            ),

            "weighted_f1_score": self.rounded(
                f1_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),

            "average_prediction_confidence": (
                self.rounded(confidence.mean())
            ),

            "confidence_threshold": (
                CLASSIFICATION_CONFIDENCE
            ),

            "low_confidence_predictions": int(
                low_confidence_mask.sum()
            ),

            "low_confidence_rate": self.rounded(
                low_confidence_mask.mean()
            ),

            "threshold_adjusted_accuracy": self.rounded(
                accuracy_score(
                    y_true,
                    guarded_predictions
                )
            ),

            "threshold_adjusted_macro_f1": self.rounded(
                f1_score(
                    y_true,
                    guarded_predictions,
                    labels=CLASS_LABELS,
                    average="macro",
                    zero_division=0
                )
            ),

            "confusion_matrix": {
                "labels": CLASS_LABELS,

                "matrix": matrix.tolist()
            },

            "threshold_adjusted_confusion_matrix": {
                "labels": CLASS_LABELS,

                "matrix": guarded_matrix.tolist()
            },

            "classification_report": (
                classification_report(
                    y_true,
                    y_pred,
                    labels=CLASS_LABELS,
                    output_dict=True,
                    zero_division=0
                )
            ),

            "feature_importance": (
                feature_importance
            ),

            "model_path": str(
                self.blockage_model_path
            )
        }

        self.evaluation[
            "blockage_classification"
        ] = result

        logger.info(
            "Random Forest evaluation completed | "
            "Accuracy: %.4f | Macro F1: %.4f",

            result["accuracy"],

            result["macro_f1_score"]
        )

        return result
    def verify_saved_models(self):

        if not self.anomaly_model_path.is_file():
            raise FileNotFoundError(
                "Saved anomaly model not found"
            )

        if not self.blockage_model_path.is_file():
            raise FileNotFoundError(
                "Saved blockage model not found"
            )

        anomaly = AnomalyDetector(
            model_path=self.anomaly_model_path
        )

        classifier = BlockageClassifier(
            model_path=self.blockage_model_path
        )

        if anomaly.model is None:
            raise RuntimeError(
                "Unable to reload saved anomaly model"
            )

        if classifier.model is None:
            raise RuntimeError(
                "Unable to reload saved blockage model"
            )

        anomaly_samples = self.test_data[
            ANOMALY_FEATURES
        ].head(10).to_numpy(dtype=float)

        classifier_samples = self.test_data[
            CLASSIFIER_FEATURES
        ].head(10).to_numpy(dtype=float)

        original_anomaly = (
            self.anomaly_detector.model.predict(
                anomaly_samples
            )
        )

        reloaded_anomaly = anomaly.model.predict(
            anomaly_samples
        )

        original_classifier = (
            self.blockage_classifier.model.predict(
                classifier_samples
            )
        )

        reloaded_classifier = classifier.model.predict(
            classifier_samples
        )

        if not np.array_equal(
            original_anomaly,
            reloaded_anomaly
        ):
            raise RuntimeError(
                "Anomaly model reload verification failed"
            )

        if not np.array_equal(
            original_classifier,
            reloaded_classifier
        ):
            raise RuntimeError(
                "Blockage model reload verification failed"
            )

        logger.info(
            "Both saved models successfully reloaded"
        )

        return {
            "anomaly_model_verified": True,

            "blockage_model_verified": True,

            "anomaly_model_size_bytes": (
                self.anomaly_model_path.stat().st_size
            ),

            "blockage_model_size_bytes": (
                self.blockage_model_path.stat().st_size
            )
        }
    def build_report(self, verification):

        return {
            "project": "MATSYA NEREUS Urban",

            "report_type": "model_evaluation",

            "dataset_type": "synthetic",

            "field_validated": False,

            "dataset": {
                "path": str(
                    self.dataset_path
                ),

                "total_samples": len(
                    self.dataset
                ),

                "training_samples": len(
                    self.train_data
                ),

                "testing_samples": len(
                    self.test_data
                ),

                "test_size": self.test_size,

                "split_random_seed": self.seed,

                "model_random_seed": RANDOM_STATE,

                "class_distribution": {
                    str(label): int(count)

                    for label, count in self.dataset[
                        "label"
                    ].value_counts().items()
                },

                "training_class_distribution": {
                    str(label): int(count)

                    for label, count in self.train_data[
                        "label"
                    ].value_counts().items()
                },

                "testing_class_distribution": {
                    str(label): int(count)

                    for label, count in self.test_data[
                        "label"
                    ].value_counts().items()
                }
            },

            "models": self.evaluation,

            "model_verification": verification,

            "limitations": [
                "Training data is synthetically generated.",

                "Evaluation uses held-out samples from "
                "the same synthetic data generator.",

                "Metrics do not establish real-world "
                "drainage prediction accuracy.",

                "Isolation Forest evaluation treats "
                "all non-normal labels as outliers.",

                "Classifier confidence scores are "
                "not calibrated probabilities.",

                "Full sensor-health overrides and network "
                "evidence guards are not evaluated here.",

                "Independent field validation is required."
            ],

            "generated_at": self.utc_now()
        }
    def save_report(self, report):

        self.report_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = self.report_path.with_suffix(
            self.report_path.suffix + ".tmp"
        )

        with temporary_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        temporary_path.replace(
            self.report_path
        )

        logger.info(
            "Evaluation report saved: %s",
            self.report_path
        )

        return self.report_path
    def print_summary(self, report):

        anomaly = report["models"][
            "anomaly_detection"
        ]

        classifier = report["models"][
            "blockage_classification"
        ]

        print("\n" + "=" * 70)

        print("MATSYA MACHINE LEARNING EVALUATION")

        print("=" * 70)

        print(
            f"Dataset type           : Synthetic"
        )

        print(
            f"Total observations     : "
            f"{report['dataset']['total_samples']}"
        )

        print(
            f"Training observations  : "
            f"{report['dataset']['training_samples']}"
        )

        print(
            f"Testing observations   : "
            f"{report['dataset']['testing_samples']}"
        )

        print("\nISOLATION FOREST")

        print("-" * 70)

        print(
            f"Accuracy               : "
            f"{anomaly['accuracy']:.4f}"
        )

        print(
            f"Balanced accuracy      : "
            f"{anomaly['balanced_accuracy']:.4f}"
        )

        print(
            f"Precision              : "
            f"{anomaly['precision']:.4f}"
        )

        print(
            f"Recall                 : "
            f"{anomaly['recall']:.4f}"
        )

        print(
            f"F1 score               : "
            f"{anomaly['f1_score']:.4f}"
        )

        print(
            f"ROC-AUC                : "
            f"{anomaly['roc_auc']:.4f}"
        )

        print(
            f"False positive rate    : "
            f"{anomaly['false_positive_rate']:.4f}"
        )

        print(
            f"False negative rate    : "
            f"{anomaly['false_negative_rate']:.4f}"
        )

        print("\nConfusion matrix:")

        print(
            np.array(
                anomaly["confusion_matrix"]["matrix"]
            )
        )

        print("\nRANDOM FOREST")

        print("-" * 70)

        print(
            f"Accuracy               : "
            f"{classifier['accuracy']:.4f}"
        )

        print(
            f"Balanced accuracy      : "
            f"{classifier['balanced_accuracy']:.4f}"
        )

        print(
            f"Macro precision        : "
            f"{classifier['macro_precision']:.4f}"
        )

        print(
            f"Macro recall           : "
            f"{classifier['macro_recall']:.4f}"
        )

        print(
            f"Macro F1 score         : "
            f"{classifier['macro_f1_score']:.4f}"
        )

        print(
            f"Weighted F1 score      : "
            f"{classifier['weighted_f1_score']:.4f}"
        )

        print(
            f"Threshold accuracy     : "
            f"{classifier['threshold_adjusted_accuracy']:.4f}"
        )

        print(
            f"Low confidence rate    : "
            f"{classifier['low_confidence_rate']:.4f}"
        )

        print("\nClassification report:")

        report_table = pd.DataFrame(
            classifier["classification_report"]
        ).transpose()

        print(
            report_table.round(4).to_string()
        )

        print("\nConfusion matrix:")

        matrix_table = pd.DataFrame(
            classifier["confusion_matrix"]["matrix"],

            index=CLASS_LABELS,

            columns=CLASS_LABELS
        )

        print(
            matrix_table.to_string()
        )

        print("\nFEATURE IMPORTANCE")

        print("-" * 70)

        for feature, importance in classifier[
            "feature_importance"
        ].items():

            print(
                f"{feature:<30}: {importance:.4f}"
            )

        print("\nSAVED OUTPUTS")

        print("-" * 70)

        print(
            f"Anomaly model    : {self.anomaly_model_path}"
        )

        print(
            f"Blockage model   : {self.blockage_model_path}"
        )

        print(
            f"Evaluation report: {self.report_path}"
        )

        print("\nModel reload verification: PASSED")

        print("Field validation: NOT PERFORMED")

        print(
            "Results represent synthetic-data "
            "evaluation only."
        )

        print("=" * 70 + "\n")
    def run(self):

        logger.info(
            "Starting MATSYA model training pipeline"
        )

        self.load_dataset()

        self.split_dataset()

        self.train_anomaly_model()

        self.evaluate_anomaly_model()

        self.train_blockage_model()

        self.evaluate_blockage_model()

        verification = self.verify_saved_models()

        report = self.build_report(
            verification
        )

        self.save_report(
            report
        )

        self.print_summary(
            report
        )

        logger.info(
            "MATSYA model training pipeline completed"
        )

        return report
def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate MATSYA "
            "machine learning models"
        )
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DATASET_PATH),
        help="Training dataset CSV path"
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help="Fraction reserved for testing"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help="Random seed for dataset splitting"
    )

    parser.add_argument(
        "--anomaly-model",
        type=str,
        default=str(ANOMALY_MODEL),
        help="Isolation Forest output path"
    )

    parser.add_argument(
        "--blockage-model",
        type=str,
        default=str(BLOCKAGE_MODEL),
        help="Random Forest output path"
    )

    parser.add_argument(
        "--report",
        type=str,
        default=str(EVALUATION_REPORT_PATH),
        help="Evaluation report output path"
    )

    args = parser.parse_args()

    if not 0.10 <= args.test_size <= 0.40:
        parser.error(
            "--test-size must be between 0.10 and 0.40"
        )

    if args.seed < 0:
        parser.error(
            "--seed must be non-negative"
        )

    return args
def main():

    args = parse_arguments()

    try:

        trainer = ModelTrainer(
            dataset_path=args.dataset,

            anomaly_model_path=args.anomaly_model,

            blockage_model_path=args.blockage_model,

            report_path=args.report,

            test_size=args.test_size,

            seed=args.seed
        )

        trainer.run()

        return 0

    except Exception:

        logger.exception(
            "MATSYA model training failed"
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())