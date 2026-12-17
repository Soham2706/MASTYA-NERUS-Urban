import argparse
import logging

from pathlib import Path

import numpy as np
import pandas as pd

from backend.config import (
    DATASET_PATH,
    RANDOM_STATE,
    DEFAULT_CAPACITY_CM,
    CRITICAL_RATIO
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

logger = logging.getLogger("MATSYA-Dataset")

DEFAULT_SAMPLES_PER_CLASS = 2000

CLASS_LABELS = (
    "normal",
    "suspected_blockage",
    "rainfall_overload",
    "sensor_fault",
    "uncertain"
)

FEATURE_COLUMNS = [
    "water_level_cm",
    "deviation_cm",
    "rise_rate_cm_min",
    "rainfall_mm_h",
    "critical_switch",
    "sensor_confidence",
    "level_difference_cm",
    "affected_count"
]

DATASET_COLUMNS = FEATURE_COLUMNS + ["label"]

CLASS_DISTRIBUTIONS = {

    "normal": {
        "water_level_cm": (20, 45),
        "deviation_cm": (-5, 5),
        "rise_rate_cm_min": (-1, 1),
        "rainfall_mm_h": (0, 5),
        "sensor_confidence": (85, 100),
        "level_difference_cm": (0, 15),
        "affected_count": (0, 0)
    },

    "suspected_blockage": {
        "water_level_cm": (105, 155),
        "deviation_cm": (15, 100),
        "rise_rate_cm_min": (0, 15),
        "rainfall_mm_h": (0, 15),
        "sensor_confidence": (70, 100),
        "level_difference_cm": (35, 125),
        "affected_count": (1, 3)
    },

    "rainfall_overload": {
        "water_level_cm": (105, 155),
        "deviation_cm": (10, 90),
        "rise_rate_cm_min": (0, 12),
        "rainfall_mm_h": (20, 70),
        "sensor_confidence": (70, 100),
        "level_difference_cm": (0, 25),
        "affected_count": (3, 6)
    },

    "sensor_fault": {
        "water_level_cm": (0, 225),
        "deviation_cm": (-80, 150),
        "rise_rate_cm_min": (-50, 100),
        "rainfall_mm_h": (0, 40),
        "sensor_confidence": (0, 59),
        "level_difference_cm": (0, 150),
        "affected_count": (0, 6)
    },

    "uncertain": {
        "water_level_cm": (50, 140),
        "deviation_cm": (-10, 50),
        "rise_rate_cm_min": (-2, 8),
        "rainfall_mm_h": (0, 30),
        "sensor_confidence": (60, 95),
        "level_difference_cm": (10, 40),
        "affected_count": (0, 3)
    }
}

class DatasetGenerator:

    def __init__(
        self,
        samples_per_class=DEFAULT_SAMPLES_PER_CLASS,
        seed=RANDOM_STATE,
        output_path=DATASET_PATH
    ):
        if (
            not isinstance(samples_per_class, int)
            or isinstance(samples_per_class, bool)
            or samples_per_class < 20
        ):
            raise ValueError(
                "At least 20 samples per class are required"
            )

        self.samples_per_class = samples_per_class
        self.seed = seed

        self.output_path = Path(
            output_path
        )

        self.rng = np.random.default_rng(
            seed
        )

        self.capacity_cm = DEFAULT_CAPACITY_CM

        self.critical_level_cm = (
            self.capacity_cm * CRITICAL_RATIO
        )

        self.validate_feature_compatibility()
    @staticmethod
    def validate_feature_compatibility():

        available_features = set(
            FEATURE_COLUMNS
        )

        anomaly_features = set(
            AnomalyDetector.FEATURE_NAMES
        )

        classifier_features = set(
            BlockageClassifier.FEATURE_NAMES
        )

        missing_anomaly = (
            anomaly_features - available_features
        )

        missing_classifier = (
            classifier_features - available_features
        )

        if missing_anomaly:
            raise ValueError(
                f"Missing anomaly features: {missing_anomaly}"
            )

        if missing_classifier:
            raise ValueError(
                f"Missing classifier features: {missing_classifier}"
            )

        if set(CLASS_LABELS) != set(
            BlockageClassifier.VALID_LABELS
        ):
            raise ValueError(
                "Dataset labels do not match classifier labels"
            )

        logger.info(
            "Dataset feature compatibility verified"
        )
    def sample_float(self, bounds):

        minimum, maximum = bounds

        if minimum == maximum:
            return float(minimum)

        return float(
            self.rng.uniform(
                minimum,
                maximum
            )
        )

    def sample_integer(self, bounds):

        minimum, maximum = bounds

        return int(
            self.rng.integers(
                minimum,
                maximum + 1
            )
        )
    def generate_sample(self, label):

        if label not in CLASS_DISTRIBUTIONS:
            raise ValueError(
                f"Unknown class label: {label}"
            )

        distribution = CLASS_DISTRIBUTIONS[
            label
        ]

        level = self.sample_float(
            distribution["water_level_cm"]
        )

        deviation = self.sample_float(
            distribution["deviation_cm"]
        )

        rise_rate = self.sample_float(
            distribution["rise_rate_cm_min"]
        )

        rainfall = self.sample_float(
            distribution["rainfall_mm_h"]
        )

        confidence = self.sample_float(
            distribution["sensor_confidence"]
        )

        difference = self.sample_float(
            distribution["level_difference_cm"]
        )

        affected_count = self.sample_integer(
            distribution["affected_count"]
        )

        deviation = min(
            deviation,
            level
        )

        critical_switch = int(
            level >= self.critical_level_cm
        )

        if label == "sensor_fault":

            if self.rng.random() < 0.40:
                critical_switch = 1 - critical_switch

        if label == "suspected_blockage":

            if self.rng.random() < 0.25:

                deviation = self.sample_float(
                    (-5, 5)
                )

                rise_rate = self.sample_float(
                    (-1, 1)
                )

        if label == "rainfall_overload":

            if self.rng.random() < 0.25:

                deviation = self.sample_float(
                    (-5, 10)
                )

                rise_rate = self.sample_float(
                    (-1, 2)
                )

        level = max(
            0.0,
            level
        )

        rainfall = max(
            0.0,
            rainfall
        )

        confidence = max(
            0.0,
            min(100.0, confidence)
        )

        difference = max(
            0.0,
            difference
        )

        affected_count = max(
            0,
            min(6, affected_count)
        )

        return {
            "water_level_cm": round(
                level, 3
            ),

            "deviation_cm": round(
                deviation, 3
            ),

            "rise_rate_cm_min": round(
                rise_rate, 3
            ),

            "rainfall_mm_h": round(
                rainfall, 3
            ),

            "critical_switch": critical_switch,

            "sensor_confidence": round(
                confidence, 3
            ),

            "level_difference_cm": round(
                difference, 3
            ),

            "affected_count": affected_count,

            "label": label
        }

    def generate_class_samples(self, label):

        samples = [
            self.generate_sample(label)
            for _ in range(self.samples_per_class)
        ]

        logger.info(
            "Generated %s samples | Class: %s",
            len(samples),
            label
        )

        return samples
    def generate(self):

        logger.info(
            "Starting synthetic dataset generation"
        )

        logger.info(
            "Samples per class: %s",
            self.samples_per_class
        )

        logger.info(
            "Random seed: %s",
            self.seed
        )

        samples = []

        for label in CLASS_LABELS:

            samples.extend(
                self.generate_class_samples(label)
            )

        dataset = pd.DataFrame(
            samples,
            columns=DATASET_COLUMNS
        )

        dataset = dataset.sample(
            frac=1,
            random_state=self.seed
        ).reset_index(drop=True)

        self.validate_dataset(
            dataset
        )

        return dataset

    def validate_dataset(self, dataset):

        if dataset.empty:
            raise ValueError(
                "Generated dataset is empty"
            )

        if list(dataset.columns) != DATASET_COLUMNS:
            raise ValueError(
                "Invalid dataset column structure"
            )

        if dataset.isnull().any().any():
            raise ValueError(
                "Dataset contains missing values"
            )

        numeric_data = dataset[
            FEATURE_COLUMNS
        ].to_numpy(dtype=float)

        if not np.isfinite(numeric_data).all():
            raise ValueError(
                "Dataset contains invalid numeric values"
            )

        if not dataset["label"].isin(
            CLASS_LABELS
        ).all():
            raise ValueError(
                "Dataset contains unsupported labels"
            )

        if not dataset["critical_switch"].isin(
            [0, 1]
        ).all():
            raise ValueError(
                "Invalid critical switch values"
            )

        if not dataset["sensor_confidence"].between(
            0, 100
        ).all():
            raise ValueError(
                "Invalid sensor confidence values"
            )

        if not dataset["affected_count"].between(
            0, 6
        ).all():
            raise ValueError(
                "Invalid affected station count"
            )

        non_negative_columns = [
            "water_level_cm",
            "rainfall_mm_h",
            "level_difference_cm"
        ]

        for column in non_negative_columns:

            if (dataset[column] < 0).any():
                raise ValueError(
                    f"Negative values detected in {column}"
                )

        expected_samples = (
            self.samples_per_class * len(CLASS_LABELS)
        )

        if len(dataset) != expected_samples:
            raise ValueError(
                "Unexpected dataset size"
            )

        class_counts = dataset[
            "label"
        ].value_counts()

        for label in CLASS_LABELS:

            if class_counts.get(
                label, 0
            ) != self.samples_per_class:

                raise ValueError(
                    f"Unbalanced class distribution: {label}"
                )

        logger.info(
            "Dataset validation completed successfully"
        )

        return True

    def save(self, dataset):

        self.validate_dataset(
            dataset
        )

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = self.output_path.with_suffix(
            self.output_path.suffix + ".tmp"
        )

        dataset.to_csv(
            temporary_path,
            index=False,
            encoding="utf-8"
        )

        temporary_path.replace(
            self.output_path
        )

        logger.info(
            "Dataset saved: %s",
            self.output_path
        )

        return self.output_path

    def get_summary(self, dataset):

        class_distribution = {
            str(label): int(count)

            for label, count in dataset[
                "label"
            ].value_counts().items()
        }

        return {
            "dataset_type": "synthetic",

            "total_samples": len(dataset),

            "total_features": len(
                FEATURE_COLUMNS
            ),

            "total_classes": len(
                CLASS_LABELS
            ),

            "samples_per_class": (
                self.samples_per_class
            ),

            "class_distribution": class_distribution,

            "normal_training_samples": int(
                (dataset["label"] == "normal").sum()
            ),

            "anomaly_features": list(
                AnomalyDetector.FEATURE_NAMES
            ),

            "classifier_features": list(
                BlockageClassifier.FEATURE_NAMES
            ),

            "missing_values": int(
                dataset.isnull().sum().sum()
            ),

            "duplicate_rows": int(
                dataset.duplicated().sum()
            ),

            "random_seed": self.seed,

            "output_path": str(
                self.output_path
            ),

            "field_validated": False
        }

    def print_summary(self, dataset):

        summary = self.get_summary(
            dataset
        )

        print("\n" + "=" * 65)

        print("MATSYA SYNTHETIC TRAINING DATASET")

        print("=" * 65)

        print(
            f"Total samples          : "
            f"{summary['total_samples']}"
        )

        print(
            f"Total features         : "
            f"{summary['total_features']}"
        )

        print(
            f"Total classes          : "
            f"{summary['total_classes']}"
        )

        print(
            f"Samples per class      : "
            f"{summary['samples_per_class']}"
        )

        print(
            f"Missing values         : "
            f"{summary['missing_values']}"
        )

        print(
            f"Duplicate rows         : "
            f"{summary['duplicate_rows']}"
        )

        print(
            f"Random seed            : "
            f"{summary['random_seed']}"
        )

        print(
            f"Dataset path           : "
            f"{summary['output_path']}"
        )

        print("\nCLASS DISTRIBUTION")

        print("-" * 65)

        for label in CLASS_LABELS:

            count = summary[
                "class_distribution"
            ][label]

            print(
                f"{label:<30}: {count}"
            )

        print("\nANOMALY DETECTION FEATURES")

        print("-" * 65)

        for feature in summary[
            "anomaly_features"
        ]:

            print(f" - {feature}")

        print("\nBLOCKAGE CLASSIFICATION FEATURES")

        print("-" * 65)

        for feature in summary[
            "classifier_features"
        ]:

            print(f" - {feature}")

        print("\nDATASET PREVIEW")

        print("-" * 65)

        print(
            dataset.head(5).to_string(
                index=False
            )
        )

        print("\nDataset source: Synthetic simulation")

        print("Field validated: No")

        print("=" * 65 + "\n")

    def run(self):

        dataset = self.generate()

        self.save(dataset)

        self.print_summary(dataset)

        return dataset
def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic training data for "
            "MATSYA machine learning models"
        )
    )

    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=DEFAULT_SAMPLES_PER_CLASS,
        help="Number of observations per class"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help="Random seed for reproducibility"
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(DATASET_PATH),
        help="Output CSV file path"
    )

    args = parser.parse_args()

    if args.samples_per_class < 20:
        parser.error(
            "--samples-per-class must be at least 20"
        )

    if args.seed < 0:
        parser.error(
            "--seed must be non-negative"
        )

    return args

def main():

    args = parse_arguments()

    try:

        generator = DatasetGenerator(
            samples_per_class=args.samples_per_class,
            seed=args.seed,
            output_path=args.output
        )

        generator.run()

        return 0

    except Exception:

        logger.exception(
            "Dataset generation failed"
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())