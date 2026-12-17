import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FRONTEND_DIR = ROOT / "frontend"
SIMULATION_DIR = ROOT / "simulation"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_PATH = DATA_DIR / "matsya.db"
DATASET_PATH = DATA_DIR / "training_dataset.csv"
ANOMALY_MODEL = MODEL_DIR / "anomaly.pkl"
BLOCKAGE_MODEL = MODEL_DIR / "blockage.pkl"
RANDOM_STATE = 42
CLASSIFICATION_CONFIDENCE = 0.60
TOPOLOGY_PATH = SIMULATION_DIR / "drainage_network.json"
HOST = os.getenv("MATSYA_HOST", "127.0.0.1")
PORT = int(os.getenv("MATSYA_PORT", "5000"))

API_URL = os.getenv(
    "MATSYA_API_URL",
    "http://127.0.0.1:5000/api"
)
MQTT_BROKER = os.getenv("MQTT_BROKER", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_TOPIC = "matsya/telemetry/#"
MQTT_USERNAME = os.getenv("MQTT_USERNAME")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")
MQTT_KEEPALIVE = 60
DEFAULT_CAPACITY_CM = 150.0
REPORTING_INTERVAL = 10
LOW_BATTERY_THRESHOLD = 20
CRITICAL_BATTERY_THRESHOLD = 10
WEAK_SIGNAL_THRESHOLD = -115
CRITICAL_SIGNAL_THRESHOLD = -125
STALE_MULTIPLIER = 3
MIN_SENSOR_CONFIDENCE = 60
WARNING_RATIO = 0.70
CRITICAL_RATIO = 0.90
BLOCKAGE_THRESHOLD_CM = 30.0
MODERATE_SEVERITY = 25
HIGH_SEVERITY = 50
CRITICAL_SEVERITY = 75
RECOVERY_RATIO = 0.60
RECOVERY_MINUTES = 5
MIN_RECOVERY_READINGS = 5
SSE_INTERVAL = 2
VALID_SOURCES = ("gateway", "simulation")
INCIDENT_TRANSITIONS = {
    "open": ("assigned",),
    "assigned": ("acknowledged",),
    "acknowledged": ("inspection",),
    "inspection": ("in_progress",),
    "in_progress": ("awaiting_verification",),
    "awaiting_verification": ("closed", "reopened"),
    "reopened": ("assigned",),
    "closed": ()
}