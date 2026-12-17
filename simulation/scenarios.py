from copy import deepcopy
from math import isfinite
from random import Random

from backend.config import (
    DEFAULT_CAPACITY_CM,
    CRITICAL_RATIO
)

STATION_IDS = (
    "BLG-S01",
    "BLG-S02",
    "BLG-S03",
    "BLG-S04",
    "BLG-S05",
    "BLG-S06"
)

SCENARIOS = {

    "normal": {
        "name": "Normal Drainage",
        "description": (
            "Normal water flow throughout the drainage network"
        ),
        "water_levels": [25, 30, 28, 26, 24, 25],
        "rainfall_mm_h": 0.0,
        "expected_classification": "normal",
        "expected_severity": "low",
        "expected_segment": None,
        "affected_stations": [],
        "faulty_stations": [],
        "noise_cm": 1.0
    },

    "blockage": {
        "name": "Localized Drainage Blockage",
        "description": (
            "Suspected obstruction at segment D03 causing "
            "upstream water accumulation"
        ),
        "water_levels": [115, 120, 130, 25, 22, 24],
        "rainfall_mm_h": 2.0,
        "expected_classification": "suspected_blockage",
        "expected_severity": "high",
        "expected_segment": "D03",
        "affected_stations": [
            "BLG-S01",
            "BLG-S02",
            "BLG-S03"
        ],
        "faulty_stations": [],
        "noise_cm": 1.0
    },

    "heavy_rain": {
        "name": "Heavy Rainfall Overload",
        "description": (
            "Widespread water accumulation caused by "
            "intense rainfall throughout the network"
        ),
        "water_levels": [115, 120, 130, 125, 118, 120],
        "rainfall_mm_h": 35.0,
        "expected_classification": "rainfall_overload",
        "expected_severity": "moderate_or_higher",
        "expected_segment": None,
        "affected_stations": list(STATION_IDS),
        "faulty_stations": [],
        "noise_cm": 1.0
    },

    "critical": {
        "name": "Critical Flood Risk",
        "description": (
            "Severe upstream water accumulation exceeding "
            "critical water-level thresholds"
        ),
        "water_levels": [140, 145, 155, 30, 25, 28],
        "rainfall_mm_h": 10.0,
        "expected_classification": "suspected_blockage",
        "expected_severity": "critical",
        "expected_segment": "D03",
        "affected_stations": [
            "BLG-S01",
            "BLG-S02",
            "BLG-S03"
        ],
        "faulty_stations": [],
        "noise_cm": 1.0
    },

    "sensor_fault": {
        "name": "Sensor Reliability Failure",
        "description": (
            "Faulty ultrasonic measurement, low battery "
            "and weak communication signal at station S03"
        ),
        "water_levels": [25, 30, 145, 26, 24, 25],
        "rainfall_mm_h": 0.0,
        "expected_classification": "sensor_fault",
        "expected_severity": "critical_safety_override",
        "expected_segment": None,
        "affected_stations": [],
        "faulty_stations": ["BLG-S03"],
        "noise_cm": 1.0
    },

    "recovery": {
        "name": "Successful Drainage Recovery",
        "description": (
            "Water levels return below the recovery threshold "
            "following reported municipal maintenance"
        ),
        "water_levels": [30, 32, 35, 30, 28, 27],
        "rainfall_mm_h": 0.0,
        "expected_classification": "normal",
        "expected_severity": "low",
        "expected_segment": None,
        "expected_recovery": "verified",
        "affected_stations": [],
        "faulty_stations": [],
        "noise_cm": 1.0
    },

    "failed_recovery": {
        "name": "Failed Drainage Recovery",
        "description": (
            "Upstream water accumulation persists after "
            "reported municipal maintenance"
        ),
        "water_levels": [110, 115, 130, 28, 25, 24],
        "rainfall_mm_h": 0.0,
        "expected_classification": "suspected_blockage",
        "expected_severity": "high",
        "expected_segment": "D03",
        "expected_recovery": "failed",
        "affected_stations": [
            "BLG-S01",
            "BLG-S02",
            "BLG-S03"
        ],
        "faulty_stations": [],
        "noise_cm": 1.0
    }
}
def valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def validate_scenario(scenario):
    levels = scenario.get("water_levels", [])

    if len(levels) != len(STATION_IDS):
        raise ValueError(
            "Scenario must define one water level per station"
        )

    for level in levels:
        if not valid_number(level) or level < 0:
            raise ValueError(
                "Invalid scenario water level"
            )

    rainfall = scenario.get("rainfall_mm_h", 0.0)

    if not valid_number(rainfall) or rainfall < 0:
        raise ValueError(
            "Invalid scenario rainfall"
        )

    noise = scenario.get("noise_cm", 1.0)

    if not valid_number(noise) or noise < 0:
        raise ValueError(
            "Invalid simulation noise"
        )

    for field in (
        "affected_stations",
        "faulty_stations"
    ):
        for station_id in scenario.get(field, []):
            if station_id not in STATION_IDS:
                raise ValueError(
                    f"Unknown scenario station: {station_id}"
                )

    return True
def get_scenario(scenario_name):
    if not isinstance(scenario_name, str):
        raise ValueError("Scenario name must be a string")

    scenario_name = scenario_name.strip().lower()

    if scenario_name not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario: {scenario_name}. "
            f"Available scenarios: {', '.join(SCENARIOS)}"
        )

    scenario = deepcopy(
        SCENARIOS[scenario_name]
    )

    validate_scenario(scenario)

    scenario["scenario_id"] = scenario_name

    return scenario


def get_scenario_names():
    return list(SCENARIOS.keys())


def list_scenarios():
    return [
        {
            "scenario_id": scenario_id,
            "name": scenario["name"],
            "description": scenario["description"],
            "expected_classification": scenario[
                "expected_classification"
            ],
            "expected_severity": scenario[
                "expected_severity"
            ],
            "expected_segment": scenario[
                "expected_segment"
            ],
            "expected_recovery": scenario.get(
                "expected_recovery"
            )
        }
        for scenario_id, scenario in SCENARIOS.items()
    ]

def get_station_conditions(
    scenario_name,
    station_id
):
    if station_id not in STATION_IDS:
        raise ValueError(
            f"Unknown station: {station_id}"
        )

    scenario = get_scenario(
        scenario_name
    )

    index = STATION_IDS.index(
        station_id
    )

    faulty = station_id in scenario.get(
        "faulty_stations",
        []
    )

    return {
        "station_id": station_id,

        "water_level_cm": float(
            scenario["water_levels"][index]
        ),

        "rainfall_mm_h": float(
            scenario["rainfall_mm_h"]
        ),

        "noise_cm": float(
            scenario.get("noise_cm", 1.0)
        ),

        "battery_percent": (
            8.0 if faulty else 90.0
        ),

        "rssi_dbm": (
            -125 if faulty else -85
        ),

        "sensor_status": (
            "FAULT" if faulty else "OK"
        ),

        "faulty": faulty,

        "affected": station_id in scenario.get(
            "affected_stations",
            []
        )
    }

def generate_measurement(
    scenario_name,
    station_id,
    capacity_cm=DEFAULT_CAPACITY_CM,
    critical_level_cm=None,
    rng=None,
    add_noise=True
):
    if (
        not valid_number(capacity_cm)
        or capacity_cm <= 0
    ):
        raise ValueError(
            "Invalid station capacity"
        )

    if critical_level_cm is None:
        critical_level_cm = (
            capacity_cm * CRITICAL_RATIO
        )

    if (
        not valid_number(critical_level_cm)
        or not 0 < critical_level_cm <= capacity_cm
    ):
        raise ValueError(
            "Invalid critical water-level threshold"
        )

    if rng is None:
        rng = Random()

    conditions = get_station_conditions(
        scenario_name,
        station_id
    )

    water_level = conditions[
        "water_level_cm"
    ]

    rainfall = conditions[
        "rainfall_mm_h"
    ]

    battery = conditions[
        "battery_percent"
    ]

    rssi = conditions[
        "rssi_dbm"
    ]

    if add_noise:
        noise = conditions["noise_cm"]

        water_level += rng.uniform(
            -noise,
            noise
        )

        if rainfall > 0:
            rainfall += rng.uniform(
                -0.5,
                0.5
            )

        battery += rng.uniform(
            -1.0,
            1.0
        )

        rssi += rng.randint(
            -2,
            2
        )

    water_level = round(
        max(0.0, water_level),
        2
    )

    rainfall = round(
        max(0.0, rainfall),
        2
    )

    battery = round(
        max(0.0, min(100.0, battery)),
        2
    )

    rssi = max(
        -150,
        min(0, int(rssi))
    )

    critical_switch = (
        water_level >= critical_level_cm
    )

    if conditions["faulty"]:
        critical_switch = False

    return {
        "station_id": station_id,
        "water_level_cm": water_level,
        "critical_switch": critical_switch,
        "battery_percent": battery,
        "rssi_dbm": rssi,
        "rainfall_mm_h": rainfall,
        "sensor_status": conditions["sensor_status"],
        "source": "simulation"
    }

def generate_network_measurements(
    scenario_name,
    stations=None,
    rng=None,
    add_noise=True
):
    if rng is None:
        rng = Random()

    get_scenario(scenario_name)

    if stations is None:
        stations = [
            {
                "station_id": station_id,
                "capacity_cm": DEFAULT_CAPACITY_CM
            }
            for station_id in STATION_IDS
        ]

    measurements = []

    for station in stations:

        if not station.get("active", True):
            continue

        station_id = station["station_id"]

        measurement = generate_measurement(
            scenario_name=scenario_name,
            station_id=station_id,
            capacity_cm=station.get(
                "capacity_cm",
                DEFAULT_CAPACITY_CM
            ),
            critical_level_cm=station.get(
                "critical_level_cm"
            ),
            rng=rng,
            add_noise=add_noise
        )

        measurements.append(
            measurement
        )

    return measurements
def preview_scenario(
    scenario_name,
    seed=42
):
    scenario = get_scenario(
        scenario_name
    )

    measurements = generate_network_measurements(
        scenario_name,
        rng=Random(seed),
        add_noise=False
    )

    return {
        "scenario": scenario,
        "measurements": measurements,
        "total_stations": len(measurements),
        "source": "simulation"
    }

for scenario in SCENARIOS.values():
    validate_scenario(scenario)

if __name__ == "__main__":

    print("\nMATSYA SIMULATION SCENARIOS")
    print("=" * 65)

    for scenario in list_scenarios():

        print(
            f"\nScenario: {scenario['scenario_id']}"
        )

        print(
            f"Name: {scenario['name']}"
        )

        print(
            f"Description: {scenario['description']}"
        )

        print(
            f"Expected classification: "
            f"{scenario['expected_classification']}"
        )

        print(
            f"Expected severity: "
            f"{scenario['expected_severity']}"
        )

        print(
            f"Expected blockage segment: "
            f"{scenario['expected_segment']}"
        )

    print("\n" + "=" * 65)

    print(
        f"Total available scenarios: {len(SCENARIOS)}"
    )