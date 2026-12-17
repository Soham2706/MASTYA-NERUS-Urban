import argparse
import json
import logging
import signal
import threading
import time

from datetime import datetime, timezone
from pathlib import Path
from random import Random

import requests

from backend.config import (
    API_URL,
    TOPOLOGY_PATH,
    REPORTING_INTERVAL,
    RANDOM_STATE
)

from simulation.scenarios import (
    STATION_IDS,
    get_scenario,
    get_scenario_names,
    generate_network_measurements
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("MATSYA-Simulator")


class SensorSimulator:

    def __init__(
        self,
        scenario="normal",
        interval=REPORTING_INTERVAL,
        api_url=API_URL,
        topology_path=TOPOLOGY_PATH,
        seed=RANDOM_STATE,
        add_noise=True
    ):
        if interval <= 0:
            raise ValueError(
                "Simulation interval must be positive"
            )

        self.scenario_name = scenario.strip().lower()

        self.scenario = get_scenario(
            self.scenario_name
        )

        self.interval = float(interval)

        self.api_url = api_url.rstrip("/")

        self.topology_path = Path(topology_path)

        self.rng = Random(seed)

        self.add_noise = add_noise

        self.session = requests.Session()

        self.stop_event = threading.Event()

        self.stations = []

        self.sequences = {}

        self.statistics = {
            "cycles_completed": 0,
            "packets_generated": 0,
            "packets_sent": 0,
            "packets_failed": 0,
            "duplicate_packets": 0,
            "alerts_generated": 0
        }

        self.load_topology()
    @staticmethod
    def utc_now():
        return datetime.now(
            timezone.utc
        ).isoformat()

    def request_api(
        self,
        method,
        endpoint,
        payload=None,
        params=None,
        max_attempts=3
    ):
        url = (
            f"{self.api_url}/{endpoint.lstrip('/')}"
        )

        for attempt in range(1, max_attempts + 1):

            if self.stop_event.is_set():
                return None

            try:
                response = self.session.request(
                    method=method,
                    url=url,
                    json=payload,
                    params=params,
                    timeout=(3, 10)
                )

                if response.status_code in (200, 201):

                    result = response.json()

                    if not isinstance(result, dict):
                        raise ValueError(
                            "Invalid backend response"
                        )

                    if result.get("success", False):
                        return result

                    logger.error(
                        "API rejected request: %s",
                        result.get("message")
                    )

                    return None

                if (
                    response.status_code >= 500
                    or response.status_code in (408, 429)
                ):
                    logger.warning(
                        "Temporary API failure | HTTP %s",
                        response.status_code
                    )

                else:
                    logger.error(
                        "API request rejected | HTTP %s | %s",
                        response.status_code,
                        response.text[:500]
                    )

                    return None

            except requests.RequestException as exc:
                logger.warning(
                    "API connection failed "
                    "(attempt %s/%s): %s",
                    attempt,
                    max_attempts,
                    exc
                )

            except ValueError as exc:
                logger.warning(
                    "Invalid API response: %s",
                    exc
                )

            if attempt < max_attempts:

                delay = min(
                    2 ** (attempt - 1),
                    10
                )

                if self.stop_event.wait(delay):
                    return None

        return None

    def load_topology(self):
        if not self.topology_path.is_file():
            raise FileNotFoundError(
                f"Topology not found: {self.topology_path}"
            )

        with self.topology_path.open(
            "r",
            encoding="utf-8"
        ) as file:
            topology = json.load(file)

        nodes = topology.get("nodes", [])

        if not nodes:
            raise ValueError(
                "Drainage topology contains no stations"
            )

        station_ids = set()

        for station in nodes:

            station_id = station["station_id"]

            if station_id in station_ids:
                raise ValueError(
                    f"Duplicate station: {station_id}"
                )

            if station_id not in STATION_IDS:
                raise ValueError(
                    f"Unsupported simulation station: {station_id}"
                )

            station_ids.add(station_id)

        missing = set(STATION_IDS) - station_ids

        if missing:
            raise ValueError(
                f"Missing simulation stations: {sorted(missing)}"
            )

        self.stations = [
            station
            for station in nodes
            if station.get("active", True)
        ]

        if not self.stations:
            raise ValueError(
                "No active simulation stations"
            )

        logger.info(
            "Topology loaded | Active stations: %s",
            len(self.stations)
        )


    def check_backend(self):
        result = self.request_api(
            "GET",
            "/health"
        )

        if result is None:
            logger.error(
                "MATSYA backend is unavailable"
            )

            return False

        logger.info(
            "MATSYA backend connection established"
        )

        return True

    def register_stations(self):
        result = self.request_api(
            "GET",
            "/stations"
        )

        if result is None:
            raise RuntimeError(
                "Unable to retrieve registered stations"
            )

        existing = {
            station["station_id"]: station
            for station in result["data"]
        }

        registered = []

        for station in self.stations:

            station_id = station["station_id"]

            if station_id in existing:

                current = existing[station_id]

                if not current.get("active", True):
                    logger.warning(
                        "Skipping inactive station: %s",
                        station_id
                    )

                    continue

                logger.info(
                    "Station already registered: %s",
                    station_id
                )

                registered.append(current)

                continue

            payload = {
                "station_id": station_id,
                "name": station["name"],
                "latitude": station["latitude"],
                "longitude": station["longitude"],

                "ward": station.get(
                    "ward",
                    "Demo Ward"
                ),

                "capacity_cm": station["capacity_cm"],

                "elevation_cm": station.get(
                    "elevation_cm",
                    0.0
                ),

                "warning_level_cm": station[
                    "warning_level_cm"
                ],

                "critical_level_cm": station[
                    "critical_level_cm"
                ],

                "reporting_interval_sec": station.get(
                    "reporting_interval_sec",
                    REPORTING_INTERVAL
                ),

                "active": True
            }

            response = self.request_api(
                "POST",
                "/stations",
                payload=payload
            )

            if response is None:
                raise RuntimeError(
                    f"Station registration failed: {station_id}"
                )

            registered.append(
                response["data"]
            )

            logger.info(
                "Station registered: %s",
                station_id
            )

        self.stations = registered

        if not self.stations:
            raise RuntimeError(
                "No active stations available for simulation"
            )

        logger.info(
            "Station registration completed | Stations: %s",
            len(self.stations)
        )


        for station in self.stations:

            configured_interval = station.get(
                "reporting_interval_sec",
                REPORTING_INTERVAL
            )

            if self.interval != configured_interval:
                logger.warning(
                    "Simulation interval differs from "
                    "station %s reporting interval (%ss). "
                    "Freshness and recovery checks may be affected.",
                    station["station_id"],
                    configured_interval
                )

    def initialize_sequences(self):

        for station in self.stations:

            station_id = station["station_id"]

            result = self.request_api(
                "GET",
                f"/telemetry/history/{station_id}",
                params={
                    "source": "simulation",
                    "limit": 10000
                }
            )

            if result is None:
                raise RuntimeError(
                    f"Unable to retrieve sequence history: {station_id}"
                )

            history = result["data"]

            if history:

                maximum_sequence = max(
                    int(reading["sequence"])
                    for reading in history
                )

                self.sequences[station_id] = (
                    maximum_sequence + 1
                )

            else:
                self.sequences[station_id] = 1

            logger.info(
                "Sequence initialized | Station: %s | Next: %s",
                station_id,
                self.sequences[station_id]
            )

    def next_sequence(self, station_id):

        sequence = self.sequences[station_id]

        self.sequences[station_id] += 1

        return sequence

    def set_scenario(self, scenario_name):

        scenario = get_scenario(
            scenario_name
        )

        self.scenario_name = scenario[
            "scenario_id"
        ]

        self.scenario = scenario

        logger.info(
            "Scenario changed: %s",
            scenario["name"]
        )

    def build_packet(
        self,
        measurement,
        timestamp
    ):
        station_id = measurement["station_id"]

        packet = {
            **measurement,

            "sequence": self.next_sequence(
                station_id
            ),

            "timestamp": timestamp,

            "source": "simulation"
        }

        self.statistics[
            "packets_generated"
        ] += 1

        return packet

    def send_telemetry(self, packet):

        result = self.request_api(
            "POST",
            "/telemetry",
            payload=packet
        )

        if result is None:

            self.statistics[
                "packets_failed"
            ] += 1

            logger.error(
                "Telemetry failed | Station: %s | Sequence: %s",
                packet["station_id"],
                packet["sequence"]
            )

            return False

        data = result.get("data") or {}

        if data.get("duplicate", False):

            self.statistics[
                "duplicate_packets"
            ] += 1

            logger.warning(
                "Duplicate telemetry | Station: %s | Sequence: %s",
                packet["station_id"],
                packet["sequence"]
            )

            return True

        self.statistics[
            "packets_sent"
        ] += 1

        analysis = data.get("analysis") or {}

        health = analysis.get(
            "sensor_health"
        ) or {}

        classification = analysis.get(
            "classification"
        ) or {}

        severity = analysis.get(
            "severity"
        ) or {}

        network = analysis.get(
            "network"
        ) or {}

        logger.info(
            "Station: %s | Level: %.2f cm | "
            "Health: %s | Class: %s | "
            "Severity: %s | Score: %s | Segment: %s",

            packet["station_id"],

            packet["water_level_cm"],

            health.get("status", "unknown"),

            classification.get("label", "unknown"),

            severity.get("level", "unknown"),

            severity.get("score", 0),

            network.get("suspected_segment") or "-"
        )

        if (
            severity.get("requires_alert", False)
            and data.get("is_latest", True)
        ):

            self.statistics[
                "alerts_generated"
            ] += 1

            logger.warning(
                "Drainage alert | Station: %s | "
                "Severity: %s | Incident: %s",

                packet["station_id"],

                severity.get("level"),

                (data.get("incident") or {}).get(
                    "incident_id",
                    "not created"
                )
            )

        return True

    def run_cycle(self):

        cycle_number = (
            self.statistics["cycles_completed"] + 1
        )

        logger.info(
            "Cycle %s | Scenario: %s",
            cycle_number,
            self.scenario_name
        )

        timestamp = self.utc_now()

        measurements = generate_network_measurements(
            scenario_name=self.scenario_name,
            stations=self.stations,
            rng=self.rng,
            add_noise=self.add_noise
        )

        successful = 0
        failed = 0

        for measurement in measurements:

            if self.stop_event.is_set():
                break

            packet = self.build_packet(
                measurement,
                timestamp
            )

            if self.send_telemetry(packet):
                successful += 1

            else:
                failed += 1

        if successful + failed == len(measurements):

            self.statistics[
                "cycles_completed"
            ] += 1

        logger.info(
            "Cycle %s finished | Successful: %s | Failed: %s",
            cycle_number,
            successful,
            failed
        )

        return {
            "cycle": cycle_number,
            "successful": successful,
            "failed": failed,
            "timestamp": timestamp
        }

    def get_statistics(self):

        attempted = (
            self.statistics["packets_sent"]
            + self.statistics["packets_failed"]
            + self.statistics["duplicate_packets"]
        )

        accepted = (
            self.statistics["packets_sent"]
            + self.statistics["duplicate_packets"]
        )

        success_rate = (
            accepted / attempted * 100
            if attempted > 0
            else 0.0
        )

        return {
            **self.statistics,

            "scenario": self.scenario_name,

            "active_stations": len(self.stations),

            "interval_seconds": self.interval,

            "success_rate_percent": round(
                success_rate,
                2
            ),

            "source": "simulation",

            "timestamp": self.utc_now()
        }

    def print_summary(self):

        statistics = self.get_statistics()

        print("\n" + "=" * 65)

        print("MATSYA SIMULATION SUMMARY")

        print("=" * 65)

        for key, value in statistics.items():

            label = key.replace(
                "_",
                " "
            ).title()

            print(
                f"{label:<30}: {value}"
            )

        print("=" * 65 + "\n")

    def run(self, cycles=0):

        if (
            not isinstance(cycles, int)
            or isinstance(cycles, bool)
            or cycles < 0
        ):
            raise ValueError(
                "Cycles must be a non-negative integer"
            )

        if not self.check_backend():
            raise RuntimeError(
                "Start the MATSYA backend before the simulator"
            )

        self.register_stations()

        self.initialize_sequences()

        logger.info(
            "Simulation started | Scenario: %s | "
            "Interval: %ss | Cycles: %s",

            self.scenario_name,

            self.interval,

            cycles if cycles > 0 else "continuous"
        )

        try:

            while not self.stop_event.is_set():

                if (
                    cycles > 0
                    and self.statistics["cycles_completed"] >= cycles
                ):
                    break

                cycle_started = time.monotonic()

                self.run_cycle()

                if (
                    cycles > 0
                    and self.statistics["cycles_completed"] >= cycles
                ):
                    break

                elapsed = (
                    time.monotonic() - cycle_started
                )

                remaining = max(
                    0.0,
                    self.interval - elapsed
                )

                if elapsed > self.interval:

                    logger.warning(
                        "Simulation cycle exceeded "
                        "the configured reporting interval"
                    )

                if self.stop_event.wait(remaining):
                    break

        finally:

            self.print_summary()

    def stop(self):
        self.stop_event.set()

    def close(self):
        self.stop()
        self.session.close()
def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "MATSYA virtual drainage sensor simulator"
        )
    )

    parser.add_argument(
        "--scenario",
        choices=get_scenario_names(),
        default="normal",
        help="Simulation scenario"
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=REPORTING_INTERVAL,
        help="Reporting interval in seconds"
    )

    parser.add_argument(
        "--cycles",
        type=int,
        default=0,
        help="Number of cycles; 0 means continuous"
    )

    parser.add_argument(
        "--api-url",
        default=API_URL,
        help="MATSYA backend API base URL"
    )

    parser.add_argument(
        "--topology",
        default=str(TOPOLOGY_PATH),
        help="Drainage topology JSON file"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help="Random seed for reproducible measurements"
    )

    parser.add_argument(
        "--no-noise",
        action="store_true",
        help="Disable measurement noise"
    )

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error(
            "--interval must be greater than zero"
        )

    if args.cycles < 0:
        parser.error(
            "--cycles cannot be negative"
        )

    return args
def main():

    args = parse_arguments()

    simulator = SensorSimulator(
        scenario=args.scenario,
        interval=args.interval,
        api_url=args.api_url,
        topology_path=args.topology,
        seed=args.seed,
        add_noise=not args.no_noise
    )

    def handle_shutdown(signum, frame):
        simulator.stop()

    signal.signal(
        signal.SIGINT,
        handle_shutdown
    )

    signal.signal(
        signal.SIGTERM,
        handle_shutdown
    )

    try:

        simulator.run(
            cycles=args.cycles
        )

        return 0

    except KeyboardInterrupt:

        simulator.stop()

        return 0

    except Exception:

        logger.exception(
            "Simulation execution failed"
        )

        return 1

    finally:

        simulator.close()


if __name__ == "__main__":
    raise SystemExit(main())