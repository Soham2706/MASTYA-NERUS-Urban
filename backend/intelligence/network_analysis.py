import json

from pathlib import Path
from datetime import datetime, timezone
from math import isfinite

import networkx as nx

from backend.config import (
    TOPOLOGY_PATH,
    DEFAULT_CAPACITY_CM,
    REPORTING_INTERVAL,
    WARNING_RATIO,
    BLOCKAGE_THRESHOLD_CM,
    STALE_MULTIPLIER
)


class NetworkAnalyzer:

    def __init__(self, topology_path=None):
        self.topology_path = Path(
            topology_path or TOPOLOGY_PATH
        )

        self.graph = nx.DiGraph()
        self.topology = {}

        self.load_topology()
    def load_topology(self):
        if not self.topology_path.exists():
            raise FileNotFoundError(
                f"Topology file not found: {self.topology_path}"
            )

        with self.topology_path.open(
            "r",
            encoding="utf-8"
        ) as file:
            topology = json.load(file)

        nodes = topology.get("nodes", [])
        edges = topology.get("edges", [])

        if not nodes:
            raise ValueError("Drainage topology has no stations")

        graph = nx.DiGraph()
        station_ids = set()
        segment_ids = set()

        for node in nodes:
            station_id = node["station_id"]

            if station_id in station_ids:
                raise ValueError(
                    f"Duplicate station: {station_id}"
                )

            station_ids.add(station_id)

            graph.add_node(
                station_id,
                **node
            )

        for edge in edges:
            source = edge["source"]
            target = edge["target"]

            segment_id = edge.get(
                "segment_id",
                f"{source}-{target}"
            )

            if source not in graph or target not in graph:
                raise ValueError(
                    f"Invalid segment: {segment_id}"
                )

            if source == target:
                raise ValueError(
                    "Self-connected drainage segment"
                )

            if segment_id in segment_ids:
                raise ValueError(
                    f"Duplicate segment: {segment_id}"
                )

            if graph.has_edge(source, target):
                raise ValueError(
                    f"Duplicate connection: {source}-{target}"
                )

            segment_ids.add(segment_id)

            attributes = {
                **edge,
                "segment_id": segment_id
            }

            graph.add_edge(
                source,
                target,
                **attributes
            )

        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError(
                "Prototype drainage topology must not contain cycles"
            )

        self.graph = graph
        self.topology = topology

        return True

    def get_topology(self):
        return self.topology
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

    @classmethod
    def safe_number(cls, value, default=0.0):
        if cls.valid_number(value):
            return float(value)

        return float(default)

    @staticmethod
    def clamp(value, minimum=0, maximum=100):
        return max(minimum, min(maximum, value))
    def is_fresh(self, reading):
        timestamp = self.parse_timestamp(
            reading.get("timestamp")
        )

        if timestamp is None:
            return False

        interval = self.safe_number(
            reading.get("reporting_interval_sec"),
            REPORTING_INTERVAL
        )

        if interval <= 0:
            return False

        age = (
            datetime.now(timezone.utc) - timestamp
        ).total_seconds()

        return (
            -30 <= age <= interval * STALE_MULTIPLIER
        )
    def is_valid_reading(self, reading):
        station_id = reading.get("station_id")

        if station_id not in self.graph:
            return False

        if not self.is_fresh(reading):
            return False

        if reading.get("sensor_status", "OK") != "OK":
            return False

        if not reading.get("usable_for_analysis", True):
            return False

        level = reading.get("water_level_cm")

        if not self.valid_number(level) or level < 0:
            return False

        capacity = self.safe_number(
            reading.get("capacity_cm"),
            DEFAULT_CAPACITY_CM
        )

        if capacity <= 0:
            return False

        if level > capacity * 1.5:
            return False

        return True

    def prepare_readings(self, readings):
        valid = {}

        sources = {
            item.get("source")
            for item in readings
            if item.get("source") is not None
        }

        if len(sources) > 1:
            raise ValueError(
                "Gateway and simulation readings cannot be mixed"
            )

        for reading in readings:

            if not self.is_valid_reading(reading):
                continue

            station_id = reading["station_id"]

            existing = valid.get(station_id)

            if existing is not None:
                old_time = self.parse_timestamp(
                    existing["timestamp"]
                )

                new_time = self.parse_timestamp(
                    reading["timestamp"]
                )

                if new_time <= old_time:
                    continue

            valid[station_id] = reading

        return valid
    def water_level_ratio(self, reading):
        capacity = self.safe_number(
            reading.get("capacity_cm"),
            DEFAULT_CAPACITY_CM
        )

        if capacity <= 0:
            return 0.0

        return (
            reading["water_level_cm"] / capacity
        )

    def get_affected_stations(self, readings):
        affected = []

        for station_id, reading in readings.items():
            capacity = self.safe_number(
                reading.get("capacity_cm"),
                DEFAULT_CAPACITY_CM
            )

            warning = self.safe_number(
                reading.get("warning_level_cm"),
                capacity * WARNING_RATIO
            )

            if reading["water_level_cm"] >= warning:
                affected.append(station_id)

        return sorted(affected)
    def get_upstream_stations(self, station_id):
        if station_id not in self.graph:
            return []

        return sorted(
            nx.ancestors(
                self.graph,
                station_id
            )
        )

    def get_downstream_stations(self, station_id):
        if station_id not in self.graph:
            return []

        return sorted(
            nx.descendants(
                self.graph,
                station_id
            )
        )
    def readings_synchronized(self, upstream, downstream):
        upstream_time = self.parse_timestamp(
            upstream.get("timestamp")
        )

        downstream_time = self.parse_timestamp(
            downstream.get("timestamp")
        )

        if upstream_time is None or downstream_time is None:
            return False

        upstream_interval = self.safe_number(
            upstream.get("reporting_interval_sec"),
            REPORTING_INTERVAL
        )

        downstream_interval = self.safe_number(
            downstream.get("reporting_interval_sec"),
            REPORTING_INTERVAL
        )

        tolerance = max(
            upstream_interval,
            downstream_interval
        ) * 2

        difference = abs(
            (upstream_time - downstream_time).total_seconds()
        )

        return difference <= tolerance
    def analyze_segment(
        self,
        source,
        target,
        edge,
        readings,
        affected
    ):
        if source not in readings or target not in readings:
            return None

        upstream = readings[source]
        downstream = readings[target]

        if not self.readings_synchronized(
            upstream,
            downstream
        ):
            return None

        upstream_level = upstream["water_level_cm"]
        downstream_level = downstream["water_level_cm"]

        upstream_elevation = self.safe_number(
            upstream.get("elevation_cm")
        )

        downstream_elevation = self.safe_number(
            downstream.get("elevation_cm")
        )
        upstream_surface = (
            upstream_level + upstream_elevation
        )

        downstream_surface = (
            downstream_level + downstream_elevation
        )

        observed_difference = (
            upstream_surface - downstream_surface
        )

        normal_difference = self.safe_number(
            edge.get("normal_difference_cm"),
            0.0
        )

        excess_difference = (
            observed_difference - normal_difference
        )

        threshold = self.safe_number(
            edge.get("threshold_cm"),
            BLOCKAGE_THRESHOLD_CM
        )

        if threshold <= 0:
            threshold = BLOCKAGE_THRESHOLD_CM
        if source not in affected:
            return None

        if excess_difference <= threshold:
            return None

        upstream_ratio = self.water_level_ratio(
            upstream
        )

        downstream_ratio = self.water_level_ratio(
            downstream
        )

        upstream_at_risk = sorted(
            nx.ancestors(self.graph, source) | {source}
        )

        downstream_stations = sorted(
            nx.descendants(self.graph, target) | {target}
        )

        affected_upstream = sorted(
            set(upstream_at_risk).intersection(affected)
        )

        difference_risk = self.clamp(
            excess_difference / threshold * 40
        )

        water_risk = self.clamp(
            upstream_ratio * 100
        )

        connectivity_risk = self.clamp(
            len(upstream_at_risk) * 20
        )

        risk_score = (
            difference_risk * 0.45
            + water_risk * 0.35
            + connectivity_risk * 0.20
        )

        return {
            "segment_id": edge["segment_id"],
            "upstream": source,
            "downstream": target,

            "upstream_level_cm": round(
                upstream_level, 2
            ),

            "downstream_level_cm": round(
                downstream_level, 2
            ),

            "observed_difference_cm": round(
                observed_difference, 2
            ),

            "normal_difference_cm": round(
                normal_difference, 2
            ),

            "level_difference_cm": round(
                excess_difference, 2
            ),

            "threshold_cm": threshold,

            "upstream_fill_percent": round(
                upstream_ratio * 100, 2
            ),

            "downstream_fill_percent": round(
                downstream_ratio * 100, 2
            ),

            "upstream_at_risk": upstream_at_risk,
            "affected_upstream": affected_upstream,
            "downstream_stations": downstream_stations,

            "risk_score": round(
                self.clamp(risk_score), 2
            ),

            "status": "suspected_blockage",

            "reason": (
                "Abnormal upstream water accumulation "
                "relative to the connected downstream station"
            )
        }
    def analyze(self, readings):
        valid = self.prepare_readings(readings)

        affected = self.get_affected_stations(valid)

        suspects = []
        evaluated_segments = 0

        for source, target, edge in self.graph.edges(
            data=True
        ):

            if source not in valid or target not in valid:
                continue

            if not self.readings_synchronized(
                valid[source],
                valid[target]
            ):
                continue

            evaluated_segments += 1

            result = self.analyze_segment(
                source,
                target,
                edge,
                valid,
                affected
            )

            if result is not None:
                suspects.append(result)

        suspects.sort(
            key=lambda item: item["risk_score"],
            reverse=True
        )

        best = suspects[0] if suspects else {}

        total_stations = self.graph.number_of_nodes()
        total_segments = self.graph.number_of_edges()

        coverage = (
            len(valid) / total_stations * 100
            if total_stations > 0
            else 0.0
        )

        segment_coverage = (
            evaluated_segments / total_segments * 100
            if total_segments > 0
            else 0.0
        )

        missing_stations = sorted(
            set(self.graph.nodes) - set(valid)
        )

        if suspects:
            network_status = "suspected_blockage"

        elif evaluated_segments == 0:
            network_status = "insufficient_data"

        elif affected:
            network_status = "elevated_water_levels"

        elif missing_stations:
            network_status = "partial_coverage"

        elif evaluated_segments < total_segments:
            network_status = "partial_coverage"

        else:
            network_status = "normal"

        return {
            "network_status": network_status,

            "suspected_segment": best.get(
                "segment_id"
            ),

            "level_difference_cm": best.get(
                "level_difference_cm", 0.0
            ),

            "risk_score": best.get(
                "risk_score", 0.0
            ),

            "blockage_detected": bool(suspects),

            "affected_count": len(affected),
            "affected_stations": affected,

            "suspected_blockages": suspects,
            "suspected_blockage_count": len(suspects),

            "total_stations": total_stations,
            "total_segments": total_segments,

            "valid_stations": len(valid),
            "missing_stations": missing_stations,

            "evaluated_segments": evaluated_segments,

            "coverage_percent": round(
                coverage, 2
            ),

            "segment_coverage_percent": round(
                segment_coverage, 2
            ),

            "timestamp": datetime.now(
                timezone.utc
            ).isoformat()
        }
    def station_analysis(self, readings, station_id):
        result = self.analyze(readings)

        relevant = [
            item
            for item in result["suspected_blockages"]
            if station_id in item["upstream_at_risk"]
        ]

        best = relevant[0] if relevant else {}

        upstream = self.get_upstream_stations(
            station_id
        )

        downstream = self.get_downstream_stations(
            station_id
        )

        connected = set(
            upstream + downstream + [station_id]
        )

        locally_affected = sorted(
            connected.intersection(
                result["affected_stations"]
            )
        )

        station_valid = (
            station_id in self.graph
            and station_id not in result["missing_stations"]
        )

        if not station_valid:
            station_status = "insufficient_data"

        elif relevant:
            station_status = "upstream_blockage_risk"

        elif station_id in result["affected_stations"]:
            station_status = "elevated_water_level"

        elif result["network_status"] in (
            "insufficient_data",
            "partial_coverage"
        ):
            station_status = "limited_network_evidence"

        else:
            station_status = "no_local_blockage_evidence"

        return {
            **result,

            "station_id": station_id,
            "station_status": station_status,
            "station_data_valid": station_valid,

            "global_risk_score": result["risk_score"],

            "global_suspected_segment": result[
                "suspected_segment"
            ],

            "global_affected_count": result[
                "affected_count"
            ],

            "suspected_segment": best.get(
                "segment_id"
            ),

            "level_difference_cm": best.get(
                "level_difference_cm", 0.0
            ),

            "risk_score": best.get(
                "risk_score", 0.0
            ),

            "blockage_detected": bool(relevant),

            "suspected_blockages": relevant,

            "suspected_blockage_count": len(relevant),

            "affected_count": len(locally_affected),
            "affected_stations": locally_affected,

            "upstream_stations": upstream,
            "downstream_stations": downstream
        }
    def get_status(self):
        return {
            "engine": "NetworkX",
            "graph_type": "Directed Acyclic Graph",
            "loaded": bool(self.graph.number_of_nodes()),
            "total_stations": self.graph.number_of_nodes(),
            "total_segments": self.graph.number_of_edges(),
            "topology_path": str(self.topology_path),
            "blockage_threshold_cm": BLOCKAGE_THRESHOLD_CM
        }