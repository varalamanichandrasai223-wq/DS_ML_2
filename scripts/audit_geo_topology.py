
"""EcoTwin geographical network topology audit."""

from pathlib import Path
from collections import defaultdict, Counter
import csv
import json
import math

import pandas as pd
import sumolib

ROOT = Path(__file__).resolve().parents[1]

NETWORK = (
    ROOT / "simulation" / "geographical"
    / "st_kilda.net.xml"
)

REPORTS = ROOT / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)


def write_csv(filename, records):

    pd.DataFrame(records).to_csv(
        REPORTS / filename,
        index=False
    )


def main():

    print("=" * 65)
    print("ECOTWIN - GEOGRAPHICAL TOPOLOGY AUDIT")
    print("=" * 65)

    net = sumolib.net.readNet(str(NETWORK))

    candidates = pd.read_csv(
        REPORTS / "geo_signal_candidates.csv",
        dtype={"sumo_node_id": str}
    )

    passenger_edges = {
        edge.getID(): edge
        for edge in net.getEdges()
        if edge.allows("passenger")
    }

    adjacency = defaultdict(set)
    reverse = defaultdict(set)

    edge_records = []

    for edge_id, edge in passenger_edges.items():

        permitted = set()

        for target, connections in edge.getOutgoing().items():

            if target.getID() not in passenger_edges:
                continue

            for connection in connections:

                if (
                    connection.getFromLane().allows("passenger")
                    and connection.getToLane().allows("passenger")
                ):
                    permitted.add(target.getID())

        adjacency[edge_id].update(permitted)

        for target in permitted:
            reverse[target].add(edge_id)

        lanes = [
            lane for lane in edge.getLanes()
            if lane.allows("passenger")
        ]

        edge_records.append({
            "edge_id": edge_id,
            "road_name": edge.getName(),
            "from_node": edge.getFromNode().getID(),
            "to_node": edge.getToNode().getID(),
            "length_m": round(edge.getLength(), 3),
            "speed_kmh": round(edge.getSpeed() * 3.6, 2),
            "passenger_lanes": len(lanes),
            "permitted_successors": len(permitted),
            "successor_ids": "|".join(sorted(permitted))
        })

    write_csv(
        "geo_passenger_edges.csv",
        edge_records
    )

    # Weak connectivity of the passenger edge graph.
    unseen = set(passenger_edges)
    components = []

    while unseen:

        start = min(unseen)
        unseen.remove(start)

        stack = [start]
        component = {start}

        while stack:

            current = stack.pop()

            neighbours = (
                adjacency[current]
                | reverse[current]
            )

            for neighbour in neighbours:

                if neighbour in unseen:

                    unseen.remove(neighbour)
                    component.add(neighbour)
                    stack.append(neighbour)

        components.append(component)

    components.sort(key=len, reverse=True)

    largest = components[0] if components else set()

    # Identify candidate nodes shared between SCATS sites.
    site_counts = (
        candidates.groupby("sumo_node_id")["site_id"]
        .nunique()
        .to_dict()
    )

    controller_map = defaultdict(set)

    for tls in net.getTrafficLights():

        for incoming, outgoing, index in tls.getConnections():

            node_id = (
                incoming.getEdge()
                .getToNode()
                .getID()
            )

            controller_map[node_id].add(tls.getID())

    signal_records = []
    movement_records = []
    lane_records = []

    for row in candidates.itertuples(index=False):

        node = net.getNode(row.sumo_node_id)

        incoming = [
            edge for edge in node.getIncoming()
            if edge.allows("passenger")
        ]

        outgoing = [
            edge for edge in node.getOutgoing()
            if edge.allows("passenger")
        ]

        movements = []

        for edge in incoming:

            for target, connections in edge.getOutgoing().items():

                if target not in outgoing:
                    continue

                for connection in connections:

                    from_lane = connection.getFromLane()
                    to_lane = connection.getToLane()

                    if not (
                        from_lane.allows("passenger")
                        and to_lane.allows("passenger")
                    ):
                        continue

                    record = {
                        "site_id": row.site_id,
                        "sumo_node_id": row.sumo_node_id,
                        "from_edge": edge.getID(),
                        "from_road": edge.getName(),
                        "from_lane": from_lane.getID(),
                        "to_edge": target.getID(),
                        "to_road": target.getName(),
                        "to_lane": to_lane.getID(),
                        "direction": connection.getDirection(),
                        "tls_id": connection.getTLSID(),
                        "tls_link_index":
                            connection.getTLLinkIndex()
                    }

                    movements.append(record)
                    movement_records.append(record)

        for edge in incoming:

            for lane in edge.getLanes():

                if not lane.allows("passenger"):
                    continue

                shape = lane.getShape()

                bearing = None

                if len(shape) >= 2:

                    x1, y1 = shape[-2]
                    x2, y2 = shape[-1]

                    bearing = (
                        math.degrees(
                            math.atan2(x2 - x1, y2 - y1)
                        ) + 360
                    ) % 360

                lane_records.append({
                    "site_id": row.site_id,
                    "sumo_node_id": row.sumo_node_id,
                    "edge_id": edge.getID(),
                    "road_name": edge.getName(),
                    "lane_id": lane.getID(),
                    "lane_index": lane.getIndex(),
                    "lane_length_m": lane.getLength(),
                    "travel_bearing_deg": bearing,
                    "mapping_status": "unverified_candidate"
                })

        roads = sorted({
            edge.getName()
            for edge in incoming + outgoing
            if edge.getName()
        })

        directions = Counter(
            item["direction"]
            for item in movements
        )

        signal_records.append({
            "site_id": row.site_id,
            "sumo_node_id": row.sumo_node_id,
            "distance_m": row.distance_m,
            "controller_ids": "|".join(
                sorted(controller_map[row.sumo_node_id])
            ),
            "incoming_passenger_edges": len(incoming),
            "outgoing_passenger_edges": len(outgoing),
            "passenger_movements": len(movements),
            "road_names": "|".join(roads),
            "movement_types": json.dumps(dict(directions)),
            "shared_between_sites":
                site_counts[row.sumo_node_id] > 1,
            "passenger_relevant": bool(movements),
            "mapping_status": "unverified_candidate"
        })

    write_csv(
        "geo_signal_topology.csv",
        signal_records
    )

    write_csv(
        "geo_candidate_movements.csv",
        movement_records
    )

    write_csv(
        "geo_candidate_lanes.csv",
        lane_records
    )

    topology = pd.DataFrame(signal_records)

    relevant = topology[
        topology["passenger_relevant"]
    ]

    shared_nodes = [
        node_id
        for node_id, count in site_counts.items()
        if count > 1
    ]

    site_summary = {}

    for site_id, group in topology.groupby("site_id"):

        site_summary[str(site_id)] = {
            "candidate_records": len(group),
            "passenger_relevant_candidates": int(
                group["passenger_relevant"].sum()
            ),
            "shared_candidate_records": int(
                group["shared_between_sites"].sum()
            ),
            "passenger_movement_records": int(
                group["passenger_movements"].sum()
            )
        }

    summary = {
        "passenger_edges": len(passenger_edges),
        "weakly_connected_components": len(components),
        "largest_component_edges": len(largest),
        "largest_component_pct": round(
            100 * len(largest)
            / max(1, len(passenger_edges)),
            3
        ),
        "component_sizes": [
            len(component)
            for component in components
        ],
        "edges_without_passenger_successors": sum(
            not adjacency[edge_id]
            for edge_id in passenger_edges
        ),
        "edges_without_passenger_predecessors": sum(
            not reverse[edge_id]
            for edge_id in passenger_edges
        ),
        "signal_candidate_records": len(topology),
        "unique_candidate_nodes": int(
            topology["sumo_node_id"].nunique()
        ),
        "passenger_relevant_candidate_records": len(relevant),
        "shared_candidate_nodes": len(shared_nodes),
        "shared_node_ids": sorted(shared_nodes),
        "candidate_movement_records": len(movement_records),
        "candidate_lane_records": len(lane_records),
        "sites": site_summary,
        "signal_identity_verified": False,
        "directed_route_feasibility_verified": False,
        "physical_detector_mapping": False,
        "physical_demand_calibration": False
    }

    (REPORTS / "geo_topology_summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\nTOPOLOGY SUMMARY")
    print(json.dumps(summary, indent=4))

    print("\nPASSENGER-RELEVANT SIGNAL CANDIDATES")

    columns = [
        "site_id",
        "sumo_node_id",
        "distance_m",
        "controller_ids",
        "passenger_movements",
        "road_names"
    ]

    print(
        relevant[columns].to_string(index=False)
    )

    print("\nTopology audit completed.")


if __name__ == "__main__":
    main()
