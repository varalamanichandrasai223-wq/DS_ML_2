
"""EcoTwin geographical SUMO network inspection."""

from pathlib import Path
import json
import math
import csv
import sumolib

ROOT = Path(__file__).resolve().parents[1]

NETWORK = (
    ROOT / "simulation" / "geographical"
    / "st_kilda.net.xml"
)

REPORTS = ROOT / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)

SITES = {
    2301: (-37.856751, 144.982477),
    2302: (-37.856393, 144.983185),
    2303: (-37.857862, 144.983101),
    4832: (-37.857985, 144.980394)
}

SEARCH_RADIUS = 100.0


def main():

    if not NETWORK.is_file():
        raise FileNotFoundError(NETWORK)

    print("=" * 65)
    print("ECOTWIN - GEOGRAPHICAL NETWORK INSPECTION")
    print("=" * 65)

    net = sumolib.net.readNet(
        str(NETWORK),
        withInternal=False
    )

    edges = net.getEdges()
    nodes = net.getNodes()
    signals = net.getTrafficLights()

    passenger_edges = [
        edge for edge in edges
        if edge.allows("passenger")
    ]

    signal_nodes = [
        node for node in nodes
        if node.getType().startswith("traffic_light")
    ]

    total_length = sum(
        edge.getLength()
        for edge in edges
    )

    lane_length = sum(
        lane.getLength()
        for edge in edges
        for lane in edge.getLanes()
    )

    candidates = []

    for site_id, (lat, lon) in SITES.items():

        x, y = net.convertLonLat2XY(lon, lat)

        matches = []

        for node in signal_nodes:

            nx, ny = node.getCoord()

            distance = math.hypot(
                nx - x,
                ny - y
            )

            if distance <= SEARCH_RADIUS:

                matches.append(
                    (distance, node)
                )

        matches.sort(
            key=lambda item: item[0]
        )

        print(f"\nSCATS site: {site_id}")
        print(f"Nearby signal nodes: {len(matches)}")

        for rank, (distance, node) in enumerate(
            matches,
            start=1
        ):

            nx, ny = node.getCoord()

            node_lon, node_lat = (
                net.convertXY2LonLat(nx, ny)
            )

            incoming = [
                edge.getID()
                for edge in node.getIncoming()
                if edge.allows("passenger")
            ]

            outgoing = [
                edge.getID()
                for edge in node.getOutgoing()
                if edge.allows("passenger")
            ]

            record = {
                "site_id": site_id,
                "candidate_rank": rank,
                "sumo_node_id": node.getID(),
                "distance_m": round(distance, 3),
                "latitude": node_lat,
                "longitude": node_lon,
                "incoming_passenger_edges":
                    len(incoming),
                "outgoing_passenger_edges":
                    len(outgoing),
                "incoming_edge_ids":
                    "|".join(incoming),
                "outgoing_edge_ids":
                    "|".join(outgoing),
                "mapping_status":
                    "proximity_candidate_only"
            }

            candidates.append(record)

            print(
                f"  Rank {rank}: "
                f"{node.getID()} | "
                f"{distance:.2f} m"
            )

    fields = [
        "site_id",
        "candidate_rank",
        "sumo_node_id",
        "distance_m",
        "latitude",
        "longitude",
        "incoming_passenger_edges",
        "outgoing_passenger_edges",
        "incoming_edge_ids",
        "outgoing_edge_ids",
        "mapping_status"
    ]

    with (
        REPORTS / "geo_signal_candidates.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(candidates)

    sites_with_candidates = {
        row["site_id"]
        for row in candidates
    }

    summary = {
        "network_file": str(
            NETWORK.relative_to(ROOT)
        ),
        "total_junctions": len(nodes),
        "total_edges": len(edges),
        "passenger_accessible_edges":
            len(passenger_edges),
        "total_lanes": sum(
            len(edge.getLanes())
            for edge in edges
        ),
        "traffic_signal_controllers":
            len(signals),
        "signal_junction_nodes":
            len(signal_nodes),
        "directed_edge_length_km":
            round(total_length / 1000, 3),
        "total_lane_length_km":
            round(lane_length / 1000, 3),
        "target_scats_sites": len(SITES),
        "sites_with_signal_candidates":
            len(sites_with_candidates),
        "sites_without_signal_candidates":
            sorted(
                set(SITES) - sites_with_candidates
            ),
        "signal_mapping_candidates":
            len(candidates),
        "search_radius_m": SEARCH_RADIUS,
        "signal_identity_verified": False,
        "road_connectivity_verified": False,
        "physical_detector_mapping": False,
        "physical_demand_calibration": False
    }

    output = REPORTS / "geo_network_summary.json"

    output.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\nGEOGRAPHICAL NETWORK SUMMARY")
    print(json.dumps(summary, indent=4))

    print("\nNetwork inspection completed.")


if __name__ == "__main__":
    main()
