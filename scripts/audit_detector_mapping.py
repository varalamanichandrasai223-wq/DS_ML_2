"""EcoTwin A: document-based detector inventory and tentative ID audit.

Place this file in scripts/ and run python -m scripts.audit_detector_mapping.
Only the existing training-derived detector_quality.csv is read.
A numerical match is NOT proof of SCATS export-to-controller identity.
No SUMO lanes, calibration or physical count permissions are inferred.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITES = {
    2301: ("Punt Road / St Kilda Road", "2023-01-31", "2301/001_2301.pdf; PDF pages 2,4,6,9", 19),
    2302: ("St Kilda Road / Fitzroy Street / Punt Road / Wellington Street", "2023-01-10", "2302/001_2302.pdf; PDF pages 3,6,7,8", 29),
    2303: ("St Kilda Road / Barkly Street", "2023-01-05", "2303/001_2303.pdf; PDF pages 2,4,5", 15),
    4832: ("Fitzroy Street / Princes Street / Lakeside Drive", "2014-09-19", "4832/4750-4999/4832_files/sheet002.htm (image196.gif); sheet004.htm; sheet005.htm", 16),
}
KEYS = ("NB_SCATS_SITE", "NB_DETECTOR")
ROAD = "road_lane_candidate"
REVIEW = "road_detector_review"
ROWS = []

def add(site, ids, role, road="", arm="", group="", note=""):
    name, date, evidence, _ = SITES[site]
    for det in ids:
        ROWS.append({
            "NB_SCATS_SITE": site,
            "controller_detector_no": det,
            "site_name": name,
            "configuration_design_date": date,
            "document_role": role,
            "road_name_from_diagram": road,
            "diagram_arm": arm,
            "approach_table_signal_group": group,
            "interpretation_note": note,
            "source_reference": evidence,
            "configuration_current_in_2026": "unverified",
            "scats_export_id_equivalence": "unverified",
            "sumo_edge_id": "",
            "sumo_lane_id": "",
            "physical_demand_approved": False,
        })

# Directions refer to the printed diagram, NOT compass bearings.
# 2301: detector map and approach table.
add(2301, [1,2,3], ROAD, "Punt Road", "diagram left", "1")
add(2301, [4], ROAD, "Punt Road", "diagram left", "4", "Turn lane; detector 5 is upstream on same lane.")
add(2301, [5], REVIEW, "Punt Road", "diagram left", "4", "Upstream presence loop on same lane as 4; do not sum 4 and 5.")
add(2301, range(6,10), ROAD, "Punt Road", "diagram right", "2")
add(2301, [10,11], ROAD, "St Kilda Road", "diagram top", "3")
add(2301, [12,13,14], ROAD, "St Kilda Road", "diagram top", "5")
add(2301, range(15,18), "bicycle_loop")
add(2301, range(18,21), "emergency_vehicle_priority")
add(2301, range(21,24), "ups_input")
add(2301, range(24,30), "pedestrian_input")

# 2302: detector map, detector function tables and approach table.
add(2302, [1,26,27,28], ROAD, "Punt Road", "diagram lower right", "1")
add(2302, [2,3], ROAD, "Punt Road", "diagram lower right", "2")
add(2302, [4], REVIEW, "Wellington Street", "diagram bottom", "3", "Map shows one detector across two lanes; counting coverage requires verification.")
add(2302, [5,6,13,14,30], ROAD, "St Kilda Road", "diagram left", "4")
add(2302, [15,16], ROAD, "St Kilda Road", "diagram left", "14")
add(2302, [7,8], "tram_auto_points")
add(2302, [9,17,18,19,20], "tram_loop")
add(2302, [10,11,12], ROAD, "Fitzroy Street", "diagram top", "5")
add(2302, [21,35,36], "tram_push_button")
add(2302, [22,24], "tram_queue_loop")
add(2302, [23], REVIEW, "", "diagram central approach", "", "Broad loop across multiple lanes; no ordinary approach assignment in approach table.")
add(2302, [25,29,31], "bicycle_loop")
add(2302, [32], REVIEW, "St Kilda Road", "diagram inset", "20", "Counting loop on separate inset slip/turn lane; check export identity and coverage.")
add(2302, [33], "bicycle_push_button")
add(2302, [34], "transferred_demand")
add(2302, range(37,43), "pedestrian_input")

# 2303: detector map and detector function / approach tables.
add(2303, [1,8], "bicycle_loop")
add(2303, range(2,6), ROAD, "St Kilda Road", "diagram left", "1")
add(2303, [6,7], ROAD, "Barkly Street", "diagram bottom", "2")
add(2303, [9,13], "transferred_demand")
add(2303, [10,14], "tram_loop")
add(2303, [11], "bus_detector")
add(2303, [12,15], "tram_external_detector")
add(2303, [16], "emergency_vehicle_priority")
add(2303, [17,18], "pedestrian_input")
add(2303, [19,20], ROAD, "Barkly Street", "diagram top", "6")

# 4832: older historical specification; all entries require revision confirmation.
add(4832, [1,2,3], ROAD, "Fitzroy Street", "diagram right", "1")
add(4832, [4,5], ROAD, "Fitzroy Street", "diagram left", "2")
add(4832, [6], ROAD, "Fitzroy Street", "diagram left", "2;5", "Phase-dependent approach assignment.")
add(4832, [7,8], ROAD, "Princes Street", "diagram bottom", "3")
add(4832, [9], ROAD, "Princes Street", "diagram bottom", "", "No extending approach in table; confirm counting use.")
add(4832, [10,11,17], ROAD, "Lakeside Drive", "diagram top", "4")
add(4832, [12], REVIEW, "Lakeside Drive", "diagram top", "6;4", "Presence and phase-dependent function; confirm count use.")
add(4832, [13], "tram_detector")
add(4832, [14,16], "tram_vehicle_loop")
add(4832, [15], "transferred_demand")
add(4832, [18], "emergency_vehicle_priority")
add(4832, [19,20,21,22], "pedestrian_input")

def integer(value, label):
    n = float(value)
    if not math.isfinite(n) or not n.is_integer():
        raise ValueError(f"Invalid {label}: {value!r}")
    return int(n)

def as_bool(value):
    v = str(value).strip().lower()
    if v in {"true", "1", "1.0", "yes"}:
        return True
    if v in {"false", "0", "0.0", "no"}:
        return False
    raise ValueError(f"Unrecognized eligible value: {value!r}")

def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

def inventory():
    rows = sorted(ROWS, key=lambda r: (r["NB_SCATS_SITE"], r["controller_detector_no"]))
    keys = [(r["NB_SCATS_SITE"], r["controller_detector_no"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate controller detector reference")
    expected = {2301:29, 2302:42, 2303:20, 4832:22}
    assert Counter(r["NB_SCATS_SITE"] for r in rows) == expected
    return rows

def run(root):
    reports = root / "reports"
    metadata = root / "datasets" / "metadata"
    reports.mkdir(parents=True, exist_ok=True)
    metadata.mkdir(parents=True, exist_ok=True)
    refs = inventory()
    idx = {(r["NB_SCATS_SITE"], r["controller_detector_no"]): r for r in refs}
    write_csv(metadata / "controller_detector_inventory.csv", refs, list(refs[0]))
    quality_path = reports / "detector_quality.csv"
    with quality_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(KEYS + ("eligible",)).issubset(reader.fieldnames or []):
            raise ValueError("Expected NB_SCATS_SITE, NB_DETECTOR, eligible columns")
        quality_columns = list(reader.fieldnames)
        observed = []
        seen = set()
        for row in reader:
            site = integer(row["NB_SCATS_SITE"], "site")
            if site not in SITES:
                continue
            det = integer(row["NB_DETECTOR"], "detector")
            key = (site, det)
            if key in seen:
                raise ValueError(f"Duplicate quality key: {key}")
            seen.add(key)
            if not as_bool(row["eligible"]):
                continue
            observed.append((site, det, row))
    if not observed:
        raise ValueError("No eligible detector records for the four selected sites")
    fields = [k for k in refs[0] if k not in KEYS]
    comparison = []
    for site, det, row in sorted(observed, key=lambda x: x[:2]):
        ref = idx.get((site, det))
        extra = {k: ref[k] if ref else "" for k in fields}
        if ref is None:
            status = "no_document_number_match"
            extra["document_role"] = "unlisted_in_configuration"
        elif ref["document_role"] == ROAD:
            status = "tentative_road_lane_number_match"
        elif ref["document_role"] == REVIEW:
            status = "tentative_road_detector_needs_review"
        else:
            status = "tentative_special_function_number_match"
        name, date, evidence, _ = SITES[site]
        extra.update(
            site_name=name,
            configuration_design_date=date,
            source_reference=evidence,
            configuration_current_in_2026="unverified",
            scats_export_id_equivalence="unverified",
            physical_demand_approved=False,
            sumo_edge_id="",
            sumo_lane_id="",
        )
        # Diagnostic only; 10,000/day is an intentionally conservative review trigger,
        # NOT a known site capacity limit or a reason to discard records.
        daily = row.get("mean_daily_volume", "")
        try:
            daily = float(daily)
            flag = "review" if math.isfinite(daily) and daily > 10000 else ("not_flagged" if math.isfinite(daily) else "unknown")
        except (TypeError, ValueError):
            flag = "unknown"
        comparison.append({**row, **extra, "audit_status": status,
                           "daily_volume_review_flag": flag})
    cols = list(dict.fromkeys(quality_columns + fields + ["audit_status", "daily_volume_review_flag"]))
    write_csv(reports / "selected_detector_mapping_audit.csv", comparison, cols)
    by_site = {}
    for site, (_, _, _, prior) in SITES.items():
        c = [r for r in comparison if int(float(r["NB_SCATS_SITE"])) == site]
        statuses = Counter(r["audit_status"] for r in c)
        refs_site = [r for r in refs if r["NB_SCATS_SITE"] == site]
        by_site[str(site)] = {
            "prior_eligible_detector_count": prior,
            "actual_eligible_detector_count": len(c),
            "configured_detector_numbers": len(refs_site),
            "document_road_lane_candidates": sum(r["document_role"] == ROAD for r in refs_site),
            "document_road_review": sum(r["document_role"] == REVIEW for r in refs_site),
            "status_counts": dict(statuses),
            "daily_volume_review_flags": sum(r["daily_volume_review_flag"] == "review" for r in c),
            "candidate_ids_by_status": {
                s: [int(float(r["NB_DETECTOR"])) for r in c if r["audit_status"] == s]
                for s in sorted(statuses)
            },
            "count_matches_prior_report": len(c) == prior,
        }
    summary = {
        "configured_detector_numbers": len(refs),
        "eligible_observed_detectors": len(comparison),
        "prior_eligible_observed_detectors": 79,
        "document_role_counts": dict(Counter(r["document_role"] for r in refs)),
        "audit_status_counts": dict(Counter(r["audit_status"] for r in comparison)),
        "join_basis": "same site ID and same numeric detector label; identity not verified",
        "quality_source": "reports/detector_quality.csv (existing training-derived screening)",
        "daily_volume_review_threshold": 10000,
        "daily_volume_flag_is_rejection": False,
        "physical_detector_mapping": False,
        "configuration_revision_verified_for_2026": False,
        "scats_export_id_equivalence_verified": False,
        "physical_demand_approved_detectors": 0,
        "sites": by_site,
    }
    (reports / "detector_mapping_audit_summary.json").write_text(
        json.dumps(summary, indent=4) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=4))
    print("\nAudit completed. No detector automatically approved for physical demand.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="EcoTwin project root")
    args = parser.parse_args()
    run(args.root.resolve())
