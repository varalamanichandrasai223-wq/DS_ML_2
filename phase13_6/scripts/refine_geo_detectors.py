"""Phase 13.6: evidence-only SCATS to SUMO audit; no simulation or native DLL imports."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

CONFIG_SHA = "402e57de4aa846458f25adab424e6c2690529b13166ef26830a18b82ffcf1935"
# Manually transcribed from engineering drawings: direction of incoming traffic,
# approximate degrees clockwise from diagram north; detectors left to right
# relative to travel, NOT left to right on the printed page.
# Movement codes s=straight, l=left, r=right; ? means unclear.
# Include road-review detectors in physical order when drawn in a distinct lane.
ARMS = [
    (2301, "diagram left", "Punt Road", 0, [(1,"s"),(2,"s"),(3,"s"),(4,"r")], "PDF p2 (printed p1); D5 upstream of D4, excluded"),
    (2301, "diagram right", "Punt Road", 180, [(6,"sl"),(7,"s"),(8,"s"),(9,"s")], "PDF p2; D6 shared straight/left arrow"),
    (2301, "diagram top", "St Kilda Road", 125, [(10,"s"),(11,"s"),(12,"r"),(13,"r"),(14,"r")], "PDF p2; angled controlled right turn SG5"),
    (2302, "diagram left", "St Kilda Road", 310, [(30,"l"),(5,"s"),(6,"s"),(13,"s"),(14,"s"),(15,"r"),(16,"r")], "PDF p3 (printed p1/B); D30 left arrow; D15/16 right"),
    (2302, "diagram lower right", "Punt Road", 160, [(26,"sl"),(27,"s"),(28,"s"),(1,"s"),(2,"r"),(3,"r")], "PDF p3; six general lanes, D25 bike excluded"),
    (2302, "diagram top", "Fitzroy Street", 25, [(10,"l"),(11,"s"),(12,"s")], "PDF p3; D10 left arrow inferred from page orientation"),
    (2303, "diagram left", "St Kilda Road", 340, [(2,"sl"),(3,"s"),(4,"s"),(5,"r")], "PDF p2 (printed p1); D1 bicycle excluded"),
    (2303, "diagram bottom", "Barkly Street", 220, [(6,"s"),(7,"s")], "PDF p2; SG2 general approach; D11 bus excluded"),
    (2303, "diagram top", "Barkly Street", 15, [(19,"s"),(20,"s")], "PDF p2; SG6 general approach; D8 bicycle excluded"),
    (4832, "diagram left", "Fitzroy Street", 55, [(4,"s"),(5,"s"),(6,"r")], "4832_files/image196.gif detector map; image037.gif groups; D6 phase-dependent"),
    (4832, "diagram right", "Fitzroy Street", 235, [(1,"l"),(2,"s"),(3,"sr")], "image196.gif/image037.gif; D3 shared turn inferred"),
    (4832, "diagram bottom", "Princes Street", 325, [(7,"sl"),(8,"s"),(9,"s")], "image196.gif/image037.gif; D9 counting use unverified"),
    (4832, "diagram top", "Lakeside Drive", 145, [(17,"l"),(10,"s"),(11,"s"),(12,"r")], "image196.gif/image037.gif; D12 presence/phase-dependent, excluded from pairs"),
]
SITE_COORDS = {2301:(-37.856751,144.982477),2302:(-37.856393,144.983185),
               2303:(-37.857862,144.983101),4832:(-37.857985,144.980394)}
ANGLE, LOCAL, MIN_LENGTH = 45, 60, 5

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def read_csv(path):
    return list(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))

def zcsv(z,name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))

def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def angle_diff(a,b):
    return abs((a-b+180)%360-180)

def shape(lane):
    return [tuple(map(float, p.split(",")[:2])) for p in lane.get("shape").split()]

def bearing(points):
    x,y=points[0]; a,b=points[-1]
    return math.degrees(math.atan2(a-x,b-y))%360

def passenger(l):
    return ("allow" not in l.attrib or "passenger" in l.get("allow").split()
            or "all" in l.get("allow").split()) and not (
            {"passenger","all"} & set(l.get("disallow","").split()))

def codes(d):
    return {"L":"l","R":"r"}.get(d,d)

def key(r):
    return int(r["site_id"]),int(r["detector_id"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-zip",type=Path,required=True)
    p.add_argument("--config-zip",type=Path,required=True)
    p.add_argument("--candidates-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if sha(args.config_zip)!=CONFIG_SHA:
        raise ValueError("Configuration hash differs from manually inspected archive; re-review diagrams.")
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    paths={n:args.candidates_dir/n for n in ("geo_detector_lane_candidates.csv",
            "geo_enriched_candidate_lanes.csv","geo_detector_candidate_summary.csv")}
    original=read_csv(paths["geo_detector_lane_candidates.csv"])
    enriched=read_csv(paths["geo_enriched_candidate_lanes.csv"])
    prior=read_csv(paths["geo_detector_candidate_summary.csv"])
    with ZipFile(args.audit_zip) as z:
        net=ET.fromstring(z.read("st_kilda.net.xml"))
        osm=ET.fromstring(z.read("st_kilda.osm.xml"))
        nodes=zcsv(z,"geo_signal_candidates.csv")
        observed=zcsv(z,"selected_detector_mapping_audit.csv")
        inventory=zcsv(z,"controller_detector_inventory.csv")
        movement_csv=zcsv(z,"geo_candidate_movements.csv")
        base_lanes=zcsv(z,"geo_candidate_lanes.csv")
    osm_names={w.get("id"):next((t.get("v") for t in w.findall("tag") if t.get("k")=="name"),"") for w in osm.findall("way")}
    edges={e.get("id"):e for e in net.findall("edge") if e.get("function") is None}
    lanes={l.get("id"):(eid,l) for eid,e in edges.items() for l in e.findall("lane")}
    junctions={j.get("id") for j in net.findall("junction")}
    def road(eid):
        m=re.match(r"^-?(\d+)",eid)
        return osm_names.get(m.group(1),"") if m else ""
    node_dist={(int(n["site_id"]),n["sumo_node_id"]):float(n["distance_m"]) for n in nodes}
    node_sites=defaultdict(set)
    for s,n in node_dist: node_sites[n].add(s)
    by_edge=defaultdict(list)
    for eid,l in lanes.values():
        if passenger(l): by_edge[eid].append(l)
    # Compute lateral ordering from lane end coordinates and edge direction.
    lane_order={}
    for eid,ls in by_edge.items():
        if not ls: continue
        direction=bearing(shape(max(ls,key=lambda l:float(l.get("length")))))
        right=(math.cos(math.radians(direction)),-math.sin(math.radians(direction)))
        ordered=sorted(ls,key=lambda l: sum(a*b for a,b in zip(shape(l)[-1],right)))
        for rank,l in enumerate(ordered,1): lane_order[l.get("id")]=(rank,len(ls))
    connections=defaultdict(list); connection_keys=set()
    for c in net.findall("connection"):
        a=c.get("from")+"_"+c.get("fromLane"); b=c.get("to")+"_"+c.get("toLane")
        if a not in lanes or b not in lanes: continue
        if not (passenger(lanes[a][1]) and passenger(lanes[b][1])): continue
        d=codes(c.get("dir","?"))
        connections[a].append((b,d,c.get("tl",""),c.get("linkIndex","")))
        connection_keys.add((a,b,c.get("dir","")))
    # Same-road straight-fragment continuation is bounded; not a verified route.
    def continuation(lid,site):
        seen={lid}; q=[(lid,0,0.)]; result=set()
        start_road=road(lanes[lid][0])
        while q:
            curr,hops,dist=q.pop(0)
            for nxt,d,_,_ in connections[curr]:
                result.add(d)
                eid,l=lanes[nxt]; nd=edges[eid].get("to")
                length=float(l.get("length"))
                if (d=="s" and hops<5 and nxt not in seen and road(eid)==start_road
                    and dist+length<=50 and node_dist.get((site,nd),999)<=100):
                    seen.add(nxt); q.append((nxt,hops+1,dist+length))
        return result
    arm_by_detector={}; arm_rows=[]
    for site,arm,rname,heading,order,source in ARMS:
        for rank,(det,mov) in enumerate(order,1):
            arm_by_detector[site,det]=(arm,rname,heading,rank,len(order),mov,source)
    enrich={(int(r["site_id"]),r["lane_id"]):r for r in enriched}
    base={(int(r["site_id"]),r["lane_id"]) for r in base_lanes}
    obs={(int(r["NB_SCATS_SITE"]),int(r["NB_DETECTOR"])):r for r in observed}
    inv={(int(r["NB_SCATS_SITE"]),int(r["controller_detector_no"])):r for r in inventory}
    def metrics(site,lid,det):
        arm,rname,heading,rank,total,mov,source=arm_by_detector[site,det]
        eid,l=lanes[lid]; n=edges[eid].get("to")
        b=bearing(shape(l)); length=float(l.get("length"))
        gap=angle_diff(b,heading); distance=node_dist[site,n]
        actual_name=road(eid); actual_rank,count=lane_order[lid]
        direct={d for _,d,_,_ in connections[lid]}; trace=continuation(lid,site)
        required=set(mov)
        movement=("all_direct" if required<=direct else "all_via_bounded_trace" if required<=trace else
                  "partial" if required&trace else "not_seen")
        size=("equal" if count==total else "fewer" if count<total else "more")
        order_state=("same_rank" if actual_rank==rank else "different_rank") if size=="equal" else "not_comparable"
        geometry=gap<=ANGLE and distance<=LOCAL and length>=MIN_LENGTH
        close_sites=sorted(node_sites[n],key=lambda s:(node_dist[s,n],s))
        return dict(document_road=rname,diagram_arm=arm,diagram_heading_deg=heading,
                    diagram_lane_rank_left_to_right=rank,diagram_general_lanes=total,
                    diagram_movement_hint=mov,diagram_source=source,
                    candidate_node=n,candidate_edge=eid,candidate_lane=lid,
                    osm_road_name=actual_name,road_name_matches=actual_name==rname,
                    actual_bearing_deg=round(b,3),heading_error_deg=round(gap,3),
                    orientation_within_threshold=gap<=ANGLE,node_distance_m=distance,
                    node_within_local_radius=distance<=LOCAL,nearest_candidate_site=close_sites[0],
                    shared_candidate_node=len(close_sites)>1,lane_length_m=length,
                    lane_length_at_least_threshold=length>=MIN_LENGTH,
                    actual_passenger_lane_count=count,actual_lane_rank_left_to_right=actual_rank,
                    lane_count_comparison=size,lane_order_comparison=order_state,
                    direct_movement_codes="|".join(sorted(direct)),
                    bounded_continuation_codes="|".join(sorted(trace)),movement_comparison=movement,
                    direct_connection_targets="|".join(sorted(f"{b}:{d}:{tl}:{idx}" for b,d,tl,idx in connections[lid])),
                    geometry_screen_pass=geometry,physical_demand_approved=False)
    rows=[]
    for r in original:
        s,d=key(r); lid=r["candidate_lane"]
        m=metrics(s,lid,d)
        assert m["candidate_edge"]==r["candidate_edge"] and m["candidate_node"]==r["candidate_node"]
        assert m["road_name_matches"] and (s,lid) in enrich and (s,lid) in base
        assert obs[s,d]["audit_status"]=="tentative_road_lane_number_match"
        assert inv[s,d]["diagram_arm"]==m["diagram_arm"] and inv[s,d]["road_name_from_diagram"]==m["document_road"]
        assert r["physical_demand_approved"].lower()=="false"
        # Keep all original rows; rank is for review, not a physical assignment.
        flags=[]
        if not m["orientation_within_threshold"]: flags.append("orientation_conflict")
        if not m["node_within_local_radius"]: flags.append("outside_local_radius")
        if not m["lane_length_at_least_threshold"]: flags.append("short_fragment")
        if m["lane_count_comparison"]!="equal": flags.append("lane_count_mismatch")
        elif m["lane_order_comparison"]!="same_rank": flags.append("lane_order_mismatch")
        if m["movement_comparison"]!="all_direct": flags.append("movement_not_fully_direct")
        if m["nearest_candidate_site"]!=s: flags.append("nearer_other_site")
        if m["shared_candidate_node"]: flags.append("shared_node")
        status=("stronger_geometry_review" if m["geometry_screen_pass"] and m["lane_order_comparison"]=="same_rank"
                and m["movement_comparison"]=="all_direct" and m["nearest_candidate_site"]==s
                else "geometry_review" if m["geometry_screen_pass"] else "outside_geometry_screen")
        rows.append(dict(site_id=s,detector_id=d,prior_bearing_deg=r["bearing_deg"],
                         signal_group=r["signal_group"],**m,review_status=status,
                         review_flags="|".join(flags),configuration_revision_verified=False,
                         export_id_equivalence_verified=False))
    def ranking(r):
        return (not r["geometry_screen_pass"],r["nearest_candidate_site"]!=r["site_id"],
                r["lane_order_comparison"]!="same_rank",
                ["all_direct","all_via_bounded_trace","partial","not_seen"].index(r["movement_comparison"]),
                r["heading_error_deg"],r["node_distance_m"],r["candidate_lane"])
    groups=defaultdict(list)
    for r in rows: groups[key(r)].append(r)
    ordered=[]; summary=[]; shortlist=[]; alternatives=[]
    for (s,d),rs in sorted(groups.items()):
        rs.sort(key=ranking)
        for i,r in enumerate(rs,1):
            r["review_rank"]=i; ordered.append(r)
        good=[r for r in rs if r["geometry_screen_pass"]]
        shortlist.extend(good)
        # Different road name alternatives on same directional arm. Do not mix with exact-name list.
        alt=[]
        for (site,lid),e in sorted(enrich.items()):
            if site!=s or lid not in lane_order or road(lanes[lid][0]) in ("",rs[0]["document_road"]): continue
            m=metrics(s,lid,d)
            if m["geometry_screen_pass"]:
                alt.append(dict(site_id=s,detector_id=d,**m,review_status="different_road_name_hypothesis"))
        alternatives.extend(alt)
        summary.append(dict(site_id=s,detector_id=d,document_road=rs[0]["document_road"],
                            diagram_arm=rs[0]["diagram_arm"],prior_pairs=len(rs),geometry_review_pairs=len(good),
                            stronger_review_pairs=sum(r["review_status"]=="stronger_geometry_review" for r in good),
                            other_road_hypotheses=len(alt),top_review_lane=good[0]["candidate_lane"] if good else "",
                            status="review_only" if good else "no_exact_name_geometry_candidate",
                            physical_demand_approved=False,approved_edge="",approved_lane=""))
    for s,arm,rname,h,order,source in ARMS:
        part=[r for r in ordered if r["site_id"]==s and r["diagram_arm"]==arm]
        passing=[r for r in part if r["geometry_screen_pass"]]
        arm_rows.append(dict(site_id=s,diagram_arm=arm,document_road=rname,heading_deg=h,
                    diagram_order_left_to_right="|".join(str(d) for d,_ in order),
                    movement_hints="|".join(f"{d}:{m}" for d,m in order),diagram_general_lanes=len(order),
                    prior_unique_lanes=len({r["candidate_lane"] for r in part}),
                    geometry_unique_lanes=len({r["candidate_lane"] for r in passing}),
                    geometry_edges="|".join(sorted({r["candidate_edge"] for r in passing})),
                    actual_lane_counts_on_passing_edges="|".join(map(str,sorted({r["actual_passenger_lane_count"] for r in passing}))),
                    source=source,physical_demand_approved=False))
    prior_counts={key(r):int(r["candidate_lanes"]) for r in prior}
    checks={
        "original_pair_count_1225":len(original)==len(ordered)==1225,
        "original_pair_keys_unique":len({(*key(r),r["candidate_lane"]) for r in ordered})==1225,
        "all_49_detectors_preserved":len(groups)==49 and set(groups)==set(prior_counts),
        "prior_counts_match":all(len(rs)==prior_counts[k] for k,rs in groups.items()),
        "all_candidate_nodes_exist":all(r["candidate_node"] in junctions for r in ordered),
        "all_candidate_lanes_passenger":all(r["candidate_lane"] in lane_order for r in ordered),
        "movement_csv_connections_exist":all((r["from_lane"],r["to_lane"],r["direction"]) in connection_keys for r in movement_csv),
        "eligible_observed_count_79":len(observed)==79,
        "inventory_count_113":len(inventory)==113,
        "original_pairs_partitioned":len(shortlist)+sum(not r["geometry_screen_pass"] for r in ordered)==len(ordered),
        "no_approvals":not any(r["physical_demand_approved"] for r in ordered+alternatives+summary+arm_rows),
        "all_four_sites":set(s for s,d in groups)==set(SITE_COORDS),
    }
    # Geometry inventory: one row per site/lane from prior enriched pool; includes
    # short fragments and nonmatching names, with directly parsed XML evidence.
    geometry_inventory=[]
    for (s,lid),r in sorted(enrich.items()):
        eid,l=lanes[lid]; n=edges[eid].get("to")
        assert lid in lane_order and (s,lid) in base and n==r["sumo_node_id"]
        assert r["osm_road_name"]==road(eid)
        rank,count=lane_order[lid]
        geometry_inventory.append(dict(site_id=s,edge_id=eid,lane_id=lid,node_id=n,
            osm_road_name=road(eid),length_m=float(l.get("length")),bearing_deg=round(bearing(shape(l)),3),
            passenger_lane_count=count,lane_rank_left_to_right=rank,node_distance_m=node_dist[s,n],
            direct_passenger_movements="|".join(sorted({d for _,d,_,_ in connections[lid]})),
            end_x_m=shape(l)[-1][0],end_y_m=shape(l)[-1][1],
            physical_demand_approved=False))
    checks["enriched_geometry_rows_reconciled"]=len(geometry_inventory)==len(enriched)
    for name,table in [("network_lane_geometry_inventory",geometry_inventory),("refined_detector_pair_audit",ordered),("refined_detector_shortlist",shortlist),
                       ("refined_detector_summary",summary),("approach_geometry_comparison",arm_rows),
                       ("different_road_review_hypotheses",alternatives)]:
        write_csv(out/(name+".csv"),table)
    # Preserve excluded records, including special functions, unmatched and review-only.
    excluded=[dict(site_id=s,detector_id=d,audit_status=r["audit_status"],document_role=r["document_role"],
                   interpretation_note=r["interpretation_note"],physical_demand_approved=False)
              for (s,d),r in sorted(obs.items()) if (s,d) not in groups]
    write_csv(out/"excluded_observed_detectors.csv",excluded)
    checks["all_79_observed_accounted_for"]=len(excluded)+len(summary)==79
    sensitivity=[]
    for angle in (30,45,60):
        for radius in (40,60,80,100):
            for min_length in (0.2,5,10):
                for site in (0,*SITE_COORDS):
                    pool=[r for r in ordered if site==0 or r["site_id"]==site]
                    selected=[r for r in pool if r["heading_error_deg"]<=angle
                        and r["node_distance_m"]<=radius and r["lane_length_m"]>=min_length]
                    sensitivity.append(dict(site_id=site or "ALL",heading_deg_max=angle,
                        node_radius_m=radius,min_lane_length_m=min_length,pairs=len(selected),
                        detectors=len({key(r) for r in selected}),physical_demand_approved=False))
    write_csv(out/"geometry_threshold_sensitivity.csv",sensitivity)
    report=dict(phase="13.6",input_sha256={"config_zip":sha(args.config_zip),"audit_zip":sha(args.audit_zip),
                **{name:sha(path) for name,path in paths.items()}},
                thresholds={"heading_error_deg_max":ANGLE,"candidate_node_distance_m_max":LOCAL,"lane_length_m_min":MIN_LENGTH},
                original_pairs=len(ordered),detectors=len(groups),geometry_review_pairs=len(shortlist),
                geometry_rejected_pairs=len(ordered)-len(shortlist),unique_original_lanes=len({r["candidate_lane"] for r in ordered}),
                stronger_geometry_review_pairs=sum(r["review_status"]=="stronger_geometry_review" for r in ordered),
                different_road_hypothesis_pairs=len(alternatives),excluded_observed_detectors=len(excluded),
                detectors_with_geometry_candidates=sum(bool(r["geometry_review_pairs"]) for r in summary),
                detectors_without_geometry_candidates=sum(not r["geometry_review_pairs"] for r in summary),
                approved_mappings=0,physical_detector_mapping=False,physical_demand_calibration=False,
                site_results={str(s):dict(detectors=sum(r["site_id"]==s for r in summary),
                    original_pairs=sum(r["site_id"]==s for r in ordered),geometry_review_pairs=sum(r["site_id"]==s for r in shortlist),
                    detectors_with_geometry_candidates=sum(r["site_id"]==s and bool(r["geometry_review_pairs"]) for r in summary),
                    stronger_review_pairs=sum(r["site_id"]==s and r["review_status"]=="stronger_geometry_review" for r in ordered))
                    for s in SITE_COORDS},checks=checks,passed=all(checks.values()))
    (out/"phase13_6_validation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    if not report["passed"]: raise SystemExit("Validation failed; do not use outputs.")

if __name__=="__main__":
    main()
