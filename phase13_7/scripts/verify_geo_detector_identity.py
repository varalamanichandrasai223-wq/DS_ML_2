"""EcoTwin Phase 13.7 - read-only evidence closure; never approves mappings."""
import argparse,csv,hashlib,heapq,io,itertools,json,math,re
from collections import defaultdict,Counter
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def zcsv(z,name): return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))
def write(path,rows):
    if not rows: raise ValueError('empty output '+str(path))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def require(condition,message):
    if not condition: raise ValueError(message)
def isfalse(v): return str(v).lower()=='false'
def dk(r): return int(r['site_id']),int(r['detector_id'])
def pk(r): return (*dk(r),r['candidate_lane'])
def obskey(r): return int(r['NB_SCATS_SITE']),int(r['NB_DETECTOR'])
def passenger(l):
    return ('allow' not in l.attrib or bool({'passenger','all'} & set(l.get('allow','').split()))) and not bool({'passenger','all'} & set(l.get('disallow','').split()))
def angle(a,b): return abs((a-b+180)%360-180)

class Network:
    def __init__(self,z):
        net=ET.fromstring(z.read('st_kilda.net.xml')); osm=ET.fromstring(z.read('st_kilda.osm.xml'))
        self.edges={e.get('id'):e for e in net.findall('edge') if not e.get('function')}
        self.nodes={j.get('id'):j for j in net.findall('junction')}
        self.lanes={l.get('id'):(e,l) for e in self.edges.values() for l in e.findall('lane') if passenger(l)}
        names={w.get('id'):next((t.get('v') for t in w.findall('tag') if t.get('k')=='name'),'') for w in osm.findall('way')}
        self.road={}
        for lid,(e,l) in self.lanes.items():
            m=re.match(r'^-?(\d+)',e.get('id'));self.road[lid]=names.get(m.group(1),'') if m else ''
        self.forward=defaultdict(list);self.backward=defaultdict(list);self.tls=defaultdict(set)
        for c in net.findall('connection'):
            a=c.get('from')+'_'+c.get('fromLane');b=c.get('to')+'_'+c.get('toLane')
            if a not in self.lanes or b not in self.lanes: continue
            d=c.get('dir','?').lower()
            self.forward[a].append((b,d));self.backward[b].append((a,d))
            if c.get('tl'):self.tls[a].add(c.get('tl'))
        for graph in (self.forward,self.backward):
            for k in graph: graph[k]=sorted(set(graph[k]))
        self.length={lid:float(l.get('length')) for lid,(e,l) in self.lanes.items()}
    def bearing(self,lid):
        _,l=self.lanes[lid];p=l.get('shape').split()
        a,b=map(float,p[0].split(',')[:2]);c,d=map(float,p[-1].split(',')[:2])
        return math.degrees(math.atan2(c-a,d-b))%360
    def path(self,start,target_name,forward=True,straight_only=True,budget=150,max_hops=12):
        # Explore actual lane-to-lane connections; path cost is sum of intermediate
        # lane lengths, not a measured travel distance; start and target omitted.
        graph=self.forward if forward else self.backward
        q=[(0.,0,start,(start,),())];best={}
        while q:
            cost,hops,lid,path,dirs=heapq.heappop(q)
            k=(lid,hops)
            if best.get(k,float('inf'))<=cost:continue
            best[k]=cost
            if hops and self.road[lid]==target_name:
                # Return paths in actual traffic direction, even for reverse search.
                return (path if forward else path[::-1],dirs if forward else dirs[::-1],cost)
            if hops>=max_hops:continue
            next_cost=cost+(self.length[lid] if hops else 0.)
            if next_cost>budget:continue
            for nxt,d in graph.get(lid,()):
                if nxt in path or (straight_only and d!='s'):continue
                heapq.heappush(q,(next_cost,hops+1,nxt,path+(nxt,),dirs+(d,)))
        return None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase136',type=Path,required=True)
    p.add_argument('--audit-zip',type=Path,required=True)
    p.add_argument('--config-zip',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train-dir',type=Path,help='optional existing training Parquet directory; no data changed')
    a=p.parse_args();o=a.output;o.mkdir(parents=True,exist_ok=True)
    files={name:a.phase136/(name+'.csv') for name in ('refined_detector_pair_audit','refined_detector_shortlist','different_road_review_hypotheses','refined_detector_summary','approach_geometry_comparison','network_lane_geometry_inventory')}
    v=json.loads((a.phase136/'phase13_6_validation.json').read_text(encoding='utf-8'))
    require(v['passed'] and v['approved_mappings']==0 and all(v['checks'].values()),'Phase 13.6 validation is not clean')
    require(sha(a.config_zip)==v['input_sha256']['config_zip'] and sha(a.audit_zip)==v['input_sha256']['audit_zip'],'input archive hash differs from Phase 13.6')
    data={name:load(path) for name,path in files.items()}
    allpairs=data['refined_detector_pair_audit']; exact=data['refined_detector_shortlist']; alt=data['different_road_review_hypotheses']; dets=data['refined_detector_summary']
    require(len(allpairs)==1225 and len(exact)==57 and len(alt)==142 and len(dets)==49,'unexpected row counts')
    require(all(isfalse(r['physical_demand_approved']) for table in data.values() for r in table),'unexpected prior approval')
    require(len({pk(r) for r in allpairs})==1225 and len({pk(r) for r in alt})==142,'duplicate keys')
    require({pk(r) for r in exact}=={pk(r) for r in allpairs if r['geometry_screen_pass']=='True'},'shortlist differs from audit')
    require(not ({pk(r) for r in exact}&{pk(r) for r in alt}),'exact and alternative pairs overlap')
    with ZipFile(a.audit_zip) as z:
        n=Network(z);obs=zcsv(z,'selected_detector_mapping_audit.csv');inventory=zcsv(z,'controller_detector_inventory.csv');nodes=zcsv(z,'geo_signal_candidates.csv');top=zcsv(z,'geo_signal_topology.csv')
    ob={obskey(r):r for r in obs}
    require(len(ob)==79 and len(inventory)==113,'unexpected observed/inventory count')
    nd={(int(r['site_id']),r['sumo_node_id']):float(r['distance_m']) for r in nodes}
    require(len({dk(r) for r in dets})==49 and {dk(r) for r in dets}=={dk(r) for r in allpairs},'detector keys inconsistent')
    path_cache={}
    def evidence(r):
        lid=r['candidate_lane'];road=r['document_road']
        require(lid in n.lanes and n.road[lid]==r['osm_road_name'],'network name mismatch '+lid)
        require(n.lanes[lid][0].get('id')==r['candidate_edge'] and n.lanes[lid][0].get('to')==r['candidate_node'],'network identity mismatch')
        require(abs(n.bearing(lid)-float(r['actual_bearing_deg']))<.002,'bearing mismatch')
        k=(lid,road)
        if k not in path_cache:
            candidates=[]
            for straight in (True,False):
                for forward in (True,False):
                    hit=n.path(lid,road,forward,straight)
                    if hit:candidates.append((not straight,hit[2],len(hit[0]),not forward,hit))
                if candidates:break
            path_cache[k]=min(candidates) if candidates else None
        hit=path_cache[k]
        if hit:
            turned,cost,hops,reverse,(path,dirs,_)=hit
            target=path[0] if reverse else path[-1]
            relation='straight_name_transition' if not turned else 'connected_via_turn_not_alias'
            target_node=n.lanes[target][0].get('to')
        else:
            cost='';path=();dirs=();target='';target_node='';relation='no_bounded_name_transition'
        return dict(relation=relation,transition_direction=('document_to_candidate' if reverse else 'candidate_to_document') if hit else '',
                    lane_path='|'.join(path),connection_directions='|'.join(dirs),intermediate_lane_length_m=round(cost,3) if hit else '',
                    target_name_lane=target,target_node=target_node,target_site_distance_m=nd.get((dk(r)[0],target_node),''),
                    target_heading_error_deg=round(angle(n.bearing(target),float(r['diagram_heading_deg'])),3) if target else '',
                    road_alias_verified=False)
    alternatives=[]
    for r in alt:
        e=evidence(r)
        alternatives.append(dict(**r,**e,identity_decision='hold_different_road_name',required_evidence='current road naming and controller lane/loop survey; export identifier equivalence'))
    # All 57 retained exact pairs reviewed, plus all 142 alternate pairs kept separate.
    lane_users=defaultdict(set)
    for r in exact+alt:lane_users[r['candidate_lane']].add(dk(r))
    refined=[]
    for r in exact:
        users=lane_users[r['candidate_lane']]-{dk(r)}
        stronger=r['review_status']=='stronger_geometry_review'
        refined.append(dict(**r,other_detector_keys_sharing_candidate='|'.join(f'{s}:{d}' for s,d in sorted(users)),
            collision_risk=bool(users),controller_revision_verified=False,export_number_equivalence_verified=False,
            measured_loop_position_verified=False,identity_decision='priority_field_verification' if stronger else 'hold_geometric_review'))
    # 2302: full candidate edge/arm inventory includes candidates excluded by 60 m screen.
    edgegroups=defaultdict(list)
    for r in allpairs+alt:
        if r['site_id']=='2302':edgegroups[(r['diagram_arm'],r['candidate_edge'],r['road_name_matches'])].append(r)
    geo=[]
    for (arm,eid,match),rows in sorted(edgegroups.items()):
        r=rows[0];e=n.edges[eid];lids=sorted({x['candidate_lane'] for x in rows})
        node=e.get('to');other=[(d,s) for (s,j),d in nd.items() if j==node]
        geo.append(dict(site_id=2302,diagram_arm=arm,document_road=r['document_road'],actual_road=r['osm_road_name'],
            exact_name_match=match,edge_id=eid,from_node=e.get('from'),to_node=node,
            to_node_distance_m=nd[2302,node],nearest_candidate_site=min(other)[1],
            distance_to_2301_m=nd.get((2301,node),''),candidate_lanes=len(lids),lane_ids='|'.join(lids),
            general_lanes_diagram=r['diagram_general_lanes'],passenger_lanes_network=r['actual_passenger_lane_count'],
            min_heading_error_deg=min(float(x['heading_error_deg']) for x in rows),
            max_lane_length_m=max(float(x['lane_length_m']) for x in rows),
            tls_ids='|'.join(sorted(set().union(*(n.tls[l] for l in lids)))),
            geometry_pass_pairs=sum(x['geometry_screen_pass']=='True' for x in rows),
            blockers='|'.join(k for k,b in [('different_name',match!='True'),('outside_60m',nd[2302,node]>60),
                ('heading_conflict_all_lanes',all(float(x['heading_error_deg'])>45 for x in rows)),
                ('all_short_fragments',all(float(x['lane_length_m'])<5 for x in rows)),
                ('lane_count_mismatch',r['actual_passenger_lane_count']!=r['diagram_general_lanes']),
                ('nearer_other_site',min(other)[1]!=2302)] if b),
            physical_demand_approved=False))
    junctions=[]
    for r in sorted((r for r in top if r['site_id']=='2302'),key=lambda x:float(x['distance_m'])):
        j=r['sumo_node_id'];incoming=[l for l,(e,_) in n.lanes.items() if e.get('to')==j]
        outgoing=[l for l,(e,_) in n.lanes.items() if e.get('from')==j]
        in_edges={n.lanes[l][0].get('id') for l in incoming};out_edges={n.lanes[l][0].get('id') for l in outgoing}
        moves=[(l,b,d) for l in incoming for b,d in n.forward[l]]
        names_in=sorted({n.road[l] for l in incoming if n.road[l]});names_out=sorted({n.road[l] for l in outgoing if n.road[l]})
        junctions.append(dict(site_id=2302,node_id=j,distance_2302_m=r['distance_m'],distance_2301_m=nd.get((2301,j),''),
            shared_2301=(2301,j) in nd,xml_junction_type=n.nodes[j].get('type'),incoming_edges=len(in_edges),outgoing_edges=len(out_edges),
            direct_passenger_connections=len(moves),incoming_road_names='|'.join(names_in),outgoing_road_names='|'.join(names_out),
            tls_ids='|'.join(sorted(set().union(*(n.tls[l] for l in incoming)))) if incoming else '',
            short_incoming_edges='|'.join(sorted(e for e in in_edges if max(n.length[l] for l in incoming if n.lanes[l][0].get('id')==e)<5)),
            grouping_status='proximity_only_not_controller_identity',physical_demand_approved=False))
    # Candidate overlap is ambiguity, not proof of duplicate observed counts.
    collisions=[]
    for lid,users in sorted(lane_users.items()):
        if len(users)>1:
            collisions.append(dict(lane_id=lid,detector_keys='|'.join(f'{s}:{d}' for s,d in sorted(users)),detector_count=len(users),
                crosses_sites=len({s for s,d in users})>1,observed_duplicate_proven=False,action='do_not_sum_as_unique_vehicle_counts'))
    reviews=[]
    for k,r in sorted(ob.items()):
        s,d=k;ex=[x for x in refined if dk(x)==k];al=[x for x in alternatives if dk(x)==k]
        status=r['audit_status'];note=r['interpretation_note']
        reasons=[]
        if s==2301 and d in (4,5):reasons.append('documented_same_lane_upstream_loop_4_5')
        if status=='tentative_road_detector_needs_review':reasons.append('nonstandard_coverage_or_presence')
        if status=='tentative_special_function_number_match':reasons.append('special_function_not_general_count')
        if status=='no_document_number_match':reasons.append('unmatched_export_id')
        if any(x['collision_risk'] for x in ex) or any(len(lane_users[x['candidate_lane']])>1 for x in al):reasons.append('shared_candidate_lane_ambiguity')
        if r['daily_volume_review_flag']!='not_flagged':reasons.append('high_daily_volume_review')
        if note:reasons.append('document_note')
        stronger=sum(x['identity_decision']=='priority_field_verification' for x in ex)
        reviews.append(dict(site_id=s,detector_id=d,prior_status=status,document_role=r['document_role'],document_note=note,
            mean_daily_volume=r['mean_daily_volume'],daily_volume_review_flag=r['daily_volume_review_flag'],
            exact_review_pairs=len(ex),alternative_pairs=len(al),stronger_review_pairs=stronger,
            duplicate_risk_flags='|'.join(reasons),duplicate_observed_measurement_verified=False,
            approved_lane='',physical_demand_approved=False,identity_status='priority_field_verification' if stronger else 'unverified'))
    # Optional evidence screening using the real training files supplied locally.
    # Compare within each site plus cross-site shared-candidate keys, pairwise finite observations; exact
    # equality is suspicious, not proof of same vehicle counting.
    within_site_pairs={pair for s in {k[0] for k in ob} for pair in itertools.combinations(sorted(k for k in ob if k[0]==s),2)}
    cross_site_pairs={pair for users in lane_users.values() for pair in itertools.combinations(sorted(users),2) if pair[0][0]!=pair[1][0]}
    comparison_pairs=sorted(within_site_pairs|cross_site_pairs)
    series_rows=[];series_status='not_run_training_data_not_supplied'
    if a.train_dir:
        import pandas as pd
        import numpy as np
        dates=[f'202611{i:02d}' for i in range(1,21)]
        cols=['NB_SCATS_SITE','NB_DETECTOR']+[f'V{i:02d}' for i in range(96)]
        store=defaultdict(list)
        for day in dates:
            f=a.train_dir/f'scats_{day}.parquet'
            df=pd.read_parquet(f,columns=cols)
            df=df[df.NB_SCATS_SITE.isin({s for s,d in ob})]
            df=df.set_index(cols[:2])
            require(not df.index.duplicated().any(),'duplicate detector/day keys '+day)
            for k in ob:
                require(k in df.index,'missing eligible detector '+str(k)+' '+day)
                store[k].extend(df.loc[k,cols[2:]].to_numpy(dtype=float,na_value=np.nan))
        for k1,k2 in comparison_pairs:
            x=np.array(store[k1]);y=np.array(store[k2]);mask=np.isfinite(x)&np.isfinite(y)&(x>=0)&(y>=0)
            x=x[mask];y=y[mask];positive=(x>0)|(y>0);xp=x[positive];yp=y[positive]
            eq=float(np.mean(xp==yp)) if len(xp) else None
            corr=float(np.corrcoef(x,y)[0,1]) if len(x)>1 and x.std()>0 and y.std()>0 else None
            series_rows.append(dict(site_a=k1[0],detector_a=k1[1],site_b=k2[0],detector_b=k2[1],joint_valid_intervals=len(x),
                joint_nonzero_intervals=len(xp),nonzero_equality_fraction=round(eq,6) if eq is not None else '',
                pearson_r=round(corr,6) if corr is not None and math.isfinite(corr) else '',
                review_flag='near_identical_nonzero_counts' if eq is not None and len(xp)>=96 and eq>=.99 else 'no_exact_duplicate_flag',
                observed_duplicate_proven=False))
        series_status='training_only_screen_completed'
        write(o/'training_duplicate_series_screen.csv',series_rows)
    else:
        # Do not leave a stale output masquerading as the current run.
        require(not (o/'training_duplicate_series_screen.csv').exists(),'existing training screen: rerun with --train-dir or choose a fresh output directory')
    # Explicit all-detector closure and a prioritized checklist.
    decisions=[]
    for r in reviews:
        if r['prior_status']!='tentative_road_lane_number_match': decision='exclude_from_road_lane_calibration'
        elif r['stronger_review_pairs']:decision='priority_verify_current_plan_and_loop'
        elif r['exact_review_pairs']:decision='hold_ambiguous_geometry'
        elif r['alternative_pairs']:decision='hold_road_name_conflict'
        else:decision='hold_no_local_geometry'
        decisions.append(dict(**r,decision=decision,required_evidence='effective controller revision; SCATS export dictionary; surveyed lane/loop identity and counting semantics',
             approved_edge='',approved_position_m='',calibration_allowed=False))
    for name,rows in [('alternative_road_name_investigation',alternatives),('refined_exact_identity_review',refined),
        ('site2302_approach_edge_reconciliation',geo),('site2302_signal_fragment_inventory',junctions),
        ('candidate_lane_collision_risk',collisions),('observed_detector_duplicate_risk',reviews),('detector_identity_decisions',decisions)]:
        write(o/(name+'.csv'),rows)
    # Every reported path is validated against actual lane connectivity.
    def path_valid(r):
        path=r['lane_path'].split('|') if r['lane_path'] else []
        dirs=r['connection_directions'].split('|') if r['connection_directions'] else []
        return len(dirs)==max(0,len(path)-1) and all((b,d) in n.forward[a] for a,b,d in zip(path,path[1:],dirs))
    checks={
        'phase136_archives_match':True,'all_142_alternatives_investigated':len(alternatives)==142,
        'all_57_exact_candidates_reviewed':len(refined)==57,'all_49_general_detectors_accounted':len({dk(r) for r in decisions if r['prior_status']=='tentative_road_lane_number_match'})==49,
        'all_79_observed_accounted':len(decisions)==79,'all_30_non_general_held':sum(r['decision']=='exclude_from_road_lane_calibration' for r in decisions)==30,
        'all_alternative_paths_valid':all(path_valid(r) for r in alternatives),
        'all_2302_input_pairs_reconciled':sum(len(x) for x in edgegroups.values())==sum(r['site_id']=='2302' for r in allpairs+alt),
        'all_2302_signal_candidates_accounted':len(junctions)==sum(r['site_id']=='2302' for r in nodes),
        'two_stronger_candidates_preserved':sum(r['identity_decision']=='priority_field_verification' for r in refined)==2,
        'no_lane_identity_approved':all(isfalse(r['physical_demand_approved']) for r in alternatives+refined+decisions+geo+junctions),
        'no_alias_approved':not any(r['road_alias_verified'] for r in alternatives),
        'no_calibration_allowed':not any(r['calibration_allowed'] for r in decisions),
        'documented_upstream_pair_flagged':all('documented_same_lane_upstream_loop_4_5' in r['duplicate_risk_flags'] for r in reviews if (r['site_id'],r['detector_id']) in [(2301,4),(2301,5)]),
        'no_duplicate_claim':not any(r['duplicate_observed_measurement_verified'] for r in reviews),
        'optional_training_screen_accounted':not a.train_dir or len(series_rows)==len(comparison_pairs)
    }
    report=dict(phase='13.7',status='evidence_audit_complete_physical_identity_unverified',
        input_sha256={'audit_zip':sha(a.audit_zip),'config_zip':sha(a.config_zip),**{k:sha(v) for k,v in files.items()}},
        alternative_pairs=len(alternatives),alternative_relations=dict(Counter(r['relation'] for r in alternatives)),
        alternative_edge_arm_groups=len({(r['site_id'],r['diagram_arm'],r['candidate_edge']) for r in alternatives}),
        exact_pairs=len(refined),stronger_review_pairs=2,unique_candidate_lane_collision_records=len(collisions),
        cross_site_lane_collision_records=sum(r['crosses_sites'] for r in collisions),
        site2302_edge_arm_records=len(geo),site2302_signal_candidate_records=len(junctions),
        site2302_shared_with_2301=sum(r['shared_2301'] for r in junctions),
        observed_detector_decisions=len(decisions),decision_counts=dict(Counter(r['decision'] for r in decisions)),
        training_duplicate_series_status=series_status,training_expected_pair_count=len(comparison_pairs),training_cross_site_pair_count=len(cross_site_pairs),training_duplicate_pairs_screened=len(series_rows),
        training_near_identical_pairs=sum(r['review_flag']=='near_identical_nonzero_counts' for r in series_rows),
        physical_detector_mapping=False,approved_mappings=0,physical_demand_calibration=False,
        checks=checks,passed=all(checks.values()))
    (o/'phase13_7_validation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    require(report['passed'],'validation failed')
if __name__=='__main__': main()
