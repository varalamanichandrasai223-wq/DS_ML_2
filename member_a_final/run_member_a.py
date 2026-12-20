"""Independent geographical scenario runner; no changes to synthetic model."""
import argparse,csv,heapq,json,math,random,statistics,subprocess,sys,hashlib,shutil,zipfile
from pathlib import Path
from collections import defaultdict
import xml.etree.ElementTree as ET

def write_csv(p,rows):
    if not rows: raise ValueError(f'Empty output: {p}')
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def write_json(p,x): p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def allowed(l): return ('allow' not in l.attrib or 'passenger' in l.get('allow','').split() or 'all' in l.get('allow','').split()) and not {'passenger','all'}.intersection(l.get('disallow','').split())
def graph(net):
    root=ET.parse(net).getroot(); edges={}; lanes={}
    for e in root.findall('edge'):
        if e.get('function') not in (None,'normal'):continue
        ls=[l for l in e.findall('lane') if allowed(l)]
        if not ls:continue
        k=e.get('id');edges[k]=(e.get('from'),e.get('to'),float(ls[0].get('length')),float(ls[0].get('speed')));lanes[k]={l.get('index') for l in ls}
    g={k:set() for k in edges}; rev={k:set() for k in edges}
    for c in root.findall('connection'):
        a,b=c.get('from'),c.get('to')
        if a in edges and b in edges and c.get('fromLane') in lanes[a] and c.get('toLane') in lanes[b]:g[a].add(b);rev[b].add(a)
    return edges,g,rev

def shortest(start,edges,g):
    d={start:0.}; prev={}; q=[(0.,start)]
    while q:
        cost,a=heapq.heappop(q)
        if cost!=d[a]:continue
        for b in sorted(g[a]):
            nd=cost+edges[b][2]/max(edges[b][3],.1)
            if nd<d.get(b,math.inf):d[b]=nd;prev[b]=a;heapq.heappush(q,(nd,b))
    return d,prev

def routes(net,audit,out):
    edges,g,rev=graph(net)
    with zipfile.ZipFile(audit) as z:
        candidates=list(csv.DictReader(z.read('geo_signal_candidates.csv').decode('utf-8-sig').splitlines()))
    target={r['sumo_node_id'] for r in candidates if float(r['distance_m'])<=60}
    origins=sorted(k for k in edges if not rev[k] and g[k]); destinations=sorted(k for k in edges if not g[k] and rev[k]); pool=[]
    for a in origins:
        d,prev=shortest(a,edges,g)
        for b in destinations:
            if b not in d:continue
            path=[b]
            while path[-1]!=a:path.append(prev[path[-1]])
            path.reverse();length=sum(edges[k][2] for k in path)
            if length<200 or len(path)<3:continue
            hits=target.intersection({edges[k][0] for k in path}|{edges[k][1] for k in path})
            if hits:pool.append((a,b,path,length,len(hits)))
    if not pool:raise RuntimeError('No directed terminal-to-terminal route intersects candidate junction area')
    # Equal origin weight, then equal destination weight per origin; no measured OD matrix.
    counts=defaultdict(int)
    for a,*_ in pool:counts[a]+=1
    rows=[]; paths={}; weights=[]
    for i,(a,b,path,length,hits) in enumerate(pool):
        assert all(y in g[x] for x,y in zip(path,path[1:]));assert len(path)==len(set(path))
        rid=f'od{i:04d}';w=1/len(counts)/counts[a];paths[rid]=path;weights.append(w)
        rows.append(dict(route_id=rid,origin_edge=a,destination_edge=b,edge_count=len(path),length_m=round(length,2),candidate_nodes_crossed=hits,assumed_weight=w,edges=' '.join(path)))
    assert math.isclose(sum(weights),1)
    write_csv(out/'od_routes.csv',rows)
    write_json(out/'route_validation.json',dict(passenger_edges=len(edges),directed_connections=sum(map(len,g.values())),terminal_origin_candidates=len(origins),terminal_destination_candidates=len(destinations),used_origins=len(counts),used_destinations=len({r['destination_edge'] for r in rows}),routes=len(rows),all_directed_connections_valid=True,all_routes_cross_candidate_area=True,physical_od_calibration=False,network_sha256=sha(net)))
    return paths,weights

def schedule(p):
    rows={}
    for r in csv.DictReader(p.open(encoding='utf-8-sig',newline='')):
        key=(r['day_type'],r['scenario'],int(r['interval']));v=float(r['assumed_network_arrivals_per_hour'])
        if key in rows or not math.isfinite(v) or v<0 or r['physical_demand_calibration'].lower()!='false':raise ValueError('Invalid schedule')
        if int(r['begin_seconds'])!=key[2]*900 or int(r['end_seconds'])!=(key[2]+1)*900:raise ValueError('Interval mismatch')
        rows[key]=v
    assert set(rows)=={(d,s,i) for d in ('weekday','weekend') for s in ('low','base','high') for i in range(96)}
    for d in ('weekday','weekend'):
        for i in range(96):
            b=rows[d,'base',i];assert abs(rows[d,'low',i]-.5*b)<2e-6 and abs(rows[d,'high',i]-1.5*b)<2e-6
    assert abs(statistics.mean(rows['weekday','base',i] for i in range(96))-800)<1e-5
    return rows

def generate(p,paths,weights,rows,day,scenario,seed,start,duration):
    rng=random.Random(seed);root=ET.Element('routes');ET.SubElement(root,'vType',id='car',vClass='passenger',emissionClass='HBEFA3/PC_G_EU4')
    for rid,path in paths.items():ET.SubElement(root,'route',id=rid,edges=' '.join(path))
    # Stratified deterministic rounding of cumulative expected arrivals, uniform within interval.
    # Same random seed across scenarios; no claim of stochastic Poisson arrivals.
    expected=0.;n=0;ids=list(paths)
    for t in range(0,duration,900):
        span=min(900,duration-t);rate=rows[day,scenario,((start+t)//900)%96];expected+=rate*span/3600
        count=math.floor(expected+.5)-n
        for j in range(count):
            depart=t+(j+.5)*span/count;rid=rng.choices(ids,weights=weights,k=1)[0]
            ET.SubElement(root,'vehicle',id=f'v{n:07d}',type='car',route=rid,depart=f'{depart:.3f}',departLane='best');n+=1
    ET.ElementTree(root).write(p,encoding='utf-8',xml_declaration=True);assert abs(n-expected)<=.500001
    return n,expected

def parse_run(trip,summary,scheduled,end):
    ts=ET.parse(trip).getroot().findall('tripinfo');steps=ET.parse(summary).getroot().findall('step')
    if not steps:raise ValueError('No SUMO summary steps')
    last=steps[-1].attrib;done=[t for t in ts if float(t.get('arrival','-1'))>=0];em=[]
    for t in ts:
        e=t.find('emissions')
        if e is None or 'CO2_abs' not in e.attrib:raise ValueError('Missing emissions device output')
        em.append(float(e.get('CO2_abs')))
    assert len({t.get('id') for t in ts})==len(ts) and len(done)<=len(ts)<=scheduled
    assert all(math.isfinite(x) and x>=0 for x in em)
    inserted=int(last['inserted']);ended=int(last['ended']);assert len(ts)==inserted and len(done)<=ended<=inserted<=scheduled
    mean=lambda key:statistics.mean(float(t.get(key)) for t in done) if done else None
    return dict(scheduled=scheduled,inserted=inserted,completed=len(done),unfinished=inserted-len(done),not_inserted=scheduled-inserted,completion_pct=100*len(done)/scheduled if scheduled else 0,co2_kg=sum(em)/1e6,mean_completed_travel_s=mean('duration'),mean_completed_wait_s=mean('waitingTime'),mean_running=statistics.mean(float(s.get('running')) for s in steps),mean_insertion_waiting=statistics.mean(float(s.get('waiting')) for s in steps),mean_halting=statistics.mean(float(s.get('halting')) for s in steps) if all('halting' in s.attrib for s in steps) else None,summary_last_teleports=int(last['teleports']) if 'teleports' in last else None,summary_last_time=float(last['time']),horizon_s=end)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--output',type=Path);p.add_argument('--schedule',type=Path);p.add_argument('--audit',type=Path);p.add_argument('--net',type=Path);p.add_argument('--prepare-only',action='store_true');p.add_argument('--seeds',type=int,nargs='+',default=[92001]);p.add_argument('--duration',type=int,default=7200);p.add_argument('--drain',type=int,default=900);a=p.parse_args()
    root=a.root.resolve();out=(a.output or root/'reports/member_a_final').resolve();out.mkdir(parents=True,exist_ok=True)
    for stale in ('final_validation.json','scenario_runs.csv','scenario_summary.csv','prepared_scenarios.csv'):
        (out/stale).unlink(missing_ok=True)
    net=(a.net or root/'simulation/geographical/st_kilda.net.xml').resolve();audit=(a.audit or root/'phase13_6/inputs/ecotwin_geo_audit.zip').resolve();sched=(a.schedule or root/'reports/phase13_7/provisional_demand/provisional_geo_demand_schedule.csv').resolve()
    assert a.duration>0 and a.drain>=0 and len(set(a.seeds))==len(a.seeds) and all(0<=s<2147483647 for s in a.seeds)
    with zipfile.ZipFile(audit) as z:assert hashlib.sha256(z.read('st_kilda.net.xml')).hexdigest()==sha(net),'Network differs from audited input'
    paths,weights=routes(net,audit,out);rows=schedule(sched);results=[];prepared=[];sumo=shutil.which('sumo')
    if not a.prepare_only and not sumo:raise RuntimeError('SUMO executable not found; activate verified .venv')
    version=subprocess.check_output([sumo,'--version'],text=True).splitlines()[0] if not a.prepare_only else None
    write_json(out/'run_manifest.json',dict(network_sha256=sha(net),schedule_sha256=sha(sched),audit_sha256=sha(audit),script_sha256=sha(Path(__file__)),seeds=a.seeds,duration=a.duration,drain=a.drain,windows={'weekday':'16:00','weekend':'11:00'},sumo_version=version,physical_calibration=False,prepare_only=a.prepare_only))
    for day,start in [('weekday',16*3600),('weekend',11*3600)]:
        for scenario in ('low','base','high'):
            for seed in a.seeds:
                folder=out/f'{day}_{scenario}_{seed}';folder.mkdir(exist_ok=True);route=folder/'traffic.rou.xml';n,exp=generate(route,paths,weights,rows,day,scenario,seed,start,a.duration)
                record=dict(day_type=day,scenario=scenario,seed=seed,expected_arrivals=round(exp,6),scheduled=n);prepared.append(record);print(record,flush=True)
                if a.prepare_only:continue
                end=a.duration+a.drain;trip=folder/'tripinfo.xml';summary=folder/'summary.xml'
                cmd=[sumo,'-n',str(net),'-r',str(route),'--begin','0','--end',str(end),'--seed',str(seed),'--tripinfo-output',str(trip),'--tripinfo-output.write-unfinished','true','--device.emissions.probability','1','--summary-output',str(summary),'--no-step-log','true','--duration-log.disable','true','--xml-validation','never','--time-to-teleport','-1']
                for f in (trip,summary):f.unlink(missing_ok=True)
                with (folder/'sumo.log').open('w',encoding='utf-8') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
                metrics=parse_run(trip,summary,n,end);results.append(record|metrics);write_csv(out/'scenario_runs.csv',results)
    write_csv(out/'prepared_scenarios.csv',prepared)
    if results:
        import matplotlib
        matplotlib.use('Agg');import matplotlib.pyplot as plt
        grouped=[]
        for day in ('weekday','weekend'):
            for scenario in ('low','base','high'):
                rr=[r for r in results if r['day_type']==day and r['scenario']==scenario];g={'scenario':day+'_'+scenario,'runs':len(rr)}
                for k in ('scheduled','completed','completion_pct','co2_kg','mean_completed_travel_s','mean_completed_wait_s','mean_insertion_waiting','mean_halting'):
                    vals=[r[k] for r in rr if r[k] is not None];g[k+'_mean']=statistics.mean(vals) if vals else None;g[k+'_sd']=statistics.stdev(vals) if len(vals)>1 else None
                grouped.append(g)
        write_csv(out/'scenario_summary.csv',grouped)
        for k,label in [('co2_kg','Network CO2 (kg)'),('completion_pct','Completed / scheduled (%)'),('mean_completed_travel_s','Completed trip duration (s)'),('mean_completed_wait_s','Completed trip waiting (s)'),('mean_insertion_waiting','Mean insertion waiting vehicles')]:
            fig,ax=plt.subplots(figsize=(9,4));ax.bar([r['scenario'] for r in grouped],[r[k+'_mean'] if r[k+'_mean'] is not None else float('nan') for r in grouped]);ax.set_ylabel(label);ax.tick_params(axis='x',rotation=25);ax.set_title('Provisional geographical scenarios');fig.tight_layout();fig.savefig(out/(k+'.png'),dpi=150);plt.close(fig)
    write_json(out/'final_validation.json',dict(prepared_runs=len(prepared),completed_simulation_runs=len(results),expected_runs=6*len(a.seeds),all_routes_directed=True,schedule_rows=len(rows),physical_detector_mapping=False,physical_demand_calibration=False,simulation_executed=not a.prepare_only,passed=len(prepared)==6*len(a.seeds) and (a.prepare_only or len(results)==len(prepared))))
if __name__=='__main__':main()
