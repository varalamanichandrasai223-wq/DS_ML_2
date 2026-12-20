"""Generate uncalibrated network-wide demand schedules from TRAINING traffic patterns.
No routes, lane counts, detector assignments or SUMO files are written.
"""
import argparse,csv,json,math,statistics
from collections import defaultdict
from datetime import date,timedelta
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--traffic-patterns',required=True,type=Path)
    p.add_argument('--network-base-rate',required=True,type=float,help='assumed mean weekday arrivals/hour across entire network, NOT measured')
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if not math.isfinite(a.network_base_rate) or a.network_base_rate<=0:raise ValueError('positive finite base rate required')
    dates={date(2026,11,1)+timedelta(days=i) for i in range(20)}
    records={};groups=defaultdict(list)
    with a.traffic_patterns.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            d=date.fromisoformat(r['date'][:10]);i=int(r['interval']);v=float(r['mean_volume_per_detector'])
            typ='weekend' if d.weekday()>=5 else 'weekday'
            if d not in dates or not 0<=i<96 or (d,i) in records or not math.isfinite(v) or v<0 or r['day_type'].lower()!=typ:
                raise ValueError('unexpected, invalid or repeated training interval')
            records[d,i]=v;groups[typ,i].append(v)
    if set(records)!={(d,i) for d in dates for i in range(96)}:raise ValueError('incomplete training interval grid')
    avg={k:statistics.mean(v) for k,v in groups.items()}
    ref=statistics.mean(avg['weekday',i] for i in range(96))
    if not ref>0:raise ValueError('zero weekday reference')
    rows=[]
    for typ in ('weekday','weekend'):
        for i in range(96):
            multiplier=avg[typ,i]/ref
            for scenario,scale in [('low',.5),('base',1.),('high',1.5)]:
                rate=a.network_base_rate*multiplier*scale
                rows.append(dict(day_type=typ,scenario=scenario,interval=i,start_time=f'{i//4:02d}:{i%4*15:02d}',
                    begin_seconds=i*900,end_seconds=(i+1)*900,relative_training_index=round(multiplier,9),
                    assumed_network_arrivals_per_hour=round(rate,6),expected_network_arrivals_in_interval=round(rate/4,6),
                    physical_demand_calibration=False))
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'provisional_geo_demand_schedule.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report=dict(source_split='train',training_days=20,training_intervals=len(records),schedule_rows=len(rows),
        assumed_network_weekday_base_rate_veh_h=a.network_base_rate,reference_volume=ref,
        scenarios={'low':.5,'base':1.,'high':1.5},physical_demand_calibration=False,approved_detector_mappings=0,
        route_assignment_completed=False,
        expected_daily_arrivals={f'{t}_{s}':round(sum(r['expected_network_arrivals_in_interval'] for r in rows if r['day_type']==t and r['scenario']==s),3) for t in ('weekday','weekend') for s in ('low','base','high')})
    (a.output/'provisional_geo_schedule_summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
