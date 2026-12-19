"""Standalone package checks; synthetic schedule and mock tripinfo are NOT real simulation results."""
import csv,json,tempfile,hashlib,sys
from pathlib import Path
import run_member_a as r

def main():
    root=Path(__file__).resolve().parent
    audit=root/'inputs/ecotwin_geo_audit.zip'
    import zipfile
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        with zipfile.ZipFile(audit) as z:(p/'net.xml').write_bytes(z.read('st_kilda.net.xml'))
        paths,w=r.routes(p/'net.xml',audit,p);assert len(paths)==56
        rows=[dict(day_type=d,scenario=s,interval=i,begin_seconds=i*900,end_seconds=(i+1)*900,assumed_network_arrivals_per_hour=800*m*(1 if d=='weekday' else .8),physical_demand_calibration=False) for d in ('weekday','weekend') for s,m in [('low',.5),('base',1),('high',1.5)] for i in range(96)]
        r.write_csv(p/'mock.csv',rows);rates=r.schedule(p/'mock.csv');assert len(rates)==576
        for d in ('weekday','weekend'):
            for s in ('low','base','high'):
                a=r.generate(p/'a.xml',paths,w,rates,d,s,92001,57600,7200);b=r.generate(p/'b.xml',paths,w,rates,d,s,92001,57600,7200);assert a==b and (p/'a.xml').read_bytes()==(p/'b.xml').read_bytes()
                import xml.etree.ElementTree as E
                vs=E.parse(p/'a.xml').getroot().findall('vehicle');assert len(vs)==a[0] and len({v.get('id') for v in vs})==a[0];assert all(v.get('route') in paths for v in vs);assert all(0<=float(v.get('depart'))<7200 for v in vs)
        (p/'trip.xml').write_text('<tripinfos><tripinfo id="v0" arrival="10" duration="10" waitingTime="2"><emissions CO2_abs="1000000"/></tripinfo><tripinfo id="v1" arrival="-1" duration="20" waitingTime="3"><emissions CO2_abs="500000"/></tripinfo></tripinfos>')
        (p/'summary.xml').write_text('<summary><step time="19" inserted="2" ended="1" running="1" waiting="1" halting="0"/></summary>')
        x=r.parse_run(p/'trip.xml',p/'summary.xml',3,20);assert x['co2_kg']==1.5 and x['completed']==1 and x['unfinished']==1 and x['not_inserted']==1
        print('PASS: real-network directed route catalogue (56 routes); 576-row mock schedule; six deterministic mock scenario route files; mock tripinfo accounting. SUMO runtime not executed.')
if __name__=='__main__':main()
