import argparse,csv,sys,runpy, pathlib,tempfile,contextlib,io,json
from zipfile import ZipFile
import pandas as pd
from unittest.mock import patch
from datetime import date,timedelta
from pathlib import Path
parser=argparse.ArgumentParser(description='Mock-only optional branches; no real data validation')
parser.add_argument('--phase136',required=True,type=Path)
parser.add_argument('--audit-zip',required=True,type=Path)
parser.add_argument('--config-zip',required=True,type=Path)
params=parser.parse_args()
scripts=Path(__file__).resolve().parent
with ZipFile(params.audit_zip) as z:
    ob=list(csv.DictReader(io.StringIO(z.read('selected_detector_mapping_audit.csv').decode('utf-8-sig'))))
rows=[]
for r in ob:
    s,d=int(r['NB_SCATS_SITE']),int(r['NB_DETECTOR'])
    # Deliberately identical mock pair 4/5, all other series differ.
    marker=4 if s==2301 and d==5 else d
    rows.append({'NB_SCATS_SITE':s,'NB_DETECTOR':d,**{f'V{i:02d}':marker*10+i for i in range(96)}})
df=pd.DataFrame(rows)
with tempfile.TemporaryDirectory() as tmp:
    out=Path(tmp)
    args=['audit','--phase136',str(params.phase136),'--audit-zip',str(params.audit_zip),'--config-zip',str(params.config_zip),'--output',str(out),'--train-dir',str(out)]
    with patch.object(sys,'argv',args),patch.object(pd,'read_parquet',return_value=df),contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path(str(scripts/'verify_geo_detector_identity.py'),run_name='__main__')
    report=json.loads((out/'phase13_7_validation.json').read_text())
    assert report['passed'] and report['training_duplicate_pairs_screened']==814
    pairs=list(csv.DictReader((out/'training_duplicate_series_screen.csv').open(encoding='utf-8-sig')))
    assert any(r['site_a']=='2301' and r['detector_a']=='4' and r['site_b']=='2301' and r['detector_b']=='5' and r['review_flag']=='near_identical_nonzero_counts' for r in pairs)
    print('Mock optional series path PASS: 814 pairs; deliberate duplicate flagged; no physical approval.')
    f=out/'mock_training.csv'
    with f.open('w',newline='') as handle:
        w=csv.writer(handle);w.writerow(['date','interval','day_type','mean_volume_per_detector'])
        for offset in range(20):
            d=date(2026,11,1)+timedelta(days=offset)
            for i in range(96):w.writerow([d,i,'Weekend' if d.weekday()>=5 else 'Weekday',20+i/10])
    with patch.object(sys,'argv',['schedule','--traffic-patterns',str(f),'--network-base-rate','800','--output',str(out)]),contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path(str(scripts/'build_provisional_geo_schedule.py'),run_name='__main__')
    report=json.loads((out/'provisional_geo_schedule_summary.json').read_text())
    assert report['schedule_rows']==576 and report['expected_daily_arrivals']['weekday_base']==19200
    print('Mock provisional schedule PASS: 576 rows; weekday baseline 19,200 assumed arrivals/day.')
