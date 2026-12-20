"""Summarize locally generated evidence; no inferred physical approvals."""
import json,csv
from pathlib import Path

def main():
    root=Path.cwd();out=root/'reports/member_a_final'
    load=lambda p:json.loads((root/p).read_text(encoding='utf-8-sig'))
    a=load('reports/phase13_6/phase13_6_validation.json');b=load('reports/phase13_7/phase13_7_validation.json');q=load('reports/quality.json');v=load('reports/member_a_final/final_validation.json')
    assert a['passed'] and b['passed'] and v['passed'] and v['simulation_executed'] and not v['physical_demand_calibration']
    assert q['duplicate_ids']==0 and q['vehicles']==264 and q['routes']==8 and q['trucks']==36
    rows=list(csv.DictReader((out/'scenario_summary.csv').open()));assert len(rows)==6
    lines=['# EcoTwin Member A — local execution results','','Synthetic baseline: 264 scheduled vehicles, 8 routes, 36 trucks, zero duplicate IDs.',f'Phase 13.6 checks: {sum(a["checks"].values())}/{len(a["checks"])}.',f'Phase 13.7 checks: {sum(b["checks"].values())}/{len(b["checks"])}.',f'Geographical SUMO runs: {v["completed_simulation_runs"]}/{v["expected_runs"]}.','', '| Scenario | Runs | Scheduled | Completed | CO2 kg | Completed travel s |','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        fmt=lambda k: f'{float(r[k]):.2f}' if r[k] else 'N/A'
        lines.append('| '+ ' | '.join([r['scenario'],r['runs'],fmt('scheduled_mean'),fmt('completed_mean'),fmt('co2_kg_mean'),fmt('mean_completed_travel_s_mean')])+' |')
    lines+=['','Physical detector mapping and demand calibration remain unverified. OD weights, demand scale and vehicle class are assumptions. Results cover the selected time windows plus drain, not full days. See run_manifest.json, scenario_runs.csv, and individual SUMO logs.','Regression test result: consult the Windows launcher output; this collector does not independently execute tests.']
    (out/'HANDOVER_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines))
if __name__=='__main__':main()
