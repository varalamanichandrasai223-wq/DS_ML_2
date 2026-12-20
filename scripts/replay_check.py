"""Compare saved RLlib reference runs without changing the original reports."""
import csv
import math
from src.evaluate import run
with open('reports/results.csv',newline='') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==90
for row in rows:
    demand, wind = {'normal':(400,2),'peak':(700,-5),'calm':(400,0)}[row['scenario']]
    out = next(run(row['model'],seed=int(row['seed']),demand=demand,u=wind))['metrics']
    for metric in ['completed','kg','wait','peak']:
        assert math.isclose(out[metric],float(row[metric]),abs_tol=1e-6), (row['model'],row['seed'],row['scenario'],metric,out[metric],row[metric])
print("Matched all 90 reference runs on completed trips, emissions, wait and peak.")
