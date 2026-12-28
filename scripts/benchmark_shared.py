"""Matched-seed experiment, separate from historical baseline artifacts."""
import argparse,csv
from contextlib import closing
from pathlib import Path
from src.evaluate import run
from src.shared_ppo import SharedPPO

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grids",type=int,nargs="+",choices=[2,3,4],default=[2,3,4])
    p.add_argument("--seeds",type=int,nargs="+",default=[93001,93002,93003,93004,93005])
    p.add_argument("--duration",type=int,default=300)
    p.add_argument("--out",type=Path,default=Path("reports/shared_benchmark.csv"))
    a=p.parse_args()
    if a.out.exists():
        p.error("Choose a new report path; existing data will not be overwritten")
    SharedPPO.load()
    rows=[]
    for n in a.grids:
        for seed in a.seeds:
            for profile,start in [(None,"08:00"),("weekday","17:15"),("weekend","12:15")]:
                for name in ["fixed","actuated","pressure","shared_ppo"]+(["ppo","dqn"] if n==2 else []):
                    with closing(run(name,n=n,seed=seed,duration=a.duration,demand_profile=profile,start_time=start)) as stream:
                        f=next(stream)
                    m=f["metrics"]
                    # Reward differs by controller family, so do not use it for comparison.
                    row=dict(n=n,seed=seed,profile=profile or "constant",start_time=start,model=name,
                             duration=a.duration,**{k:v for k,v in m.items() if k!="reward"})
                    row["kg_per_completed_trip"]=m["kg"]/m["completed"] if m["completed"] else None
                    row["active_at_end"]=len(f["cars"])
                    rows.append(row)
                    print(n,seed,profile,name,m["kg"],m["completed"],flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",newline="") as file:
        w=csv.DictWriter(file,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)

if __name__=="__main__":
    main()
