import argparse,csv,json
from contextlib import closing
from pathlib import Path
import hashlib
from src.shared_ppo import CHECKPOINT, SharedPPO
from src.paired_stats import paired_summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grids",type=int,nargs="+",choices=[2,3,4],default=[2,3,4])
    p.add_argument("--seeds",type=int,nargs="+",default=[93001,93002,93003,93004,93005])
    p.add_argument("--duration",type=int,default=300)
    p.add_argument("--checkpoint",type=Path,default=CHECKPOINT)
    p.add_argument("--out",type=Path,default=Path("reports/phase3_benchmark.csv"))
    p.add_argument("--bootstrap-draws",type=int,default=10000)
    a=p.parse_args()
    summary=a.out.with_suffix(".paired.json")
    if (a.out.suffix!=".csv" or a.out.exists() or summary.exists() or
            len(set(a.seeds))!=len(a.seeds) or len(set(a.grids))!=len(a.grids) or
            any(s<0 or s>=2**31 for s in a.seeds) or not 10<=a.duration<=1800 or a.duration%10
            or not 100<=a.bootstrap_draws<=100000):
        p.error("Choose distinct seeds/grids, new report paths and valid duration/draw count")
    model=SharedPPO.load(a.checkpoint)
    state=model.training_state
    if state:
        config=state["config"]
        used={r["seed"] for r in state["history"]}|set(config["validation_seeds"])|set(state.get("ancestor_seeds",[]))
        if used.intersection(a.seeds): p.error("Benchmark seeds overlap training/validation seeds")
    digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    from src.evaluate import run
    rows=[]
    for n in a.grids:
        for seed in a.seeds:
            for profile,start in [(None,"08:00"),("weekday","17:15"),("weekend","12:15")]:
                for name in ["fixed","actuated","pressure","shared_ppo"]+(["ppo","dqn"] if n==2 else []):
                    if hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()!=digest:
                        raise RuntimeError("Checkpoint changed during benchmark")
                    with closing(run(name,n=n,seed=seed,duration=a.duration,demand_profile=profile,
                                     start_time=start,strict_signals=model.reward_version==2,
                                     shared_checkpoint=a.checkpoint)) as stream:
                        f=next(stream)
                    m=f["metrics"]
                    row=dict(n=n,seed=seed,profile=profile or "constant",start_time=start,model=name,
                             duration=a.duration,route_sha256=f["route_sha256"],
                             **{k:v for k,v in m.items() if k!="reward"})
                    rows.append(row)
                    print(n,seed,profile,name,m["kg"],m["completed"],flush=True)
    comparisons=[]
    for baseline in ("fixed","actuated","pressure","ppo","dqn"):
        subset=[r for r in rows if baseline not in ("ppo","dqn") or r["n"]==2]
        if any(r["model"]==baseline for r in subset):
            comparisons.extend(paired_summary(subset,baseline=baseline,draws=a.bootstrap_draws))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",newline="") as file:
        w=csv.DictWriter(file,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
    with summary.open("x") as file:
        json.dump(dict(checkpoint_sha256=digest,reward_version=model.reward_version,
                       comparisons=comparisons,seed_overlap_checked=bool(state),
                       note="Exploratory percentile bootstrap; no multiplicity adjustment. Candidate minus baseline."),
                  file,indent=2,allow_nan=False)

if __name__=="__main__":
    main()
