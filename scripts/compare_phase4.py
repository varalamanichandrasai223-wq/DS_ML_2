"""Paired fresh-seed comparison of two trained reward-v2 shared PPO policies."""
import argparse,csv,json
from pathlib import Path
from contextlib import closing
from src.shared_ppo import SharedPPO
from src.phase4_scenarios import used_seeds,file_hash,scenario
from src.paired_stats import paired_summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--grids",type=int,nargs="+",choices=[2,3,4],default=[2,3,4])
    p.add_argument("--stages",nargs="+",choices=["foundation","diverse","stress"],default=["foundation","diverse","stress"])
    p.add_argument("--seeds",type=int,nargs="+",default=[94001,94002,94003,94004,94005])
    p.add_argument("--duration",type=int,default=300)
    p.add_argument("--out",type=Path,default=Path("reports/phase4_comparison.csv"))
    p.add_argument("--bootstrap-draws",type=int,default=10000)
    a=p.parse_args()
    summary=a.out.with_suffix(".paired.json")
    if (a.out.suffix!=".csv" or a.out.exists() or summary.exists() or
            len(set(a.grids))!=len(a.grids) or len(set(a.seeds))!=len(a.seeds)
            or len(set(a.stages))!=len(a.stages) or any(s<0 or s>=2**31 for s in a.seeds)
            or not 10<=a.duration<=1800 or a.duration%10 or not 100<=a.bootstrap_draws<=100000):
        p.error("Invalid or duplicate arguments, or report already exists")
    paths={"phase3":a.baseline,"phase4":a.candidate}
    hashes={k:file_hash(v) for k,v in paths.items()}
    if hashes["phase3"]==hashes["phase4"]: p.error("Need two different checkpoints")
    models={k:SharedPPO.load(v) for k,v in paths.items()}
    if any(m.reward_version!=2 for m in models.values()): p.error("Both checkpoints must use reward v2")
    if models["phase4"].training_state is None or models["phase4"].training_state.get("config",{}).get("phase")!=4:
        p.error("Candidate must be a Phase 4 experiment")
    parent=models["phase4"].training_state.get("parent_sha256")
    used=set().union(*(used_seeds(m) for m in models.values()))
    if used.intersection(a.seeds): p.error("Evaluation seeds overlap training/validation or ancestor seeds")
    from src.evaluate import run
    rows=[]
    for grid in a.grids:
        for stage in a.stages:
            for seed in a.seeds:
                options=scenario(seed,grid,stage)
                for name,path in paths.items():
                    if file_hash(path)!=hashes[name]: raise RuntimeError("Checkpoint changed during comparison")
                    with closing(run("shared_ppo",n=grid,seed=seed,duration=a.duration,
                                     strict_signals=True,shared_checkpoint=path,**options)) as stream:
                        frame=next(stream)
                    row=dict(n=grid,profile=stage,start_time="scenario_seeded",duration=a.duration,seed=seed,
                             model=name,route_sha256=frame["route_sha256"],scenario_json=json.dumps(options,sort_keys=True))
                    row.update({k:v for k,v in frame["metrics"].items() if k!="reward"})
                    rows.append(row)
                    print(grid,stage,seed,name,flush=True)
    comparisons=paired_summary(rows,candidate="phase4",baseline="phase3",draws=a.bootstrap_draws)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    with summary.open("x") as f:
        json.dump(dict(checkpoint_sha256=hashes,seed_overlap_checked=True,
                       candidate_parent_sha256=parent,parent_matches_baseline=parent==hashes["phase3"] if parent else None,
                       comparisons=comparisons,
                       note="Each stratum uses identical scenario options and route hash per seed; exploratory paired intervals."),f,indent=2,allow_nan=False)

if __name__=="__main__":
    main()
