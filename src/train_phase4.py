"""Multi-episode, mixed-grid PPO curriculum with safe warm start and batch resume."""
import argparse
import json
from pathlib import Path
import numpy as np
from src.multi_agent_env import MultiAgentEnv
from src.shared_ppo import SharedPPO
from src.train_shared_ppo import rollout
from src.phase3_metrics import metrics
from src.phase4_scenarios import file_hash, used_seeds, scenario, stage_for


def collect_batch(model, seeds, grids, duration, foundation, diverse, start_index=0,
                  env_factory=MultiAgentEnv):
    merged=[[] for _ in range(5)]
    lengths=[]; rows=[]
    for i,seed in enumerate(seeds,start_index):
        n=grids[i%len(grids)]; stage=stage_for(i,foundation,diverse)
        options=scenario(seed,n,stage)
        env=env_factory(n,duration,model.weights,reward_version=2)
        try:
            batch=rollout(env,model,seed,**options)
            for target,source in zip(merged,batch): target.extend(source)
            lengths.append(len(batch[3]))
            rows.append(dict(episode=i+1,seed=seed,n=n,stage=stage,config=options,
                             reward=float(sum(batch[3])),kg=float(env.city.total),completed=int(env.city.arrived),
                             metrics=metrics(env.city)))
        finally:
            env.close()
    return merged,lengths,rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warm-start",type=Path,help="Trained Phase 3 checkpoint (policy weights copied, optimizer reset)")
    p.add_argument("--resume",action="store_true",help="Resume Phase 4 output; --updates is total target")
    p.add_argument("--updates",type=int,default=50)
    p.add_argument("--batch-episodes",type=int,default=3)
    p.add_argument("--grids",type=int,nargs="+",choices=[2,3,4],default=[2,3,4])
    p.add_argument("--duration",type=int,default=300)
    p.add_argument("--seed",type=int,default=11001)
    p.add_argument("--foundation",type=int,default=15,help="Episodes in first curriculum stage")
    p.add_argument("--diverse",type=int,default=60,help="Episodes in second stage")
    p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--output",type=Path,default=Path("models/phase4_curriculum.npz"))
    p.add_argument("--log",type=Path,default=Path("reports/phase4_curriculum.json"))
    a=p.parse_args()
    if (not 1<=a.updates<=10000 or not 1<=a.batch_episodes<=32 or len(set(a.grids))!=len(a.grids)
            or not 10<=a.duration<=1800 or a.duration%10 or a.seed<0 or
            a.seed+a.updates*a.batch_episodes>=2**31 or a.foundation<0 or a.diverse<0
            or not 0<a.lr<=.1 or a.output.suffix!=".npz" or a.log.suffix!=".json"):
        p.error("Invalid schedule or output arguments")
    if (a.output.resolve() in {Path("models/"+name+".npz").resolve() for name in ("ppo","dqn","traffic","shared_ppo")}
            or a.output.with_suffix(".tmp.npz").exists() or a.log.with_suffix(".tmp.json").exists()):
        p.error("Choose a separate Phase 4 output; inspect any stale temporary files")
    config=dict(phase=4,batch_episodes=a.batch_episodes,grids=a.grids,duration=a.duration,
                seed=a.seed,foundation=a.foundation,diverse=a.diverse,lr=a.lr,validation_seeds=[])
    ancestor=set();history=[];parent=None
    if a.resume:
        if a.warm_start: p.error("Do not specify warm start when resuming")
        model=SharedPPO.load(a.output)
        state=model.training_state or {}
        if state.get("config")!=config or model.reward_version!=2:
            p.error("Resume requires identical Phase 4 configuration")
        history=state["history"];ancestor=set(state["ancestor_seeds"]);parent=state["parent_sha256"]
        if len(history)%a.batch_episodes or len(history)>=a.updates*a.batch_episodes:
            p.error("Resume target must exceed completed batch count")
        if a.log.exists():
            old=json.loads(a.log.read_text())
            if old!=history[:len(old)]: p.error("Log does not match checkpoint history")
    else:
        if a.output.exists() or a.log.exists(): p.error("Output already exists")
        model=SharedPPO(a.seed)
        if a.warm_start:
            source=SharedPPO.load(a.warm_start)
            if source.reward_version!=2: p.error("Warm start requires reward v2")
            ancestor=used_seeds(source)
            if not source.training_state["history"]: p.error("Warm start requires completed training history")
            parent=file_hash(a.warm_start)
            model=SharedPPO(a.seed,hidden=source.p["w1"].shape[1],weights=source.weights)
            model.p={k:v.copy() for k,v in source.p.items()}
    train_seeds=set(range(a.seed,a.seed+a.updates*a.batch_episodes))
    if ancestor & train_seeds: p.error("Phase 4 seeds overlap ancestor training/validation")
    for update in range(len(history)//a.batch_episodes,a.updates):
        offset=update*a.batch_episodes
        seeds=list(range(a.seed+offset,a.seed+offset+a.batch_episodes))
        batch,lengths,rows=collect_batch(model,seeds,a.grids,a.duration,a.foundation,a.diverse,offset)
        entropy=.01*.995**update
        stats=model.update(*batch,episode_lengths=lengths,lr=a.lr,entropy=entropy)
        for row in rows: row.update(update=update+1,entropy_coefficient=entropy,**stats)
        history.extend(rows)
        model.training_state=dict(config=config,history=history,ancestor_seeds=sorted(ancestor),
                                  parent_sha256=parent)
        model.save(a.output)
        a.log.parent.mkdir(parents=True,exist_ok=True)
        tmp=a.log.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(history,indent=2,allow_nan=False))
        tmp.replace(a.log)
        print(f"update {update+1}/{a.updates} episodes={len(history)} KL={stats['policy_kl_estimate']:.6f}",flush=True)

if __name__=="__main__":
    main()
