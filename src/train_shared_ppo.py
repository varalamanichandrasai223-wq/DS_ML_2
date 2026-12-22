"""Train a fresh shared PPO policy. Never touches legacy models or reports."""
import argparse,json
from pathlib import Path
import numpy as np
from src.multi_agent_env import MultiAgentEnv
from src.shared_ppo import SharedPPO, CHECKPOINT
from src.reward import RewardWeights

def rollout(env, model, seed, **scenario):
    x,_=env.reset(seed=seed,**scenario)
    obs,actions,logs,rewards,values=[],[],[],[],[]
    while True:
        a,lp=model.act(x,sample=True)
        obs.append(x);actions.append(a);logs.append(lp);values.append(model.value(x))
        x,r,done,truncated,_=env.step(a);rewards.append(r)
        if truncated:
            raise RuntimeError("Unexpected truncated training episode")
        if done:
            break
    return obs,actions,logs,rewards,values

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes",type=int,default=100)
    p.add_argument("--grids",type=int,nargs="+",choices=[2,3,4],default=[2,3,4])
    p.add_argument("--duration",type=int,default=300)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--lr",type=float,default=.0005)
    p.add_argument("--mode",choices=["balanced","eco","traffic","rush"],default="balanced")
    p.add_argument("--reward-json",type=Path,help="JSON object overriding mode weights")
    p.add_argument("--profile",choices=["constant","weekday","weekend","mixed"],default="mixed")
    p.add_argument("--output",type=Path,default=CHECKPOINT)
    p.add_argument("--log",type=Path,default=Path("reports/shared_ppo.json"))
    p.add_argument("--overwrite",action="store_true")
    args=p.parse_args()
    protected={Path("models/"+n+".npz").resolve() for n in ("ppo","dqn","traffic")}
    protected|={Path("reports/"+n+".json").resolve() for n in ("ppo","dqn","traffic","summary")}
    if args.episodes<1 or args.output.suffix!=".npz" or args.log.suffix!=".json" or args.output.resolve() in protected or args.log.resolve() in protected:
        p.error("Invalid output or episode count; legacy files are protected")
    if not args.overwrite and (args.output.exists() or args.log.exists()):
        p.error("Output exists; choose a new path or explicitly use --overwrite")
    weights=RewardWeights.mode(args.mode)
    if args.reward_json:
        from dataclasses import asdict
        weights=RewardWeights(**{**asdict(weights),**json.loads(args.reward_json.read_text())})
    model=SharedPPO(args.seed,weights=weights)
    rng=np.random.default_rng(args.seed)
    history=[]
    for ep in range(args.episodes):
        n=args.grids[ep%len(args.grids)]
        options={"demand":int(rng.integers(280,801)),"u":float(rng.uniform(-4,4)),
                 "v":float(rng.uniform(-4,4))}
        profile=args.profile
        if profile=="mixed":
            profile=str(rng.choice(["constant","weekday","weekend"]))
        if profile!="constant":
            options.update(demand_profile=profile,start_time=f"{int(rng.integers(6,22)):02d}:00",demand_scale=1.)
        env=MultiAgentEnv(n,args.duration,weights)
        try:
            batch=rollout(env,model,args.seed+ep,**options)
            stats=model.update(*batch,lr=args.lr)
            row=dict(episode=ep+1,seed=args.seed+ep,n=n,profile=profile,config=options,
                     reward=float(sum(batch[3])),kg=float(env.city.total),completed=env.city.arrived,
                     lr=args.lr,mode=args.mode,weights=dict(vars(weights)),**stats)
        finally:
            env.close()
        history.append(row)
        model.save(args.output)
        args.log.parent.mkdir(parents=True,exist_ok=True)
        tmp=args.log.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(history,indent=2,allow_nan=False))
        tmp.replace(args.log)
        print(row,flush=True)

if __name__=="__main__":
    main()
