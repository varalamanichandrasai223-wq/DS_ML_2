import argparse,json
from pathlib import Path
import numpy as np
from src.multi_agent_env import MultiAgentEnv
from src.shared_ppo import SharedPPO, CHECKPOINT
from src.reward import RewardWeights

def rollout(env, model, seed, sample=True, **scenario):
    if env.reward_version != model.reward_version:
        raise ValueError("Environment/checkpoint reward version mismatch")
    x,_=env.reset(seed=seed,**scenario)
    obs,actions,logs,rewards,values=[],[],[],[],[]
    while True:
        a,lp=model.act(x,sample=sample)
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
    p.add_argument("--resume",action="store_true",help="Resume a v2 training checkpoint; episodes is total target")
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--target-kl",type=float,default=.02)
    p.add_argument("--entropy",type=float,default=.01)
    p.add_argument("--entropy-decay",type=float,default=.995)
    p.add_argument("--validation-every",type=int,default=0,help="0 disables greedy validation")
    p.add_argument("--validation-seeds",type=int,nargs="+",default=[91001,91002,91003])
    args=p.parse_args()
    protected={Path("models/"+n+".npz").resolve() for n in ("ppo","dqn","traffic")}
    protected|={Path("reports/"+n+".json").resolve() for n in ("ppo","dqn","traffic","summary","quality","team_demo")}
    if args.output.with_suffix(".tmp.npz").exists() or args.log.with_suffix(".tmp.json").exists():
        p.error("Temporary output exists; inspect and remove only stale temporary files before continuing")
    if args.episodes<1 or args.output.suffix!=".npz" or args.log.suffix!=".json" or args.output.resolve() in protected or args.log.resolve() in protected:
        p.error("Invalid output or episode count; legacy files are protected")
    if (args.resume and args.overwrite or args.seed<0 or args.seed+args.episodes>2**31
            or not 10<=args.duration<=1800 or args.duration%10
            or not 0<args.lr<=.1 or not 1<=args.epochs<=100 or not 0<args.target_kl<=1
            or not 0<=args.entropy<=1 or not 0<args.entropy_decay<=1
            or args.validation_every<0 or len(set(args.validation_seeds))!=len(args.validation_seeds)
            or any(s<0 or s>=2**31 for s in args.validation_seeds)
            or any(args.seed<=s<args.seed+args.episodes for s in args.validation_seeds)):
        p.error("Invalid schedule, seed overlap, or optimizer settings")
    if args.overwrite and args.output.exists():
        SharedPPO.load(args.output)  # refuse a non-shared checkpoint
    if args.overwrite and args.log.exists():
        prior=json.loads(args.log.read_text())
        if not isinstance(prior,list) or not prior or not all(isinstance(r,dict) and "episode" in r and "weights" in r for r in prior):
            p.error("Refusing to overwrite a non-shared training log")
    if not args.resume and not args.overwrite and (args.output.exists() or args.log.exists()):
        p.error("Output exists; choose a new path or explicitly use --overwrite")
    weights=RewardWeights.mode(args.mode)
    if args.reward_json:
        from dataclasses import asdict
        weights=RewardWeights(**{**asdict(weights),**json.loads(args.reward_json.read_text())})
    config=dict(seed=args.seed,grids=args.grids,duration=args.duration,lr=args.lr,
                profile=args.profile,weights=dict(vars(weights)),mode=args.mode,
                epochs=args.epochs,target_kl=args.target_kl,entropy=args.entropy,
                entropy_decay=args.entropy_decay,validation_every=args.validation_every,
                validation_seeds=args.validation_seeds)
    rng=np.random.default_rng(args.seed)
    model=SharedPPO(args.seed,weights=weights)
    history=[]
    if args.resume:
        model=SharedPPO.load(args.output)
        state=model.training_state
        if model.reward_version!=2 or not state or state["config"]!=config:
            p.error("Resume requires matching Phase 3 training configuration")
        history=state["history"]
        rng.bit_generator.state=state["scenario_rng"]
        if len(history)>=args.episodes:
            p.error("Resume target must exceed completed episodes")
        if args.log.exists():
            on_disk=json.loads(args.log.read_text())
            if on_disk!=history[:len(on_disk)]:
                p.error("Existing log does not match checkpoint history")
    for ep in range(len(history),args.episodes):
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
            entropy=args.entropy*args.entropy_decay**ep
            stats=model.update(*batch,lr=args.lr,epochs=args.epochs,
                               entropy=entropy,target_kl=args.target_kl)
            row=dict(episode=ep+1,seed=args.seed+ep,n=n,profile=profile,config=options,
                     reward=float(sum(batch[3])),kg=float(env.city.total),completed=env.city.arrived,
                     lr=args.lr,entropy_coefficient=entropy,mode=args.mode,weights=dict(vars(weights)),
                     reward_version=2,**stats)
            from src.phase3_metrics import metrics
            row["metrics"]=metrics(env.city)
        finally:
            env.close()
        if args.validation_every and (ep+1)%args.validation_every==0:
            validation=[]
            for i,seed in enumerate(args.validation_seeds):
                e=MultiAgentEnv(args.grids[i%len(args.grids)],args.duration,weights)
                profile=("constant","weekday","weekend")[i%3]
                scenario={} if profile=="constant" else dict(demand_profile=profile,start_time="17:15" if profile=="weekday" else "12:15")
                try:
                    vb=rollout(e,model,seed,sample=False,**scenario)
                    validation.append(dict(seed=seed,n=e.n,profile=profile,reward=float(sum(vb[3])),
                                           kg=e.city.total,completed=e.city.arrived,**metrics(e.city)))
                finally:
                    e.close()
            row["validation"]=validation
        history.append(row)
        model.training_state=dict(config=config,history=history,scenario_rng=rng.bit_generator.state)
        model.save(args.output)
        args.log.parent.mkdir(parents=True,exist_ok=True)
        tmp=args.log.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(history,indent=2,allow_nan=False))
        tmp.replace(args.log)
        print(row,flush=True)

if __name__=="__main__":
    main()
