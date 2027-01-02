"""Isolated local simulation worker; cooperative cancellation and replay."""
import json, sys, os
from pathlib import Path
from contextlib import closing
import numpy as np
from backend.studio import ROOT,DATA,write

def default(x):
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,np.ndarray): return x.tolist()
    raise TypeError(type(x).__name__)

def main(p):
    meta=json.loads((p/"meta.json").read_text(encoding="utf-8")); cfg=meta["config"]; cancel=lambda:(p/"cancel").exists()
    try:
        meta["status"]="running"; write(p/"meta.json",meta)
        if cancel(): meta["status"]="cancelled"; return
        decision=[]
        if cfg["world"]=="real":
            from src.real_twin import simulate,weather,topology,PILOTS
            folder=ROOT/"simulation/real_networks"/cfg["network"]
            net=folder/"network.net.xml"; routes=folder/"routes.rou.xml"
            t=topology(net); write(p/"geometry.json",{"bounds":t["bounds"],"roads":[e["shape"] for e in t["edges"].values()]})
            try: pilot=json.loads((folder/"metadata.json").read_text())["pilot"]
            except (OSError,ValueError,KeyError): pilot="hitec-city"
            if pilot not in PILOTS: raise ValueError("Unknown pilot")
            stream=simulate(net,routes,pilot,cfg["duration"],cfg["controller"],weather(pilot,DATA/("weather-"+pilot+".json"),cfg["online_weather"]),cfg["incidents"],cfg["seed"],cancel=cancel)
        else:
            from src.evaluate import run
            from src.decision_audit import explain
            def hook(c,m,x,a): decision[:]=explain(c,m,x,a)
            kwargs={k:cfg[k] for k in ("duration","n","demand","seed","u","v","closure","demand_profile","start_time","demand_scale")}
            if cfg["checkpoint"]: kwargs["shared_checkpoint"]=str(ROOT/"models"/cfg["checkpoint"])
            if cfg["controller"] in ("shared_ppo","graph_ppo"): kwargs["decision_hook"]=hook
            stream=run(name=cfg["controller"],live=True,**kwargs)
        with closing(stream), (p/"frames.jsonl").open("w",encoding="utf-8") as f:
            for frame in stream:
                if cancel(): break
                if decision: frame["decisions"]=decision.copy()
                f.write(json.dumps(frame,default=default,allow_nan=False)+"\n"); f.flush()
        meta["status"]="cancelled" if cancel() else "complete"
    except Exception as exc:
        meta.update(status="failed",error=str(exc)); raise
    finally: write(p/"meta.json",meta)
if __name__=="__main__": main(Path(sys.argv[1]))
