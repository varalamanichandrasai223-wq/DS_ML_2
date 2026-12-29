"""Seeded synthetic-grid scenario schedule and checkpoint provenance helpers."""
import hashlib
import numpy as np

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def used_seeds(model):
    state=model.training_state
    if not isinstance(state,dict) or not isinstance(state.get("config"),dict) or not isinstance(state.get("history"),list):
        raise ValueError("Checkpoint lacks training seed provenance")
    seeds={int(row["seed"]) for row in state["history"]}
    seeds.update(int(s) for s in state["config"].get("validation_seeds",[]))
    seeds.update(int(s) for s in state.get("ancestor_seeds",[]))
    return seeds

def scenario(seed, grid, stage):
    """Independent per-episode RNG: reproducible irrespective of policy RNG."""
    if stage not in ("foundation","diverse","stress") or grid not in (2,3,4):
        raise ValueError("Invalid scenario")
    rng=np.random.default_rng(seed)
    profiles=("constant",) if stage=="foundation" else ("constant","weekday","weekend")
    profile=str(rng.choice(profiles))
    bounds={"foundation":(280,500,.7,1.0,2,.05,.12,0.0),
            "diverse":(280,800,.65,1.25,4,.05,.20,.15),
            "stress":(700,1200,1.1,1.5,5,.15,.30,.35)}[stage]
    lo,hi,scale_min,scale_max,wind,truck_min,truck_max,closure_prob=bounds
    kwargs=dict(demand=int(rng.integers(lo,hi+1)),
                u=float(rng.uniform(-wind,wind)),v=float(rng.uniform(-wind,wind)),
                truck=float(rng.uniform(truck_min,truck_max)),closure=bool(rng.random()<closure_prob))
    if profile!="constant":
        kwargs.update(demand_profile=profile,
                      start_time=f"{int(rng.integers(6,22)):02d}:{int(rng.integers(0,4))*15:02d}",
                      demand_scale=float(rng.uniform(scale_min,scale_max)))
    return kwargs

def stage_for(index,foundation,diverse):
    return "foundation" if index<foundation else "diverse" if index<foundation+diverse else "stress"
