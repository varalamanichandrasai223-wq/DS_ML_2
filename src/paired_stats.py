"""Matched, scenario-stratified seed comparisons. No external dependencies."""
from collections import defaultdict
import numpy as np

KEY = ("n","profile","start_time","duration","seed")
METRICS = {
    "kg":"lower", "wait":"lower", "queue":"lower", "travel":"lower",
    "peak":"lower", "completed":"higher", "completion_fraction":"higher",
    "unfinished":"lower", "stopped_vehicle_seconds":"lower",
    "approach_queue_std_mean":"lower",
    "travel_p95_completed":"lower", "kg_per_scheduled":"lower",
    "kg_per_completed_trip":"lower",
}


def paired_summary(rows, candidate="shared_ppo", baseline="fixed", draws=10000, seed=481):
    if draws<100 or candidate==baseline:
        raise ValueError("Invalid comparison")
    pairs=defaultdict(dict)
    for row in rows:
        if row["model"] not in (candidate,baseline):
            continue
        key=tuple(row[k] for k in KEY)
        if row["model"] in pairs[key]:
            raise ValueError("Duplicate paired run")
        pairs[key][row["model"]]=row
    if not pairs or any(len(group)!=2 for group in pairs.values()):
        raise ValueError("Missing matched run")
    strata=defaultdict(list)
    for key,group in sorted(pairs.items()):
        a,b=group[candidate],group[baseline]
        if not a.get("route_sha256") or a["route_sha256"]!=b.get("route_sha256"):
            raise ValueError("Unmatched traffic input")
        strata[key[:-1]].append((a,b))
    rng=np.random.default_rng(seed)
    result=[]
    for key,group in sorted(strata.items()):
        for metric,direction in METRICS.items():
            ds=[]
            for a,b in group:
                x,y=a.get(metric),b.get(metric)
                if x is not None and y is not None:
                    if not np.isfinite([x,y]).all(): raise ValueError("Nonfinite performance metric")
                    ds.append(float(x-y))
            d=np.array(ds)
            ci=None
            if len(d)>=2:
                # Chunk draws to bound memory usage.
                means=np.concatenate([d[rng.integers(0,len(d),(min(1000,draws-i),len(d)))].mean(1)
                                      for i in range(0,draws,1000)])
                ci=np.percentile(means,[2.5,97.5]).tolist()
            result.append(dict(zip(KEY[:-1],key),candidate=candidate,baseline=baseline,
                               metric=metric,preferred=direction,n_pairs=len(d),missing=len(group)-len(d),
                               mean_delta=float(d.mean()) if len(d) else None,
                               sd_delta=float(d.std(ddof=1)) if len(d)>1 else None,
                               median_delta=float(np.median(d)) if len(d) else None,
                               ci95=ci,bootstrap_draws=draws,bootstrap_seed=seed))
    return result
