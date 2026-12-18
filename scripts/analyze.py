"""Validate matched runs and calculate paired effects against fixed time."""

import pandas as pd, numpy as np
from scipy.stats import t
from pathlib import Path
import json

df = pd.read_csv("reports/results.csv")
keys = ["scenario", "seed", "model"]
assert not df.duplicated(keys).any()
cols = ["kg", "wait", "completed", "peak", "queue", "mean", "area", "travel"]
assert (df[cols] >= 0).all().all() and np.isfinite(df[cols]).all().all()
assert df.groupby(["scenario", "seed"]).size().eq(df.model.nunique()).all()
df[cols].describe().to_csv("reports/eda.csv")
res = []
for (s, m), g in df.groupby(["scenario", "model"]):
    base = df[(df.scenario == s) & (df.model == "fixed")].set_index("seed")
    d = g.set_index("seed")[cols] - base[cols]
    for k in cols:
        mu = d[k].mean()
        half = t.ppf(0.975, len(d) - 1) * d[k].sem()
        res.append([s, m, k, mu, mu - half, mu + half])
pd.DataFrame(
    res, columns=["scenario", "controller", "metric", "delta", "lower95", "upper95"]
).to_csv("reports/paired.csv", index=False)
z = df.groupby(["scenario", "model"])[cols].mean()
z["pareto"] = False
for scenario, g in z.groupby(level=0):
    x = g[["wait", "kg", "peak"]].to_numpy()
    z.loc[g.index, "pareto"] = [not ((x <= a).all(1) & (x < a).any(1)).any() for a in x]
z.to_csv("reports/pareto.csv")
for name in ["ppo", "traffic", "dqn"]:
    h = pd.read_json("reports/" + name + ".json")
    print(name, h.groupby(h.index // 50).reward.agg(["mean", "std"]).round(2))
print(df.groupby(["scenario", "model"])[cols].mean().round(2).to_string())
