from pathlib import Path
import time, csv, json
import numpy as np
from src.city import City
from functools import lru_cache


@lru_cache(2)
def policy(name):
    from src.predict import load

    return load(name)


def choose(c, name):
    if name in ["ppo", "dqn", "traffic"]:
        from src.env import obs
        return policy(name)(obs(c))
    if name == "fixed":
        return (c.t // 30 % 2) * ((1 << len(c.ids)) - 1)
    q = c.q if name == "actuated" else c.pressure
    return sum(
        int(row[1] > row[0] if row[0] != row[1] else c.green[i]) << i
        for i, row in enumerate(q)
    )


def run(name="fixed", duration=300, live=False, weight=1, shared_checkpoint=None, graph_ablation=False, decision_hook=None, **kwargs):
    if name in ["ppo", "dqn", "traffic"]:
        if kwargs.get("n", 2) != 2:
            raise ValueError("Models require a 2 by 2 grid")
        policy(name)
    shared = None
    if name in ("shared_ppo","graph_ppo"):
        from src.shared_ppo import SharedPPO
        from src.multi_agent_env import observe, encode_actions
        from src.reward import components, IntervalReward
        if name=="graph_ppo":
            from src.graph_ppo import GraphPPO, graph_observe
            shared=GraphPPO.load(shared_checkpoint) if shared_checkpoint else GraphPPO.load()
            observe=lambda c:graph_observe(c,ablate=graph_ablation)
        else:
            shared = SharedPPO.load(shared_checkpoint) if shared_checkpoint else SharedPPO.load()
        if shared.reward_version == 2:
            if duration % 10: raise ValueError("Shared PPO v2 duration must be divisible by 10")
            kwargs.setdefault("strict_signals", True)
    if graph_ablation and name!="graph_ppo": raise ValueError("Graph ablation requires graph PPO")
    if decision_hook is not None and shared is None: raise ValueError("Decision audit requires shared or graph PPO")
    if shared is None:
        from src.env import terms
    from src.phase3_metrics import metrics as phase3_metrics
    c = City(duration=duration, live=live, **kwargs)
    start = time.perf_counter()
    waits = queue = maxq = peak = mean = area = hot = reward = delay = 0
    breakdown = {}
    imbalance_sum = 0.
    try:
        for t in range(duration):
            if t % 10 == 0:
                now = time.perf_counter()
                if shared:
                    x=observe(c)
                    actions=shared.act(x)[0]
                    a=encode_actions(actions,len(c.ids))
                else:
                    a=choose(c,name)
                delay += time.perf_counter() - now
                if decision_hook is not None:
                    decision_hook(c,shared,x,actions)
                prev = c.green.copy(), c.arrived
                interval = IntervalReward(c, shared.weights) if shared and shared.reward_version == 2 else None
            c.tick(a)
            if interval is not None: interval.tick(c)
            if c.t % 10 == 0:
                breakdown = interval.finish(c, c.t == duration) if interval is not None else components(c, prev, shared.weights) if shared else terms(c, prev, weight)
                reward += sum(breakdown.values())
            waits += c.wait
            queue += c.q.sum()
            imbalance_sum += float(c.q.std())
            maxq = max(maxq, c.q.max())
            peak = max(peak, c.c.max())
            mean += c.c.mean()
            area += 400 * (c.c > 50).sum()
            hot += int(c.c.max() > 50)
            if live or c.t == duration:
                k = c.t
                metrics = dict(
                    kg=c.total,
                    wait=waits / k,
                    queue=float(queue / k),
                    maxQueue=float(maxq),
                    approach_queue_std_mean=imbalance_sum/k,
                    completed=c.arrived,
                    perHour=c.arrived * 3600 / k,
                    travel=c.travel / c.arrived if c.arrived else None,
                    mean=float(mean / k),
                    peak=float(peak),
                    hotSeconds=hot,
                    area=float(area / k),
                    reward=reward,
                    decisionMs=1000 * delay / ((k + 9) // 10),
                    simSpeed=k / (time.perf_counter() - start),
                    **phase3_metrics(c),
                )
                yield dict(
                    time=k,
                    metrics=metrics,
                    cars=c.cars,
                    grid=c.c.round(2).tolist(),
                    nodes=[
                        dict(
                            id=j,
                            xy=c.positions[i],
                            queues=c.q[i].tolist(),
                            phase=(
                                "Amber"
                                if c.age[i] < 0
                                else ("E/W" if c.green[i] else "N/S")
                            ),
                        )
                        for i, j in enumerate(c.ids)
                    ],
                    action=a,
                    terms=breakdown,
                    rate=c.rate,
                    route_sha256=c.route_sha256,
                )
    finally:
        c.close()


def evaluate(names, seeds):
    rows = []
    for scenario, demand, u in [
        ("normal", 400, 2),
        ("peak", 700, -5),
        ("calm", 400, 0),
    ]:
        for seed in seeds:
            for name in names:
                out = list(run(name, demand=demand, u=u, seed=seed))[0]
                rows.append(
                    dict(scenario=scenario, seed=seed, model=name, **out["metrics"])
                )
    with open("reports/results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    summary = []
    for sc in ["normal", "peak", "calm"]:
        for name in names:
            group = [r for r in rows if r["model"] == name and r["scenario"] == sc]
            stats = dict(scenario=sc, model=name)
            for k in rows[0]:
                if k in ["scenario", "seed", "model"]:
                    continue
                vals = [r[k] for r in group if r[k] != None]
                stats[k] = round(float(np.mean(vals)), 3) if vals else None
                stats[k + "SD"] = (
                    round(float(np.std(vals, ddof=1)), 3) if len(vals) > 1 else None
                )
            summary.append(stats)
            print(sc, name, stats["kg"], stats["wait"], stats["completed"])
    Path("reports/summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import sys

    evaluate(
        sys.argv[1:] or ["fixed", "actuated", "pressure", "ppo", "dqn", "traffic"],
        [92001, 92002, 92003, 92004, 92005],
    )
