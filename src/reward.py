"""Size-normalized, configurable shared reward for the NEW policy only."""
from dataclasses import dataclass, asdict
import math
import numpy as np

@dataclass(frozen=True)
class RewardWeights:
    wait: float = 1.
    queue: float = 1.
    emissions: float = 1.
    peak: float = 1.
    arrivals: float = 1.
    switch: float = 1.
    imbalance: float = 1.

    def __post_init__(self):
        for k,v in asdict(self).items():
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0 <= v <= 10:
                raise ValueError(f"Reward weight {k} must be finite and in [0, 10]")
        if not any(asdict(self).values()):
            raise ValueError("At least one reward weight must be positive")

    @classmethod
    def mode(cls, name):
        modes = {
            "balanced": {},
            "eco": {"emissions":2., "peak":2.},
            "traffic": {"emissions":0., "peak":0.},
            "rush": {"wait":2., "queue":2., "arrivals":2.},
        }
        if name not in modes:
            raise ValueError(f"Unknown reward mode {name}")
        return cls(**modes[name])

def components(city, previous, weights):
    old, count = previous
    n = len(city.ids)
    scale = n/4
    raw = dict(wait=-city.wait/30, queue=-float(city.q.sum())/(40*scale),
               emissions=-city.rate/(200000*scale), peak=-float(city.c.max())/80,
               arrivals=(city.arrived-count)/(10*scale),
               switch=-.03*sum(a!=b for a,b in zip(old,city.green))/scale,
               imbalance=-float(city.q.std())/20)
    result = {k:float(v*getattr(weights,k)) for k,v in raw.items()}
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("Nonfinite simulation reward")
    return result


class IntervalReward:
    """Version 2: fixed, interpretable scales, per-tick costs and terminal backlog.

    Scales do not depend on the policy or evaluation batch. tanh bounds each
    term, preventing one extreme traffic interval from overwhelming the update.
    """
    def __init__(self, city, weights):
        self.n = len(city.ids)
        self.old = tuple(city.green)
        self.arrived = city.arrived
        self.weights = weights
        self.sums = np.zeros(5)
        self.stopped = getattr(city, "stopped_seconds", None)
        self.ticks = 0

    def tick(self, city):
        if self.stopped is not None:
            stopped = city.stopped_seconds-self.stopped
            self.stopped = city.stopped_seconds
        else:
            stopped = sum(v[3] < .1 for v in city.cars)
        x = np.asarray([stopped/(10*self.n), city.q.sum()/(10*self.n),
                        city.rate/(50000*self.n), city.c.max()/80,
                        city.q.std()/20], float)
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("Invalid reward telemetry")
        self.sums += np.tanh(x)
        self.ticks += 1

    def finish(self, city, terminal=False):
        if not self.ticks:
            raise ValueError("Empty reward interval")
        wait, queue, emissions, peak, imbalance = -self.sums/self.ticks
        raw = dict(wait=wait, queue=queue, emissions=emissions, peak=peak,
                   imbalance=imbalance,
                   arrivals=np.tanh((city.arrived-self.arrived)/(self.n*self.ticks/4)),
                   switch=-.03*sum(a!=b for a,b in zip(self.old,city.green))/self.n)
        scale = sum(asdict(self.weights).values())
        terms = {k: float(v*getattr(self.weights,k)/scale) for k,v in raw.items()}
        scheduled = getattr(city, "scheduled", None)
        terms["backlog"] = (-float((scheduled-city.arrived)/scheduled)
                            if terminal and scheduled else 0.)
        if not all(math.isfinite(v) for v in terms.values()):
            raise ValueError("Nonfinite normalized reward")
        return terms
