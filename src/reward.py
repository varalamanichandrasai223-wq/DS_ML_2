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
