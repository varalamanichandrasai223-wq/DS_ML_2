"""Variable grid cooperative environment, independent of any RL framework.

Observation rows follow sorted City.ids; local actor shares its weights across rows.
The global scalar team reward is used by all agents. One joint step = 10 SUMO ticks.
"""
import numpy as np
from numbers import Integral
from src.reward import RewardWeights, components, IntervalReward
from src.signal_safety import DECISION_SECONDS

FEATURES = ("queue_ns","queue_ew","pressure_ns","pressure_ew","phase","age",
            "local_co2","neighbor_queue_ns","neighbor_queue_ew","wind_e","wind_n",
            "global_wait","mean_speed","vehicle_density")
OBS_DIM = len(FEATURES)

def observe(city):
    positions = np.asarray(city.positions, dtype=float)
    queues = np.asarray(city.q, dtype=float)
    # Neighbors are adjacent grid intersections (120 m). Generic OSM adjacency is not claimed.
    d = np.abs(positions[:,None,:]-positions[None,:,:]).sum(axis=2)
    neighbors = (d>0)&(d<=120.01)
    avg = neighbors @ queues / np.maximum(1,neighbors.sum(axis=1,keepdims=True))
    rows=[]
    for i,(x,y) in enumerate(positions):
        rows.append([*np.arcsinh(queues[i]/5), *np.arcsinh(city.pressure[i]/5),
                     city.green[i], city.age[i]/60,
                     city.c[int(y//20),int(x//20)]/50,
                     *np.arcsinh(avg[i]/5), city.u/5,city.v/5,city.wait/30,
                     np.mean([v[3] for v in city.cars] or [0])/14,
                     len(city.cars)/(25*len(city.ids))])
    result=np.tanh(np.asarray(rows,dtype=float))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite observation")
    return result

def encode_actions(actions, n):
    a=np.asarray(actions)
    if a.shape != (n,) or a.dtype.kind not in 'iu' or not np.isin(a,[0,1]).all():
        raise ValueError(f"Expected {n} integer binary phase requests")
    return sum(int(v)<<i for i,v in enumerate(a))

class MultiAgentEnv:
    def __init__(self, n=2, duration=300, weights=None, city_factory=None, reward_version=2):
        if isinstance(n,bool) or not isinstance(n,Integral) or not 2<=n<=4:
            raise ValueError("Supported synthetic grid sides: 2–4")
        if isinstance(duration,bool) or not isinstance(duration,Integral) or not 10<=duration<=1800 or duration%10:
            raise ValueError("Duration must be 10–1800, divisible by 10")
        self.n,self.duration=int(n),int(duration)
        self.weights=weights or RewardWeights()
        if reward_version not in (1, 2):
            raise ValueError('Unsupported reward version')
        self.reward_version=reward_version
        self.factory=city_factory
        self.city=None
        self.done=True

    def reset(self, seed=1, **scenario):
        self.close()
        if self.factory is None:
            from src.city import City
            factory=City
            scenario.setdefault('strict_signals', self.reward_version == 2)
        else:
            factory=self.factory
        self.city=factory(n=self.n,duration=self.duration,seed=seed,**scenario)
        try:
            if len(self.city.ids)!=self.n*self.n:
                raise ValueError("Expected synthetic square grid")
            x=observe(self.city)
        except Exception:
            self.close()
            raise
        self.done=False
        return x, {"agents":tuple(self.city.ids)}

    def step(self, actions):
        if self.done or self.city is None:
            raise RuntimeError("Reset before stepping")
        c=self.city
        mask=encode_actions(actions,len(c.ids))
        previous=(c.green.copy(),c.arrived)
        interval=IntervalReward(c,self.weights) if self.reward_version==2 else None
        for _ in range(DECISION_SECONDS):
            c.tick(mask)
            if interval is not None: interval.tick(c)
        self.done=c.t>=self.duration
        rewards=interval.finish(c,self.done) if interval is not None else components(c,previous,self.weights)
        return observe(c),sum(rewards.values()),self.done,False,{"terms":rewards,"mask":mask,"time":c.t}

    def close(self):
        c,self.city=self.city,None
        self.done=True
        if c is not None:
            c.close()
