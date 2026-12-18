import numpy as np, gymnasium as gym
from src.city import City


def obs(c):
    values = []
    for i, (x, y) in enumerate(c.positions):
        values.extend(
            [
                *np.arcsinh(c.q[i] / 5),
                c.green[i],
                c.age[i] / 60,
                c.c[int(y // 20), int(x // 20)] / 50,
            ]
        )
    return np.tanh(
        [
            *values,
            c.wait / 30,
            c.rate / 200000,
            c.u / 5,
            c.v / 5,
            len(c.cars) / 100,
            np.mean([v[3] for v in c.cars] or [0]) / 14,
        ]
    ).astype("float32")


def terms(c, previous, weight=1):
    old, count = previous
    return dict(
        wait=-c.wait / 30,
        queue=-float(c.q.sum()) / 40,
        emissions=-weight * c.rate / 200000,
        peak=-weight * float(c.c.max()) / 80,
        arrivals=(c.arrived - count) / 10,
        switch=-0.03 * sum(a != b for a, b in zip(old, c.green)),
        imbalance=-float(c.q.std()) / 20,
    )


class Env(gym.Env):
    observation_space = gym.spaces.Box(-1.0, 1.0, (26,), dtype=np.float32)
    action_space = gym.spaces.Discrete(16)
    city = None

    def __init__(self, weight=1):
        self.weight = weight

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        self.city = City(
            **(
                options
                or dict(
                    seed=int(self.np_random.integers(1, 90000)),
                    demand=int(self.np_random.integers(280, 620)),
                    u=float(self.np_random.uniform(-4, 4)),
                )
            )
        )
        return obs(self.city), {}

    def step(self, a):
        if not self.action_space.contains(a):
            raise ValueError(a)
        c = self.city
        prev = c.green.copy(), c.arrived
        for _ in range(10):
            c.tick(int(a))
        info = terms(c, prev, self.weight)
        return obs(c), sum(info.values()), c.t >= 300, False, info

    def close(self):
        if self.city:
            self.city.close()
        self.city = None
