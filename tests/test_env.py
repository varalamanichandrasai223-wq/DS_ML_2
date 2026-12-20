import pytest
from src.env import Env


def test_episode():
    e = Env()
    try:
        x, _ = e.reset(seed=10)
        assert e.observation_space.contains(x)
        with pytest.raises(ValueError):
            e.step(17)
        for i in range(30):
            x, r, end, trunc, info = e.step(i % 16)
            assert end == (i == 29) and not trunc and e.observation_space.contains(x)
            assert r == sum(info.values())
    finally:
        e.close()


@pytest.mark.parametrize("name", ["ppo", "dqn", "traffic"])
def test_model(name):
    from src.predict import load

    e = Env()
    assert e.action_space.contains(load(name)(e.observation_space.sample()))
