from src.city import City, advance
import numpy as np, pytest


@pytest.mark.parametrize("u,v", [(0, 0), (8, 0), (-12, 12), (12, -12)])
def test_balance(u, v):
    c = np.zeros((20, 20))
    assert not advance(c, c, u, v).any()
    c[10, 10] = 1
    z = advance(c, np.zeros_like(c), u, v, loss=0)
    assert z.min() >= 0 and abs(z.sum() - 1) < 1e-8
    y, x = np.indices(c.shape)
    assert abs((z * x).sum() - 10 - u / 20) < 1e-7
    assert abs((z * y).sum() - 10 - v / 20) < 1e-7


def test_unit():
    z = np.zeros((3, 3))
    s = z.copy()
    s[1, 1] = 4000
    assert advance(z, s, 0, 0)[1, 1] == 1


def test_replay():
    def repeat(d):
        c = City(demand=d)
        try:
            for i in range(45):
                c.tick(0)
            assert all(c.green)
            return c.total
        finally:
            c.close()

    assert repeat(0) == 0 < repeat(400) == repeat(400)


def test_large():
    c = City(n=3, closure=True)
    try:
        c.tick(0)
        assert len(c.ids) == 9
    finally:
        c.close()
