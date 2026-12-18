from fastapi.testclient import TestClient
from backend.main import app
from src.evaluate import run
import csv
import io
import re
import pytest

def test_compiled_dashboard():
    with TestClient(app) as client:
        html = client.get("/")
        assert html.status_code == 200 and 'id="root"' in html.text
        assets = re.findall(r'(?:href|src)="(/assets/[^"]+)"', html.text)
        assert len(assets) >= 2
        for asset in assets:
            assert client.get(asset).status_code == 200

def test_experiment_exports():
    with TestClient(app) as client:
        results = client.get("/api/v1/results").json()
        assert set(results["models"]) == {"ppo", "dqn"}
        assert len(results["summary"]) == 18
        rows = list(csv.DictReader(io.StringIO(client.get("/api/v1/csv").text)))
        assert len({(x["model"],x["seed"],x["scenario"]) for x in rows}) == 90

@pytest.mark.parametrize("name", ["fixed", "ppo", "dqn"])
def test_wire_contract(name):
    frame = list(run(name, duration=60, seed=92001))[0]
    assert frame["time"] == 60 and len(frame["nodes"]) == 4
    assert all(len(row) == 18 for row in frame["grid"])
    assert frame["cars"] and all(len(row) == 4 for row in frame["cars"])
    assert frame["metrics"]["kg"] > 0 and 0 <= frame["action"] < 16
