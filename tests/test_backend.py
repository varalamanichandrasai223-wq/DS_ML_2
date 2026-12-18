from fastapi.testclient import TestClient
from backend.main import app
from src.evaluate import run
import time


def test_metrics():
    f = list(run(duration=20, demand=0))[0]
    assert f["metrics"]["kg"] == 0 and not f["cars"]


def test_api(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/v1/health").json()["ok"]
        for bad in [dict(name="ppo"), dict(duration=-1), dict(n=5)]:
            assert client.post("/api/v1/start", json=bad).status_code == 422
        with client.websocket_connect("/api/v1/ws") as ws:
            ws.receive_json()
            key = client.post("/api/v1/start", json={"duration": 20}).json()["id"]
            assert client.post("/api/v1/start", json={}).status_code == 409
            assert client.post("/api/v1/control/other/stop").status_code == 409
            while True:
                data = ws.receive_json()
                assert data["status"] != "Failed", data
                if data.get("time"):
                    break
            assert len(data["grid"]) == 18
            client.post("/api/v1/control/" + key + "/stop")
        for _ in range(50):
            if client.get("/api/v1/history").json():
                break
            time.sleep(0.1)
        assert client.get("/api/v1/history").json()[0]["id"] == key
