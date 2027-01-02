import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend import studio
class StudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.patch=patch.object(studio,"DATA",Path(self.tmp.name)); self.patch.start(); self.addCleanup(self.patch.stop)
        app=FastAPI(); app.include_router(studio.router); self.client=TestClient(app)
        self.creds={"name":"researcher","password":"long-local-password"}
    def auth(self):
        r=self.client.post("/api/studio/auth/setup",json=self.creds); self.assertEqual(r.status_code,200,r.text)
        return {"Authorization":"Bearer "+r.json()["token"]}
    def test_auth(self):
        self.assertEqual(self.client.get("/api/studio/models").status_code,401)
        self.assertTrue(self.client.get("/api/studio/auth/status").json()["setup_required"])
        h=self.auth(); self.assertFalse(self.client.get("/api/studio/auth/status").json()["setup_required"])
        self.assertEqual(self.client.post("/api/studio/auth/setup",json=self.creds).status_code,409)
        self.assertEqual(self.client.post("/api/studio/auth/login",json={**self.creds,"password":"bad-password"}).status_code,401)
        self.assertEqual(self.client.post("/api/studio/auth/logout",headers=h).status_code,200)
        self.assertEqual(self.client.get("/api/studio/experiments",headers=h).status_code,401)
        self.assertNotIn(self.creds["password"].encode(),(Path(self.tmp.name)/"studio.sqlite").read_bytes())
    def test_real_rejects_grid_policy(self):
        h=self.auth(); r=self.client.post("/api/studio/experiments",headers=h,json={"title":"bad","world":"real","controller":"ppo"}); self.assertEqual(r.status_code,422)
    def test_checkpoint_validation(self):
        h=self.auth(); r=self.client.post("/api/studio/experiments",headers=h,json={"title":"bad","controller":"shared_ppo","checkpoint":"../a.npz"}); self.assertEqual(r.status_code,422)
    def test_experiment_cancel_replay_exports(self):
        h=self.auth()
        with patch.object(studio,"launch"):
            r=self.client.post("/api/studio/experiments",headers=h,json={"title":"test","duration":10}); self.assertEqual(r.status_code,200,r.text)
            id=r.json()["id"]; p=studio.directory(id)
            self.assertEqual(self.client.post("/api/studio/experiments",headers=h,json={"title":"busy"}).status_code,409)
            self.assertEqual(self.client.post(f"/api/studio/experiments/{id}/cancel",headers=h).status_code,200); self.assertTrue((p/"cancel").exists())
            (p/"frames.jsonl").write_text(json.dumps({"time":10,"metrics":{"completed":2,"kg":.1,"pollutant_kg":{"CO2":.1}}})+"\n"+'{"incomplete"')
            self.assertEqual(len(self.client.get(f"/api/studio/experiments/{id}/frames",headers=h).json()),1)
            for kind in ["pdf","csv","json"]:
                r=self.client.get(f"/api/studio/experiments/{id}/export/{kind}",headers=h); self.assertEqual(r.status_code,200); self.assertTrue(r.content)
                if kind=="pdf": self.assertTrue(r.content.startswith(b"%PDF"))
                if kind=="csv": self.assertIn(b"CO2_kg",r.content)
            self.assertEqual(self.client.get("/api/studio/experiments/not-valid/frames",headers=h).status_code,404)
    def test_worker_cancel_before_simulator(self):
        from scripts.studio_worker import main
        id="1"*32; p=studio.directory(id); p.mkdir(parents=True)
        studio.write(p/"meta.json",{"id":id,"config":{},"status":"queued"}); (p/"cancel").touch(); main(p)
        self.assertEqual(studio.load(id)["status"],"cancelled")
    def test_model_registry_existing(self):
        h=self.auth(); r=self.client.get("/api/studio/models",headers=h); self.assertEqual(r.status_code,200); self.assertTrue({"ppo.npz","dqn.npz","traffic.npz"}.issubset({x["id"] for x in r.json()}))
if __name__=="__main__": unittest.main()
