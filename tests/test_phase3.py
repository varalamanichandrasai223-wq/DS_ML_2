"""Phase 3 tests: synthetic inputs only, no claimed simulator benchmarks."""
import json
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from xml.etree import ElementTree as ET
import numpy as np
from src.city import advance, generate
from src.reward import IntervalReward, RewardWeights
from src.signal_safety import SafetyAudit, validate_program, AMBER_SECONDS
from src.phase3_metrics import metrics
from src.paired_stats import paired_summary
from src.shared_ppo import SharedPPO, advantages
from src.multi_agent_env import MultiAgentEnv, FEATURES, OBS_DIM
from src.train_shared_ppo import rollout
from test_shared_ppo import FakeCity

class Phase3Tests(unittest.TestCase):
    def test_interval_not_snapshot_and_bounded(self):
        c=FakeCity(2,20,1)
        c.scheduled=20
        r=IntervalReward(c,RewardWeights())
        c.rate=1e10
        r.tick(c)
        c.rate=0
        r.tick(c)
        terms=r.finish(c,True)
        self.assertAlmostEqual(terms["emissions"],-1/14)
        self.assertEqual(terms["backlog"],-1)
        self.assertTrue(all(-1<=x<=1 for x in terms.values()))

    def test_normalization_size(self):
        a,b=FakeCity(2,20,1),FakeCity(4,20,1)
        a.rate,b.rate=200000,800000
        a.arrived=b.arrived=0
        out=[]
        for c in (a,b):
            r=IntervalReward(c,RewardWeights());r.tick(c)
            out.append(r.finish(c))
        self.assertEqual(out[0],out[1])

    def test_safety_program_and_audit(self):
        for logic in ET.parse("simulation/city.net.xml").getroot().findall("tlLogic"):
            validate_program([p.get("state") for p in logic.findall("phase")])
        for phases in (["Gr","yr","Gr","yr"],["Gr","rr","rG","ry"],["Gr","yr"]):
            with self.assertRaises(ValueError):validate_program(phases)
        a=SafetyAudit()
        current,age=0,0
        for t in range(200):
            if t%10==0:
                target=a.decide(0,current,age)
                if target!=current: current,age=target,-AMBER_SECONDS
            if age<0: a.amber_ticks+=1
            age+=1
        self.assertGreater(a.forced,0)
        self.assertGreaterEqual(a.min_green,7)
        self.assertLess(a.max_green,47)
        self.assertEqual(a.amber_ticks,a.switches*AMBER_SECONDS)
        self.assertGreater(a.overrides,0)

    def test_accounting(self):
        c=SimpleNamespace(scheduled=10,departed=7,arrived=3,cars=[[]]*3,
                          stopped_seconds=26,total=2.,travel_times=[10,20,30],
                          signal_audit=SafetyAudit())
        m=metrics(c)
        self.assertEqual(m["unfinished"],7)
        self.assertEqual(m["not_inserted"],3)
        self.assertEqual(m["unresolved_after_departure"],1)
        self.assertEqual(m["completion_fraction"],.3)
        c.arrived=0;c.travel_times=[]
        self.assertIsNone(metrics(c)["kg_per_completed_trip"])
        c.departed=11
        with self.assertRaises(ValueError):metrics(c)

    def test_resume_exact_numpy(self):
        model=SharedPPO(9)
        e=MultiAgentEnv(2,50,city_factory=FakeCity)
        try:
            model.update(*rollout(e,model,5))
            model.training_state={"test":True}
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/"resume.npz";model.save(p);other=SharedPPO.load(p)
                self.assertEqual(other.training_state,{"test":True})
                self.assertEqual(model.steps,other.steps)
                b1=rollout(e,model,6);b2=rollout(e,other,6)
                np.testing.assert_array_equal(b1[1],b2[1])
                self.assertEqual(model.update(*b1),other.update(*b2))
                for group in ("p","m","v"):
                    for k in model.p:
                        np.testing.assert_array_equal(getattr(model,group)[k],getattr(other,group)[k])
        finally:e.close()

    def test_training_cli_resume_and_validation(self):
        from unittest.mock import patch
        from contextlib import redirect_stdout
        from io import StringIO
        from src import train_shared_ppo as train
        class AccountingCity(FakeCity):
            def __init__(self,n,duration,seed,**kw):
                super().__init__(n,duration,seed,**kw)
                self.scheduled=duration
                self.departed=0
                self.stopped_seconds=0
                self.travel_times=[]
                self.signal_audit=SafetyAudit()
            def tick(self,a):
                super().tick(a)
                self.departed+=1
                self.travel_times.append(1)
        def factory(*args,**kw):
            return MultiAgentEnv(*args,city_factory=AccountingCity,**kw)
        with tempfile.TemporaryDirectory() as d, patch.object(train,"MultiAgentEnv",factory), redirect_stdout(StringIO()):
            def go(name,episodes,resume=False):
                output=Path(d)/(name+".npz")
                log=Path(d)/(name+".json")
                cmd=["train","--episodes",str(episodes),"--grids","2","3","--duration","20",
                     "--validation-every","1","--output",str(output),"--log",str(log)]
                if resume:cmd+=["--resume"]
                with patch("sys.argv",cmd):train.main()
                return SharedPPO.load(output),json.loads(log.read_text())
            go("split",1)
            resumed,history=go("split",2,True)
            full,reference=go("full",2)
            self.assertEqual(history,reference)
            self.assertEqual(len(history[-1]["validation"]),3)
            for k in full.p:np.testing.assert_array_equal(full.p[k],resumed.p[k])

    def test_shared_evaluation_matches_training_reward(self):
        from unittest.mock import patch
        from contextlib import closing
        from src.evaluate import run
        class AccountingCity(FakeCity):
            def __init__(self,n,duration,seed,**kw):
                super().__init__(n,duration,seed,**kw)
                self.scheduled=duration
                self.departed=0
                self.stopped_seconds=0
                self.travel_times=[]
                self.travel=0
                self.signal_audit=SafetyAudit()
                self.route_sha256="synthetic-test"
            def tick(self,a):
                super().tick(a)
                self.departed+=1
                self.travel_times.append(1)
                self.travel+=1
        model=SharedPPO(8)
        env=MultiAgentEnv(2,20,city_factory=AccountingCity)
        try:
            expected=sum(rollout(env,model,5,sample=False)[3])
        finally:env.close()
        with tempfile.TemporaryDirectory() as d,patch("src.evaluate.City",AccountingCity):
            p=Path(d)/"policy.npz";model.save(p)
            with closing(run("shared_ppo",duration=20,n=2,seed=5,shared_checkpoint=p)) as stream:
                frame=next(stream)
                self.assertAlmostEqual(frame["metrics"]["reward"],expected)
                self.assertEqual(frame["metrics"]["completed"],20)
                self.assertEqual(frame["metrics"]["unfinished"],0)
                self.assertEqual(frame["route_sha256"],"synthetic-test")

    def test_v1_load_and_v2_roundtrip(self):
        m=SharedPPO(4)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"v1.npz"
            np.savez(p,metadata=np.array(json.dumps(dict(version=1,features=FEATURES,weights=asdict(m.weights)))),**m.p)
            o=SharedPPO.load(p)
            self.assertEqual(o.reward_version,1)
            np.testing.assert_array_equal(m.act(np.ones((4,OBS_DIM)))[0],o.act(np.ones((4,OBS_DIM)))[0])
            o.save(p)
            self.assertEqual(SharedPPO.load(p).reward_version,1)

    def test_kl_rejection_and_invalid_rollout(self):
        m=SharedPPO(4)
        e=MultiAgentEnv(3,50,city_factory=FakeCity)
        try:
            b=rollout(e,m,5)
            before={k:v.copy() for k,v in m.p.items()}
            stats=m.update(*b,lr=.1,target_kl=1e-12)
            self.assertEqual(stats["epochs_accepted"],0)
            self.assertEqual(stats["kl_stopped"],1)
            self.assertEqual(m.steps,0)
            for k in before:np.testing.assert_array_equal(before[k],m.p[k])
            b[3][0]=float("nan")
            with self.assertRaises(ValueError):m.update(*b)
            self.assertEqual(m.steps,0)
            with self.assertRaises(ValueError):advantages([1],[0],gamma=2)
        finally:e.close()

    def test_paired_statistics(self):
        rows=[]
        for seed in (1,2,3):
            for model,kg in (("fixed",10),("shared_ppo",8)):
                rows.append(dict(n=2,profile="constant",start_time="08:00",duration=60,
                                 seed=seed,model=model,kg=kg,route_sha256=str(seed)))
        s=paired_summary(rows,draws=100)
        kg=next(x for x in s if x["metric"]=="kg")
        self.assertEqual(kg["mean_delta"],-2)
        self.assertEqual(kg["ci95"],[-2,-2])
        self.assertEqual(s,paired_summary(rows,draws=100))
        self.assertIsNone(next(x for x in s if x["metric"]=="travel")["mean_delta"])
        with self.assertRaises(ValueError):paired_summary(rows[:-1])
        with self.assertRaises(ValueError):paired_summary(rows+[rows[0]])
        rows[-1]["route_sha256"]="different"
        with self.assertRaises(ValueError):paired_summary(rows)

    def test_demand_and_dispersion(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            generate(a,seed=1);generate(b,seed=1)
            ra,rb=Path(a)/"traffic.rou.xml",Path(b)/"traffic.rou.xml"
            self.assertEqual(ra.read_bytes(),rb.read_bytes())
            self.assertEqual(len(ET.parse(ra).getroot().findall("vehicle")),264)
        c=np.zeros((21,21));c[10,10]=1
        z=advance(c,np.zeros_like(c),8,-8,loss=0)
        self.assertAlmostEqual(z.sum(),1)
        self.assertGreaterEqual(z.min(),0)

if __name__=="__main__":
    unittest.main()
