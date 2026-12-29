"""Real SUMO integration gates; skip only when simulator tooling is absent."""
import importlib.util
import shutil
import unittest
import numpy as np
from src.multi_agent_env import MultiAgentEnv
from src.shared_ppo import SharedPPO
from src.train_shared_ppo import rollout

@unittest.skipUnless(shutil.which("sumo") and shutil.which("netgenerate") and importlib.util.find_spec("traci"),
                     "SUMO/TraCI tools unavailable")
class LiveTests(unittest.TestCase):
    def test_real_training_rollout(self):
        model=SharedPPO(7)
        for n in (2,3,4):
            e=MultiAgentEnv(n,40)
            try:
                b=rollout(e,model,92001,demand_profile="weekday",live=True)
                self.assertEqual(len(b[3]),4)
                self.assertEqual(b[0][0].shape[0],n*n)
                self.assertTrue(np.isfinite(b[3]).all())
                self.assertTrue(all(np.isfinite(v) for v in model.update(*b).values()))
            finally:
                e.close()
    def test_guard_real_signal(self):
        e=MultiAgentEnv(2,90)
        try:
            e.reset(seed=7,demand=0,live=True)
            c=e.city
            c.tick(15)
            self.assertEqual(c.green,[0]*4)
            for _ in range(9): c.tick(15)
            c.tick(15)
            self.assertEqual(c.green,[1]*4)
            self.assertTrue(all(c.age[i]<0 for i in range(4)))
            for _ in range(3):c.tick(15)
            self.assertTrue(all(c.age[i]>=0 for i in range(4)))
            c.tick(15)
            self.assertEqual(c.signal_audit.amber_ticks,12)
            self.assertEqual(c.signal_audit.switches,4)
            self.assertTrue(all(c.s.trafficlight.getPhase(j)==2 for j in c.ids))
            from src.phase3_metrics import metrics
            self.assertEqual(metrics(c)["unfinished"],0)
        finally:
            e.close()
