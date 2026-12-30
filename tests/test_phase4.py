"""Offline Phase 4 regression tests; no simulator-performance measurements."""
import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.shared_ppo import SharedPPO, advantages
from src.multi_agent_env import MultiAgentEnv, OBS_DIM
from src.train_shared_ppo import rollout
from src.train_phase4 import collect_batch
from src.phase4_scenarios import scenario,stage_for,used_seeds
from test_shared_ppo import FakeCity


class Phase4Tests(unittest.TestCase):
    def test_schedule_reproducible_and_bounds(self):
        for stage in ("foundation","diverse","stress"):
            a=scenario(71,2,stage)
            self.assertEqual(a,scenario(71,2,stage))
            self.assertTrue(0<=a["truck"]<=1)
            self.assertTrue(abs(a["u"])<=5 and abs(a["v"])<=5)
        self.assertEqual([stage_for(i,2,3) for i in (0,2,5)],["foundation","diverse","stress"])
        with self.assertRaises(ValueError):scenario(3,5,"stress")

    def test_episode_boundary_no_reward_leakage(self):
        model=SharedPPO(9)
        x=np.ones((4,OBS_DIM))
        a,lp=model.act(x)
        with patch("src.shared_ppo.advantages",wraps=advantages) as gae:
            model.update([x,x],[a,a],[lp,lp],[1,100],[0,0],episode_lengths=[1,1])
            self.assertEqual(gae.call_count,2)
            self.assertEqual(list(gae.call_args_list[0].args[0]),[1])
            self.assertEqual(list(gae.call_args_list[1].args[0]),[100])

    def test_invalid_boundaries_no_mutation(self):
        model=SharedPPO(9)
        x=np.zeros((4,OBS_DIM));a,lp=model.act(x)
        before=model.steps
        for lengths in ([2],[0,1],[True],[1.0]):
            with self.assertRaises(ValueError):
                model.update([x],[a],[lp],[1],[0],episode_lengths=lengths)
        self.assertEqual(before,model.steps)

    def test_equal_decision_weighting(self):
        # Duplicate agents within one decision. Its total weight must stay unchanged.
        m1=SharedPPO(9);m2=SharedPPO(9)
        x=np.random.default_rng(3).normal(size=(4,OBS_DIM))
        y=np.random.default_rng(4).normal(size=(4,OBS_DIM))
        a,lp=m1.act(x);b,lq=m1.act(y)
        m1.update([x,y],[a,b],[lp,lq],[1,2],[0,0],episode_lengths=[1,1])
        m2.update([np.repeat(x,4,axis=0),y],[np.repeat(a,4),b],
                  [np.repeat(lp,4),lq],[1,2],[0,0],episode_lengths=[1,1])
        for k in m1.p: np.testing.assert_allclose(m1.p[k],m2.p[k],atol=1e-12)

    def test_mixed_grid_batch_and_resume(self):
        factory=lambda n,duration,weights,reward_version: MultiAgentEnv(n,duration,weights,FakeCity,reward_version)
        m=SharedPPO(9)
        with patch("src.train_phase4.metrics",return_value={}):
            batch,lens,rows=collect_batch(m,[11,12,13],[2,3,4],20,1,1,env_factory=factory)
            self.assertEqual(lens,[2,2,2])
            self.assertEqual([len(batch[0][i]) for i in (0,2,4)],[4,9,16])
            m.update(*batch,episode_lengths=lens)
            m.training_state=dict(config={"validation_seeds":[91]},history=rows,ancestor_seeds=[8])
            self.assertEqual(used_seeds(m),{8,11,12,13,91})
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/"test.npz";m.save(path);other=SharedPPO.load(path)
                one=collect_batch(m,[14,15],[2,3,4],20,1,1,3,env_factory=factory)
                two=collect_batch(other,[14,15],[2,3,4],20,1,1,3,env_factory=factory)
                m.update(*one[0],episode_lengths=one[1])
                other.update(*two[0],episode_lengths=two[1])
                for k in m.p: np.testing.assert_array_equal(m.p[k],other.p[k])

    def test_cli_resume_and_compare(self):
        from src.train_phase4 import main as train
        from scripts.compare_phase4 import main as compare
        from unittest.mock import patch
        import sys,json
        factory=lambda n,duration,weights,reward_version: MultiAgentEnv(n,duration,weights,FakeCity,reward_version)
        def batch(*args,**kwargs):return collect_batch(*args,**kwargs,env_factory=factory)
        def synthetic_evaluation(*args,**kwargs):
            yield {"route_sha256":str(kwargs["seed"]),"metrics":{"kg":1.,"completed":2}}
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/"base.npz"; out=Path(d)/"phase4.npz"; log=Path(d)/"log.json"
            model=SharedPPO()
            model.training_state=dict(config={"validation_seeds":[900]},history=[{"seed":6}])
            model.save(base)
            baseline=base.read_bytes()
            common=["train","--batch-episodes","2","--duration","20","--output",str(out),"--log",str(log)]
            with patch("src.train_phase4.collect_batch",side_effect=batch),patch("src.train_phase4.metrics",return_value={}):
                with patch.object(sys,"argv",common+["--updates","1","--warm-start",str(base)]): train()
                with patch.object(sys,"argv",common+["--updates","2","--resume"]): train()
            self.assertEqual(base.read_bytes(),baseline)
            candidate=SharedPPO.load(out)
            self.assertEqual(len(candidate.training_state["history"]),4)
            self.assertIn(6,used_seeds(candidate))
            report=Path(d)/"comparison.csv"
            args=["compare","--baseline",str(base),"--candidate",str(out),"--grids","2","--stages","foundation",
                  "--seeds","94001","94002","--duration","20","--bootstrap-draws","100","--out",str(report)]
            with patch("src.evaluate.run",side_effect=synthetic_evaluation),patch.object(sys,"argv",args):compare()
            self.assertEqual(len(report.read_text().splitlines()),5)
            data=json.loads(report.with_suffix(".paired.json").read_text())
            self.assertTrue(data["parent_matches_baseline"])
            self.assertTrue(data["seed_overlap_checked"])

    def test_missing_provenance_rejected(self):
        with self.assertRaises(ValueError):used_seeds(SharedPPO())

if __name__=="__main__":unittest.main()
