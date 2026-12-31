"""Real simulator gate; intentionally skip where SUMO/TraCI unavailable."""
import unittest,shutil,importlib.util
from src.shared_ppo import SharedPPO
from src.train_phase4 import collect_batch

@unittest.skipUnless(shutil.which("sumo") and shutil.which("netgenerate") and importlib.util.find_spec("traci"),
                     "SUMO/TraCI tools unavailable")
class Phase4Live(unittest.TestCase):
    def test_mixed_grid_real_batch(self):
        model=SharedPPO(7)
        batch,lengths,rows=collect_batch(model,[11001,11002,11003],[2,3,4],20,0,0)
        self.assertEqual(lengths,[2,2,2])
        self.assertEqual([r["n"] for r in rows],[2,3,4])
        self.assertTrue(all(r["metrics"]["scheduled"]>=r["completed"] for r in rows))
        model.update(*batch,episode_lengths=lengths)
