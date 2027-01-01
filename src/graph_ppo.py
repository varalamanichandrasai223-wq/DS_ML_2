"""One-hop mean-message graph PPO for the existing synthetic square topology.

H_i = tanh(X_i W_self + mean(X_neighbors) W_neighbor + b).
This is a trainable single mean-aggregation graph actor (not attention or full MAPPO).
The critic pools the concatenated local/message matrix. Graph checkpoints are v3;
legacy SharedPPO checkpoint contracts remain unchanged.
"""
from pathlib import Path
import numpy as np
from src.multi_agent_env import FEATURES, OBS_DIM, observe, MultiAgentEnv
from src.shared_ppo import SharedPPO

GRAPH_FEATURES=FEATURES+tuple("neighbor_mean_"+f for f in FEATURES)
GRAPH_CHECKPOINT=Path("models/graph_ppo.npz")

def adjacency(positions):
    """Undirected cardinal links at the simulator's 120 m spacing."""
    xy=np.asarray(positions,dtype=float)
    if xy.ndim!=2 or xy.shape[1]!=2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("Expected finite two-dimensional junction coordinates")
    delta=np.abs(xy[:,None,:]-xy[None,:,:])
    if np.any((delta.sum(axis=-1)==0)&~np.eye(len(xy),dtype=bool)):
        raise ValueError("Duplicate junction coordinates")
    return ((np.isclose(delta[:,:,0],120.,rtol=0,atol=.02)&np.isclose(delta[:,:,1],0.,rtol=0,atol=.02))|
            (np.isclose(delta[:,:,1],120.,rtol=0,atol=.02)&np.isclose(delta[:,:,0],0.,rtol=0,atol=.02)))

def graph_features(local,links):
    x=np.asarray(local,dtype=float)
    a=np.asarray(links)
    if x.ndim!=2 or x.shape[1]!=OBS_DIM or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid local feature matrix")
    if a.shape!=(len(x),len(x)) or not np.isin(a,[0,1]).all() or np.any(np.diag(a)) or not np.array_equal(a,a.T):
        raise ValueError("Invalid undirected adjacency matrix")
    mean=a@x/np.maximum(1,a.sum(axis=1,keepdims=True))
    return np.concatenate((x,mean),axis=1)

def graph_observe(city, ablate=False):
    local=observe(city)
    x=graph_features(local,adjacency(city.positions))
    if ablate: x[:,OBS_DIM:]=0.
    return x

class GraphEnv(MultiAgentEnv):
    def observation(self):
        return graph_observe(self.city)

class GraphPPO(SharedPPO):
    feature_names=GRAPH_FEATURES
    checkpoint_version=3
    accepted_versions=(3,)

    def __init__(self, seed=7, hidden=32, weights=None, reward_version=2):
        if reward_version!=2: raise ValueError("Graph PPO requires reward v2")
        super().__init__(seed,hidden,weights,reward_version)

    @classmethod
    def from_shared(cls,source,seed):
        """Zero new message weights so warm-start predictions match parent."""
        if type(source) is not SharedPPO or source.reward_version!=2:
            raise ValueError("Expected standard SharedPPO reward-v2 parent")
        m=cls(seed,source.p["w1"].shape[1],source.weights)
        m.p["w1"][:]=0
        m.p["w1"][:OBS_DIM]=source.p["w1"]
        for k in ("b1","w2","b2","vb"):m.p[k]=source.p[k].copy()
        m.p["vw"][:]=0
        m.p["vw"][:OBS_DIM]=source.p["vw"][:OBS_DIM]
        m.p["vw"][2*OBS_DIM:3*OBS_DIM]=source.p["vw"][OBS_DIM:]
        return m

    def save(self,path=GRAPH_CHECKPOINT):
        if Path(path).resolve()==Path("models/shared_ppo.npz").resolve():
            raise ValueError("Graph checkpoint must not replace the standard dashboard checkpoint")
        super().save(path)

    @classmethod
    def load(cls,path=GRAPH_CHECKPOINT):
        return super().load(path)
