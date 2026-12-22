"""NumPy parameter-sharing PPO (binary local actor, pooled global critic).

Per-agent clipped ratios with shared team advantages, not joint-ratio PPO or
a claim of full MAPPO/RLlib equivalence. No new runtime dependencies.
"""
import json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from src.multi_agent_env import OBS_DIM, FEATURES
from src.reward import RewardWeights

CHECKPOINT = Path("models/shared_ppo.npz")
VERSION = 1

def pooled(x):
    return np.concatenate((x.mean(axis=0),x.max(axis=0)))

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40,40)))

def logprob(p,a):
    p=np.clip(p,1e-8,1-1e-8)
    return a*np.log(p)+(1-a)*np.log1p(-p)

def advantages(rewards, values, gamma=.97, lam=.95):
    """Complete terminal episode, zero bootstrap at terminal."""
    r,v=np.asarray(rewards,float),np.asarray(values,float)
    if r.ndim!=1 or r.shape!=v.shape or not len(r):
        raise ValueError("Expected matching nonempty reward/value arrays")
    out=np.empty_like(r)
    carry=0.
    for i in range(len(r)-1,-1,-1):
        carry=r[i]+gamma*(v[i+1] if i+1<len(v) else 0)-v[i]+gamma*lam*carry
        out[i]=carry
    return out,out+v

class SharedPPO:
    def __init__(self, seed=7, hidden=32, weights=None):
        if not 1<=hidden<=256:
            raise ValueError("Hidden width must be 1–256")
        self.rng=np.random.default_rng(seed)
        self.weights=weights or RewardWeights()
        self.p={
            "w1":self.rng.normal(0,.2,(OBS_DIM,hidden)),
            "b1":np.zeros(hidden),
            "w2":self.rng.normal(0,.05,hidden),
            "b2":np.zeros(1),
            "vw":np.zeros(2*OBS_DIM),
            "vb":np.zeros(1),
        }
        self.m={k:np.zeros_like(v) for k,v in self.p.items()}
        self.v={k:np.zeros_like(v) for k,v in self.p.items()}
        self.steps=0

    def probs(self,x):
        h=np.tanh(x@self.p["w1"]+self.p["b1"])
        return sigmoid(h@self.p["w2"]+self.p["b2"])

    def act(self,x, sample=False):
        p=self.probs(x)
        a=(self.rng.random(p.shape)<p if sample else p>=.5).astype(np.int64)
        return a,logprob(p,a)

    def value(self,x):
        return float(pooled(x)@self.p["vw"]+self.p["vb"][0])

    def update(self, observations, actions, old_logs, rewards, values, lr=.0005, epochs=4, clip=.2):
        if not 0<lr<=.1 or not 1<=epochs<=100 or not 0<clip<1:
            raise ValueError("Invalid PPO optimizer settings")
        adv,returns=advantages(rewards,values)
        critic_x=np.stack([pooled(x) for x in observations])
        x=np.concatenate(observations)
        a=np.concatenate(actions)
        old=np.concatenate(old_logs)
        adv=np.concatenate([np.full(len(o),v) for o,v in zip(observations,adv)])
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        for _ in range(epochs):
            h=np.tanh(x@self.p["w1"]+self.p["b1"])
            p=self.probs(x)
            lp=logprob(p,a)
            ratio=np.exp(np.clip(lp-old,-20,20))
            # derivative of negative clipped surrogate; zero when clipped branch is active.
            active=np.where(adv>=0,ratio<=1+clip,ratio>=1-clip)
            dz=-(active*adv*ratio)*(a-p)/len(a)
            # Entropy bonus, derivative of -entropy.
            dz += .01*p*(1-p)*np.log(np.clip(p,1e-8,1)/np.clip(1-p,1e-8,1))/len(a)
            dh=dz[:,None]*self.p["w2"]*(1-h*h)
            error=(critic_x@self.p["vw"]+self.p["vb"][0]-returns)/len(returns)
            grads={"w1":x.T@dh,"b1":dh.sum(0),"w2":h.T@dz,"b2":np.array([dz.sum()]),
                   "vw":critic_x.T@error,"vb":np.array([error.sum()])}
            norm=np.sqrt(sum(np.sum(g*g) for g in grads.values()))
            self.steps+=1
            for k,g in grads.items():
                g=g*min(1,.5/max(norm,1e-12))
                self.m[k]=.9*self.m[k]+.1*g
                self.v[k]=.999*self.v[k]+.001*g*g
                self.p[k]-=lr*(self.m[k]/(1-.9**self.steps))/(np.sqrt(self.v[k]/(1-.999**self.steps))+1e-8)
        final=logprob(self.probs(x),a)
        return {"policy_kl_estimate":float(np.mean(old-final)),
                "value_mse":float(np.mean((critic_x@self.p["vw"]+self.p["vb"][0]-returns)**2))}

    def save(self,path=CHECKPOINT):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".tmp.npz")
        meta=json.dumps({"version":VERSION,"features":FEATURES,"weights":asdict(self.weights)})
        np.savez(tmp,metadata=np.array(meta),**self.p)
        tmp.replace(path)

    @classmethod
    def load(cls,path=CHECKPOINT):
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z["metadata"].item()))
            if meta["version"]!=VERSION or tuple(meta["features"])!=FEATURES:
                raise ValueError("Incompatible shared PPO checkpoint")
            w=z["w1"]
            if w.ndim!=2 or w.shape[0]!=OBS_DIM:
                raise ValueError("Invalid input shape")
            model=cls(hidden=w.shape[1],weights=RewardWeights(**meta["weights"]))
            for k,v in model.p.items():
                arr=z[k]
                if arr.shape!=v.shape or arr.dtype.kind!='f' or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid checkpoint array {k}")
                model.p[k]=arr.astype(float)
            return model
