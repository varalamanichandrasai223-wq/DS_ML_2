import json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from src.multi_agent_env import OBS_DIM, FEATURES
from src.reward import RewardWeights

CHECKPOINT = Path("models/shared_ppo.npz")
VERSION = 2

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
    if not np.isfinite(r).all() or not np.isfinite(v).all() or not 0<=gamma<=1 or not 0<=lam<=1:
        raise ValueError("Invalid GAE inputs")
    out=np.empty_like(r)
    carry=0.
    for i in range(len(r)-1,-1,-1):
        carry=r[i]+gamma*(v[i+1] if i+1<len(v) else 0)-v[i]+gamma*lam*carry
        out[i]=carry
    return out,out+v

class SharedPPO:
    def __init__(self, seed=7, hidden=32, weights=None, reward_version=2):
        if not 1<=hidden<=256:
            raise ValueError("Hidden width must be 1–256")
        self.rng=np.random.default_rng(seed)
        self.weights=weights or RewardWeights()
        if reward_version not in (1,2):
            raise ValueError("Invalid reward version")
        self.reward_version=reward_version
        self.training_state=None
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

    def update(self, observations, actions, old_logs, rewards, values, lr=.0005,
               epochs=4, clip=.2, entropy=.01, target_kl=.02, gamma=.97, lam=.95,
               max_grad_norm=.5, episode_lengths=None):
        """Full-batch PPO, atomic update with KL trust guard and Huber critic."""
        if not (0<lr<=.1 and 1<=epochs<=100 and 0<clip<1 and
                0<=entropy<=1 and 0<target_kl<=1 and 0<max_grad_norm<=10):
            raise ValueError("Invalid PPO optimizer settings")
        if not len(observations) or not (len(observations)==len(actions)==len(old_logs)==len(rewards)==len(values)):
            raise ValueError("Mismatched PPO rollout")
        for x,a,l in zip(observations,actions,old_logs):
            x,a,l=map(np.asarray,(x,a,l))
            if (x.ndim!=2 or x.shape[1]!=OBS_DIM or not len(x) or
                    a.shape!=(len(x),) or l.shape!=a.shape or
                    not np.isin(a,[0,1]).all() or not np.isfinite(x).all() or
                    not np.isfinite(l).all() or (l>0).any()):
                raise ValueError("Invalid PPO observation, action or log probability")
        if episode_lengths is None:
            adv,returns=advantages(rewards,values,gamma,lam)
            sample_weights=None
        else:
            lengths=list(episode_lengths)
            if (not lengths or any(type(i) is not int or i<1 for i in lengths)
                    or sum(lengths)!=len(rewards)):
                raise ValueError("Invalid complete-episode boundaries")
            offset=0
            parts=[]
            for length in lengths:
                end=offset+length
                parts.append(advantages(rewards[offset:end],values[offset:end],gamma,lam))
                offset=end
            adv=np.concatenate([part[0] for part in parts])
            returns=np.concatenate([part[1] for part in parts])
            # Each decision has equal actor weight, independently of grid size.
            sample_weights=np.concatenate([np.full(len(o),1/(len(observations)*len(o)))
                                           for o in observations])
        if not np.isfinite(adv).all() or not np.isfinite(returns).all():
            raise ValueError("Nonfinite returns")
        critic_x=np.stack([pooled(x) for x in observations])
        x=np.concatenate(observations)
        a=np.concatenate(actions)
        old=np.concatenate(old_logs)
        adv=np.concatenate([np.full(len(o),v) for o,v in zip(observations,adv)])
        if sample_weights is None:
            sample_weights=np.full(len(a),1/len(a))
        center=float(np.dot(sample_weights,adv))
        spread=float(np.sqrt(np.dot(sample_weights,(adv-center)**2)))
        adv=(adv-center)/max(spread,1e-8)
        def average(x):
            return float(np.dot(sample_weights,x))
        scale=max(1.,float(np.std(returns)))
        def snapshot():
            return ({k:v.copy() for k,v in self.p.items()},
                    {k:v.copy() for k,v in self.m.items()},
                    {k:v.copy() for k,v in self.v.items()},self.steps)
        def restore(state):
            self.p,self.m,self.v,self.steps=state
        def diagnostics():
            p=self.probs(x)
            delta=logprob(p,a)-old
            ratio=np.exp(np.clip(delta,-20,20))
            kl=average(ratio-1-np.clip(delta,-20,20))
            return p,ratio,kl
        initial=snapshot()
        accepted=0
        stopped=0
        norm=0.
        try:
            for _ in range(epochs):
                previous=snapshot()
                h=np.tanh(x@self.p["w1"]+self.p["b1"])
                p,ratio,_=diagnostics()
                active=np.where(adv>=0,ratio<=1+clip,ratio>=1-clip)
                dz=-(active*adv*ratio)*(a-p)*sample_weights
                dz+=entropy*p*(1-p)*np.log(np.clip(p,1e-8,1)/np.clip(1-p,1e-8,1))*sample_weights
                dh=dz[:,None]*self.p["w2"]*(1-h*h)
                error=np.clip((critic_x@self.p["vw"]+self.p["vb"][0]-returns)/scale,-1,1)/len(returns)
                grads={"w1":x.T@dh,"b1":dh.sum(0),"w2":h.T@dz,"b2":np.array([dz.sum()]),
                       "vw":critic_x.T@error,"vb":np.array([error.sum()])}
                norm=float(np.sqrt(sum(np.sum(g*g) for g in grads.values())))
                if not np.isfinite(norm): raise FloatingPointError("Nonfinite gradient")
                self.steps+=1
                for k,g in grads.items():
                    g=g*min(1,max_grad_norm/max(norm,1e-12))
                    self.m[k]=.9*self.m[k]+.1*g
                    self.v[k]=.999*self.v[k]+.001*g*g
                    self.p[k]-=lr*(self.m[k]/(1-.9**self.steps))/(np.sqrt(self.v[k]/(1-.999**self.steps))+1e-8)
                if not all(np.isfinite(v).all() for group in (self.p,self.m,self.v) for v in group.values()):
                    raise FloatingPointError("Nonfinite optimizer state")
                if diagnostics()[2]>target_kl:
                    restore(previous)
                    stopped=1
                    break
                accepted+=1
            p,ratio,kl=diagnostics()
            ev=float(np.var(returns-(critic_x@self.p["vw"]+self.p["vb"][0])))
            variance=float(np.var(returns))
            result={"policy_kl_estimate":kl,
                    "value_mse":float(np.mean((critic_x@self.p["vw"]+self.p["vb"][0]-returns)**2)),
                    "policy_loss":-average(np.minimum(ratio*adv,np.clip(ratio,1-clip,1+clip)*adv)),
                    "entropy":-average(p*np.log(np.clip(p,1e-8,1))+(1-p)*np.log(np.clip(1-p,1e-8,1))),
                    "clip_fraction":average(np.abs(ratio-1)>clip),
                    "grad_norm":norm,"epochs_accepted":accepted,"kl_stopped":stopped,
                    "explained_variance":1-ev/variance if variance>1e-12 else 0.}
            if not all(np.isfinite(v) for v in result.values()):
                raise FloatingPointError("Nonfinite diagnostics")
            return result
        except Exception:
            restore(initial)
            raise

    def save(self,path=CHECKPOINT):
        path=Path(path)
        if path.resolve() in {Path("models/"+n+".npz").resolve() for n in ("ppo","dqn","traffic")}:
            raise ValueError("Legacy checkpoints are protected")
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".tmp.npz")
        meta=json.dumps({"version":VERSION,"features":FEATURES,"weights":asdict(self.weights),
                         "reward_version":self.reward_version,"steps":self.steps,
                         "rng":self.rng.bit_generator.state,"training_state":self.training_state},allow_nan=False)
        np.savez(tmp,metadata=np.array(meta),**self.p,
                 **{"m_"+k:v for k,v in self.m.items()},**{"v_"+k:v for k,v in self.v.items()})
        tmp.replace(path)

    @classmethod
    def load(cls,path=CHECKPOINT):
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z["metadata"].item()))
            if meta["version"] not in (1,VERSION) or tuple(meta["features"])!=FEATURES:
                raise ValueError("Incompatible shared PPO checkpoint")
            w=z["w1"]
            if w.ndim!=2 or w.shape[0]!=OBS_DIM:
                raise ValueError("Invalid input shape")
            version=meta["version"]
            model=cls(hidden=w.shape[1],weights=RewardWeights(**meta["weights"]),
                      reward_version=meta["reward_version"] if version==2 else 1)
            groups=[("",model.p)]
            if version==2:
                groups += [("m_",model.m),("v_",model.v)]
                model.steps=meta["steps"]
                if type(model.steps)!=int or model.steps<0:
                    raise ValueError("Invalid optimizer step")
                model.rng.bit_generator.state=meta["rng"]
                model.training_state=meta.get("training_state")
            for prefix,group in groups:
                for k,v in group.items():
                    arr=z[prefix+k]
                    if (arr.shape!=v.shape or arr.dtype.kind!='f' or not np.isfinite(arr).all()
                            or (prefix=="v_" and (arr<0).any())):
                        raise ValueError(f"Invalid checkpoint array {prefix+k}")
                    group[k]=arr.astype(float)
            return model
