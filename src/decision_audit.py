"""Read-only decision attribution. Sensitivities are descriptive, not causal."""
import numpy as np
from src.multi_agent_env import OBS_DIM
from src.signal_safety import safe_target, MIN_GREEN, FORCE_SWITCH_AGE

def sensitivities(model,x):
    """Analytic d(P(request=1))/d(normalized feature), at supplied feature rows."""
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=model.obs_dim or not np.isfinite(x).all():
        raise ValueError("Invalid feature matrix")
    h=np.tanh(x@model.p["w1"]+model.p["b1"])
    p=model.probs(x)
    # sigmoid implementation clips logit at +/-40. Derivative is zero outside.
    z=h@model.p["w2"]+model.p["b2"]
    return (((1-h*h)*model.p["w2"])@model.p["w1"].T)*(p*(1-p)*(np.abs(z)<40))[:,None]

def guard_reason(age):
    if age<0:return "amber"
    if age<MIN_GREEN:return "minimum_green"
    if age>=FORCE_SWITCH_AGE:return "forced_rotation"
    return "policy"

def explain(city,model,x,actions,top_k=4):
    """Inspect each raw request and predicted guard target at a decision boundary."""
    if type(top_k) is not int or not 1<=top_k<=model.obs_dim:
        raise ValueError("Invalid top-k")
    p=model.probs(x); grad=sensitivities(model,x)
    if len(city.ids)!=len(x) or len(actions)!=len(x):
        raise ValueError("Mismatch between observations and junctions")
    if not np.isin(actions,[0,1]).all(): raise ValueError("Nonbinary request")
    no_message=None
    if model.obs_dim==2*OBS_DIM:
        masked=x.copy();masked[:,OBS_DIM:]=0
        no_message=model.probs(masked)
    rows=[]
    for i,j in enumerate(city.ids):
        a=int(actions[i]); current=int(city.green[i]);age=int(city.age[i])
        guard=safe_target(a,current,age)
        order=np.argsort(-np.abs(grad[i]),kind="stable")[:top_k]
        rows.append(dict(time=int(city.t),junction=str(j),phase=current,age=age,
                         raw_probability=float(p[i]),requested=a,guard_target=int(guard),
                         guard_reason=guard_reason(age),override=bool(guard!=a),
                         top_features=[dict(feature=model.feature_names[k],value=float(x[i,k]),
                                            probability_derivative=float(grad[i,k])) for k in order],
                         probability_without_messages=None if no_message is None else float(no_message[i]),
                         request_changes_without_messages=None if no_message is None else bool((no_message[i]>=.5)!=a)))
    return rows
