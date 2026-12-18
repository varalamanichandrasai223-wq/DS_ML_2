"""Run from the repository root with python -m scripts.parity."""
from src.evaluate import run
for model in ['fixed','ppo','dqn']:
 a=list(run(model,seed=92001,duration=100))[0]
 b=list(run(model,seed=92001,duration=100,live=True))[-1]
 for k in ['kg','wait','completed','peak']:
  assert abs(a['metrics'][k]-b['metrics'][k])<1e-6
 print(model,'matches',a['metrics']['kg'])
