# Model Training Guide

Use a new extracted copy before training. Each command replaces the named checkpoint and log. Stop the API before retraining and restart to clear cached policies.

```bash
python -m src.train ppo --episodes 250
python -m src.train dqn --episodes 250
python -m src.train traffic --weight 0 --episodes 250
python -m src.evaluate
python scripts/analyze.py
python -m scripts.plots
tensorboard --logdir experiments
```

For a smoke run use --episodes 2. For a warm start append --resume --episodes 20 to the relevant command with the original weight. Only model weights and log position resume. Optimizer, replay, target history and random streams restart. A clean run is required for reproduction. The saved .npz files contain arrays loaded without pickle.

Each policy uses two 64-unit tanh hidden layers. PPO performs four passes per 30-decision episode. DQN uses a 5,000-transition buffer, ten batches of 64 per episode and target refresh every fourth episode starting at zero. Epsilon falls from 1 to 0.05. Both use learning rate 0.0005. Equal environment steps do not imply equal compute. For tuning, compare --lr 0.0002 and 0.001 on a separate validation seed set. Keep all logs and avoid choosing on reported test seeds.

The tested route is Linux CPU. In Colab use a matching Python 3.12 runtime, extract the archive, change into its root, install dependencies and run the same headless commands. Persist models and reports before disconnecting. The optional --gpu flag needs a matching CUDA Torch installation and has not been validated.
