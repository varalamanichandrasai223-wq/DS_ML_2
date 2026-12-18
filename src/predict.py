"""CPU-only greedy inference for EcoTwin's specific RLlib policy checkpoints."""
import numpy as np

def load(name):
    if name not in ("ppo","traffic","dqn"):
        raise ValueError(name)
    with np.load("models/" + name + ".npz", allow_pickle=False) as f:
        params = dict(f)

    def linear(key, x):
        prefix = key + "._model.0."
        return params[prefix+"weight"] @ x + params[prefix+"bias"]

    def predict(x):
        h = np.asarray(x, dtype=np.float32)
        for layer in ("_hidden_layers.0", "_hidden_layers.1"):
            h = np.tanh(linear(layer, h))
        if name == "dqn":
            # Dueling Q = V + A - mean(A). Only A affects the greedy choice.
            h = np.maximum(0, linear("advantage_module.dueling_A_0", h))
            scores = linear("advantage_module.A", h)
        else:
            scores = linear("_logits", h)
        return int(np.argmax(scores))
    return predict
