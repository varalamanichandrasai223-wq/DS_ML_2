import argparse, json, random, os
from pathlib import Path
import numpy as np, torch
from src.env import Env
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy
from ray.rllib.algorithms.dqn import DQNConfig
from ray.rllib.algorithms.dqn.dqn_torch_policy import DQNTorchPolicy
from ray.rllib.policy.sample_batch import SampleBatch as B
from ray.rllib.evaluation.postprocessing import compute_advantages

torch.set_num_threads(1)


def build(name, lr=0.0005, gpu=False):
    ppo = name != "dqn"
    config = (
        (PPOConfig() if ppo else DQNConfig())
        .api_stack(
            enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False
        )
        .framework("torch")
        .to_dict()
    )
    config.update(lr=lr, num_gpus=int(gpu), gamma=0.97)
    config["model"].update(fcnet_hiddens=[64, 64], fcnet_activation="tanh")
    if ppo:
        config.update(
            clip_param=0.2, entropy_coeff=0.01, use_kl_loss=False, kl_coeff=0.0
        )
    else:
        config.update(hiddens=[64], dueling=True, double_q=True)
    return (PPOTorchPolicy if ppo else DQNTorchPolicy)(
        Env.observation_space, Env.action_space, config
    )


def load(name):
    policy = build(name)
    policy.set_weights(dict(np.load("models/" + name + ".npz")))
    return lambda x: int(policy.compute_single_action(x, explore=False)[0])


def main():
    from torch.utils.tensorboard import SummaryWriter

    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["ppo", "dqn", "traffic"])
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--weight", type=float, default=1)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    name = args.name
    ppo = name != "dqn"
    path = Path("models") / name
    path.parent.mkdir(exist_ok=True)
    log = Path("reports") / (name + ".json")
    history = json.loads(log.read_text()) if args.resume else []
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    p = build(name, args.lr, args.gpu)
    if args.resume:
        p.set_weights(dict(np.load(str(path) + ".npz")))
    writer = SummaryWriter("experiments/" + name)
    env = Env(args.weight)
    replay = []
    try:
        for ep in range(len(history), len(history) + args.episodes):
            x, _ = env.reset(seed=args.seed + ep)
            rows = []
            for t in range(30):
                action, _, extra = p.compute_single_action(x, explore=ppo)
                if not ppo and random.random() < max(0.05, 1 - ep / 60):
                    action = random.randrange(16)
                y, r, done, _, _ = env.step(action)
                row = dict(
                    obs=x,
                    new_obs=y,
                    actions=int(action),
                    rewards=r,
                    terminateds=done,
                    truncateds=False,
                    weights=1.0,
                )
                if ppo:
                    for key in ("action_logp", "action_dist_inputs", "vf_preds"):
                        row[key] = extra[key]
                rows.append(row)
                x = y

            def batch(data):
                return B(
                    {
                        k: np.asarray(
                            [d[k] for d in data],
                            dtype=(
                                np.int64
                                if k == "actions"
                                else (
                                    bool
                                    if k in ("terminateds", "truncateds")
                                    else np.float32
                                )
                            ),
                        )
                        for k in data[0]
                    }
                )

            if ppo:
                b = compute_advantages(batch(rows), 0.0, gamma=0.97, lambda_=0.95)
                a = b["advantages"]
                b["advantages"] = (a - a.mean()) / (a.std() + 1e-6)
                for _ in range(4):
                    p.learn_on_batch(b)
            else:
                replay = (replay + rows)[-5000:]
                for _ in range(10):
                    p.learn_on_batch(batch(random.choices(replay, k=64)))
                if ep % 4 == 0:
                    p.update_target()
            score = sum(d["rewards"] for d in rows)
            history.append(
                dict(
                    episode=ep + 1,
                    reward=score,
                    kg=env.city.total,
                    seed=args.seed + ep,
                    lr=args.lr,
                    weight=args.weight,
                )
            )
            writer.add_scalar("return", score, ep)
            print(name, history[-1], flush=True)
            np.savez(str(path) + ".tmp.npz", **p.get_weights())
            os.replace(str(path) + ".tmp.npz", str(path) + ".npz")
            log.write_text(json.dumps(history))
    finally:
        env.close()
        writer.close()


if __name__ == "__main__":
    main()
