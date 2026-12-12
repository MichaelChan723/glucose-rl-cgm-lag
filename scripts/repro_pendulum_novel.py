"""Baseline reproduction: PPO vs RecurrentPPO on velocity-masked Pendulum (RL Zoo).

Reproduces the qualitative result documented by sb3-contrib / RL Baselines3 Zoo:
removing velocity from Pendulum's observation (PendulumNoVel) breaks memoryless
PPO, and an LSTM policy (RecurrentPPO) recovers performance.

Conditions (hyperparameters copied verbatim from rl_zoo3 hyperparams/ppo.yml
`Pendulum-v1` and hyperparams/ppo_lstm.yml `PendulumNoVel-v1`, rl_zoo3 v2.x):
    full_ppo   : PPO, full observation        (reference upper bound)
    novel_ppo  : PPO, velocity masked         (expected to fail)
    novel_lstm : RecurrentPPO, velocity masked (expected to recover)

Usage:
    python scripts/repro_pendulum_novel.py --seeds 0 1 2 3 4
Outputs: results/raw/repro_pendulum/<condition>/seed<k>/{eval_curve.csv, meta.json}
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch.nn as nn  # noqa: E402
from rl_zoo3.wrappers import MaskVelocityWrapper  # noqa: E402
from sb3_contrib import RecurrentPPO  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import VecNormalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOTAL = 100_000  # rl_zoo3 n_timesteps for both configs

ZOO_PPO = dict(n_steps=1024, gae_lambda=0.95, gamma=0.9, n_epochs=10, ent_coef=0.0,
               learning_rate=1e-3, clip_range=0.2, use_sde=True, sde_sample_freq=4)
ZOO_LSTM = dict(ZOO_PPO, policy_kwargs=dict(ortho_init=False, activation_fn=nn.ReLU,
                                            lstm_hidden_size=64, enable_critic_lstm=True,
                                            net_arch=dict(pi=[64], vf=[64])))
CONDITIONS = {
    "full_ppo": dict(algo=PPO, policy="MlpPolicy", mask=False, normalize=False, hp=ZOO_PPO),
    "novel_ppo": dict(algo=PPO, policy="MlpPolicy", mask=True, normalize=False, hp=ZOO_PPO),
    "novel_lstm": dict(algo=RecurrentPPO, policy="MlpLstmPolicy", mask=True, normalize=True, hp=ZOO_LSTM),
}


def make(mask: bool, n_envs: int, seed: int, normalize: bool, training: bool = True, stats=None):
    wrapper = MaskVelocityWrapper if mask else None
    venv = make_vec_env("Pendulum-v1", n_envs=n_envs, seed=seed, wrapper_class=wrapper)
    if normalize:
        venv = VecNormalize(venv, training=training, norm_reward=training)
        if stats is not None:
            venv.obs_rms = stats.obs_rms
    return venv


def evaluate(model, cond, seed, train_env, n_episodes=10):
    env = make(cond["mask"], 1, seed + 50_000, cond["normalize"], training=False,
               stats=train_env if cond["normalize"] else None)
    rets = []
    for _ in range(n_episodes):
        obs, state, start, done, ret = env.reset(), None, np.ones((1,), bool), False, 0.0
        while not done:
            if cond["algo"] is RecurrentPPO:
                a, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
            else:
                a, _ = model.predict(obs, deterministic=True)
            obs, r, dones, infos = env.step(a)
            start, done = dones, bool(dones[0])
            # with VecNormalize(training=False, norm_reward=False) r is the raw reward
            ret += float(r[0])
        rets.append(ret)
    env.close()
    return float(np.mean(rets)), float(np.std(rets))


def run(name, seed, eval_every=10_000):
    cond = CONDITIONS[name]
    out = ROOT / "results" / "raw" / "repro_pendulum" / name / f"seed{seed}"
    if (out / "eval_curve.csv").exists():
        print(f"{name} seed={seed} already done, skipping")
        return
    out.mkdir(parents=True, exist_ok=True)
    venv = make(cond["mask"], 4, seed, cond["normalize"])
    model = cond["algo"](cond["policy"], venv, seed=seed, device="cpu", verbose=0, **cond["hp"])
    rows, t0 = [], time.time()
    for t in range(0, TOTAL + 1, eval_every):
        if t > 0:
            model.learn(eval_every, reset_num_timesteps=False)
        m, s = evaluate(model, cond, seed, venv)
        rows.append({"timesteps": t, "mean_return": m, "std_return": s})
        print(f"{name:10s} seed={seed} t={t:>6d} return={m:8.1f} ± {s:6.1f}")
    pd.DataFrame(rows).to_csv(out / "eval_curve.csv", index=False)
    json.dump({"condition": name, "seed": seed, "train_seconds": time.time() - t0,
               "hyperparams": {k: str(v) for k, v in cond["hp"].items()}},
              open(out / "meta.json", "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    args = ap.parse_args()
    for c in args.conditions:
        for s in args.seeds:
            run(c, s)
