"""Does each trained policy actually use the CGM reading?

For every main-grid run (policy x lag x seed) this re-evaluates the final model on
the same 20 held-out days used in train.py, in two ways:

  normal : the observation the policy was trained on (re-run as a consistency check)
  blind  : CGM channel replaced by a constant 140 mg/dL for the whole day
           (closed loop: the patient still responds to the insulin actually given)

and, along the normal rollout, a local sensitivity probe: the action the policy
would output if the current CGM input were 30 mg/dL higher vs 30 mg/dL lower,
holding everything else fixed (same LSTM hidden state; for the frame-stacked MLP
all 4 stacked CGM values are shifted together). Reported as |a(+30) - a(-30)| in
action units ([-1, 1]; 1 unit = one steady-state basal rate below 0, four above).

If blind TIR ~ normal TIR and sensitivity ~ 0, the policy is effectively an
open-loop time-of-day schedule and CGM lag cannot affect it.

    python scripts/cgm_ablation.py --procs 6 [--prefix notime]
Writes results/processed/cgm_ablation.csv (one row per run).
"""
from __future__ import annotations

import argparse
import re
import warnings
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore")
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CGM_MIN, CGM_MAX = 39.0, 600.0
SHIFT = 30.0
BLIND_MGDL = 140.0


def scale(mgdl: float) -> float:
    return (mgdl - CGM_MIN) / (CGM_MAX - CGM_MIN)


class BlindCGM(gym.ObservationWrapper):
    def observation(self, obs):
        obs = np.array(obs, dtype=np.float32, copy=True)
        obs[0] = scale(BLIND_MGDL)
        return obs


def build_env(env_cfg: dict, frame_stack: int, blind: bool, seed: int):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
    from glucose_rl.make_env import make_single_env

    def _f():
        env = make_single_env(env_cfg)
        return BlindCGM(env) if blind else env
    venv = DummyVecEnv([_f])
    venv.seed(seed)
    return VecFrameStack(venv, n_stack=frame_stack) if frame_stack > 1 else venv


def rollout(model, cfg: dict, blind: bool, probe: bool):
    from glucose_rl.metrics import glycaemic_metrics
    recurrent = cfg["algo"] == "recurrent_ppo"
    fs, n_days, seed0 = cfg["frame_stack"], cfg["eval"]["final_days"], cfg["eval"]["seed"]
    venv = build_env(cfg["env"], fs, blind, seed0)
    obs_dim = venv.observation_space.shape[0] // fs
    cgm_idx = [k * obs_dim for k in range(fs)]
    delta = SHIFT / (CGM_MAX - CGM_MIN)
    tirs, tbrs, sens = [], [], []
    for d in range(n_days):
        venv.seed(seed0 + d)
        obs = venv.reset()
        state, start, done, bgs = None, np.ones((1,), bool), False, []
        while not done:
            if probe:
                hi, lo = obs.copy(), obs.copy()
                hi[0, cgm_idx] += delta
                lo[0, cgm_idx] -= delta
                kw = dict(state=state, episode_start=start, deterministic=True) if recurrent \
                    else dict(deterministic=True)
                a_hi, _ = model.predict(hi, **kw)
                a_lo, _ = model.predict(lo, **kw)
                sens.append(abs(float(a_hi[0, 0]) - float(a_lo[0, 0])))
            if recurrent:
                action, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = venv.step(action)
            start, done = dones, bool(dones[0])
            bgs.append(infos[0]["bg"])
        m = glycaemic_metrics(np.array(bgs))
        tirs.append(m["tir_70_180"])
        tbrs.append(m["tbr_70"])
    venv.close()
    return float(np.mean(tirs)), float(np.mean(tbrs)), (float(np.mean(sens)) if sens else np.nan)


def one_run(run_dir: str) -> dict:
    import torch
    torch.set_num_threads(1)
    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import PPO
    run_dir = Path(run_dir)
    cfg = yaml.safe_load(open(run_dir / "config_resolved.yaml"))
    algo = RecurrentPPO if cfg["algo"] == "recurrent_ppo" else PPO
    model = algo.load(run_dir / "model.zip", device="cpu")
    tir_n, tbr_n, sens = rollout(model, cfg, blind=False, probe=True)
    tir_b, tbr_b, _ = rollout(model, cfg, blind=True, probe=False)
    m = re.search(r"^[a-z]+_(\w+?)_lag(\d+)$", run_dir.parent.name)
    row = {"policy": m[1], "lag": int(m[2]), "seed": int(run_dir.name[4:]),
           "tir_normal": tir_n, "tbr70_normal": tbr_n, "tir_blind": tir_b, "tbr70_blind": tbr_b,
           "sens_pm30": sens}
    print(row, flush=True)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--prefix", default="main", help="run-name prefix: main or notime")
    args = ap.parse_args()
    runs = sorted(str(p.parent) for p in (ROOT / "results" / "raw").glob(f"{args.prefix}_*/seed*/model.zip"))
    print(f"{len(runs)} runs", flush=True)
    with Pool(args.procs) as pool:
        rows = pool.map(one_run, runs, chunksize=1)
    out = ROOT / "results" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    name = "cgm_ablation.csv" if args.prefix == "main" else f"cgm_ablation_{args.prefix}.csv"
    pd.DataFrame(rows).sort_values(["policy", "lag", "seed"]).to_csv(out / name, index=False)
    print("wrote", out / name)
