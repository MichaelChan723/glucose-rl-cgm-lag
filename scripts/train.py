"""Train one (config, seed) run on the T1D basal-insulin env and evaluate it.

Usage:
    python scripts/train.py --config configs/pilot/ppo_lag0.yaml --seed 0
    python scripts/train.py --config configs/main/lstm_lag15.yaml --seed 3 --timesteps 20000  # quick test

Writes everything to results/raw/<run_name>/seed<seed>/:
    config_resolved.yaml   the exact config used (after CLI overrides)
    meta.json              versions, hardware, wall-clock time, run id
    monitor/               per-env training episode logs (SB3 Monitor CSVs)
    eval_curve.csv         periodic evaluation on fixed held-out days
    final_eval_days.csv    per-day metrics of the final policy on held-out days
    final_eval_traces.csv  5-min BG/CGM/insulin traces of the final policy
    model.zip              trained policy (gitignored; link from README if shared)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import uuid
import warnings
from copy import deepcopy
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sb3_contrib import RecurrentPPO  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

from glucose_rl.make_env import make_vec_env  # noqa: E402
from glucose_rl.metrics import glycaemic_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- eval
def evaluate(model, env_cfg: dict, frame_stack: int, n_days: int, seed0: int,
             recurrent: bool, keep_traces: bool = False):
    """Run the deterministic policy on n_days held-out days (seeds seed0..seed0+n_days-1).

    The same seeds are used for every condition, so all policies face identical
    patients' initial states, meals and sensor-noise sequences.
    """
    venv = make_vec_env(env_cfg, n_envs=1, seed=seed0, frame_stack=frame_stack, subproc=False)
    rows, traces = [], []
    for d in range(n_days):
        venv.seed(seed0 + d)
        obs = venv.reset()
        state, start = None, np.ones((1,), dtype=bool)
        bgs, done, steps, ret = [], False, 0, 0.0
        while not done:
            if recurrent:
                action, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, r, dones, infos = venv.step(action)
            info = infos[0]
            start = dones
            done = bool(dones[0])
            bgs.append(info["bg"])
            ret += float(r[0])
            steps += 1
            if keep_traces:
                traces.append({"day": d, "step": steps, "bg": info["bg"], "cgm": info["cgm"],
                               "basal": info.get("basal", np.nan), "meal": info.get("meal", np.nan)})
        m = glycaemic_metrics(np.array(bgs))
        m.update({"day": d, "eval_seed": seed0 + d, "return": ret, "steps": steps,
                  "terminated_early": int(steps < _max_steps(venv))})
        rows.append(m)
    venv.close()
    return pd.DataFrame(rows), pd.DataFrame(traces)


def _max_steps(venv) -> int:
    inner = venv
    while hasattr(inner, "venv"):
        inner = inner.venv
    return inner.envs[0].unwrapped.max_steps


class PeriodicEval(BaseCallback):
    def __init__(self, cfg: dict, out_csv: Path):
        super().__init__()
        self.cfg, self.out_csv = cfg, out_csv
        self.every = cfg["eval"]["every_steps"]
        self.next_at = self.every
        self.rows = []

    def _run(self):
        df, _ = evaluate(self.model, self.cfg["env"], self.cfg["frame_stack"],
                         self.cfg["eval"]["curve_days"], self.cfg["eval"]["seed"],
                         self.cfg["algo"] == "recurrent_ppo")
        row = {"timesteps": self.num_timesteps, **df.drop(columns=["day", "eval_seed"]).mean().to_dict()}
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.out_csv, index=False)
        if self.verbose:
            print(f"[eval] t={self.num_timesteps:>8d}  TIR={row['tir_70_180']:5.1f}%  "
                  f"TBR70={row['tbr_70']:4.1f}%  early_term={row['terminated_early']:.2f}")

    def _on_training_start(self):
        self._run()  # untrained policy = step 0 of the learning curve

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_at:
            self._run()
            self.next_at += self.every
        return True


# ------------------------------------------------------------------------------ main
def build_model(cfg: dict, venv, seed: int, tb_dir: str):
    pk = deepcopy(cfg.get("policy_kwargs", {}))
    if "activation_fn" in pk:
        pk["activation_fn"] = getattr(torch.nn, pk["activation_fn"])
    common = dict(env=venv, seed=seed, verbose=0, tensorboard_log=tb_dir, device="cpu",
                  policy_kwargs=pk, **cfg["ppo"])
    if cfg["algo"] == "ppo":
        return PPO("MlpPolicy", **common)
    if cfg["algo"] == "recurrent_ppo":
        return RecurrentPPO("MlpLstmPolicy", **common)
    raise ValueError(cfg["algo"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--timesteps", type=int, default=None, help="override total_timesteps (for smoke tests)")
    ap.add_argument("--out", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--vec", choices=["subproc", "dummy"], default="subproc",
                    help="subproc: one worker process per env (fast, ~12x RAM); dummy: all envs in "
                         "this process (same results, low RAM; use when running several jobs at once)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.timesteps:
        cfg["total_timesteps"] = args.timesteps
    seed = args.seed
    run_dir = Path(args.out) / cfg["run_name"] / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "monitor").mkdir(exist_ok=True)
    yaml.safe_dump({**cfg, "seed": seed}, open(run_dir / "config_resolved.yaml", "w"), sort_keys=False)

    torch.set_num_threads(1)
    venv = make_vec_env(cfg["env"], n_envs=cfg["n_envs"], seed=seed, frame_stack=cfg["frame_stack"],
                        subproc=(args.vec == "subproc"), monitor_dir=str(run_dir / "monitor"))
    model = build_model(cfg, venv, seed, str(run_dir / "tb"))
    n_params = sum(p.numel() for p in model.policy.parameters())
    print(f"run={cfg['run_name']} seed={seed} algo={cfg['algo']} frame_stack={cfg['frame_stack']} "
          f"lag={cfg['env'].get('cgm_lag_minutes', 0)}min params={n_params} steps={cfg['total_timesteps']}")

    t0 = time.time()
    cb = PeriodicEval(cfg, run_dir / "eval_curve.csv")
    cb.verbose = 1
    model.learn(total_timesteps=cfg["total_timesteps"], callback=cb, progress_bar=False)
    train_secs = time.time() - t0
    venv.close()

    days, traces = evaluate(model, cfg["env"], cfg["frame_stack"], cfg["eval"]["final_days"],
                            cfg["eval"]["seed"], cfg["algo"] == "recurrent_ppo", keep_traces=True)
    days.to_csv(run_dir / "final_eval_days.csv", index=False)
    traces.to_csv(run_dir / "final_eval_traces.csv", index=False)
    model.save(run_dir / "model.zip")

    import gymnasium, sb3_contrib, simglucose, stable_baselines3  # noqa: E401
    meta = {
        "run_id": f"{cfg['run_name']}_s{seed}_{uuid.uuid4().hex[:8]}",
        "started_unix": t0, "train_seconds": train_secs, "policy_params": n_params,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "cpu": platform.processor(), "cpu_count": os.cpu_count(),
        "torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__,
        "sb3_contrib": sb3_contrib.__version__, "gymnasium": gymnasium.__version__,
        "simglucose": getattr(simglucose, "__version__", "0.2.11"),
    }
    json.dump(meta, open(run_dir / "meta.json", "w"), indent=2)
    s = days.mean(numeric_only=True)
    print(f"done in {train_secs/60:.1f} min | final TIR={s['tir_70_180']:.1f}%  TBR70={s['tbr_70']:.1f}%  "
          f"TAR180={s['tar_180']:.1f}%  early_term={s['terminated_early']:.2f}")


if __name__ == "__main__":
    main()
