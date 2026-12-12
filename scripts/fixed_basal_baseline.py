"""Non-learning reference: the best *constant* basal rate.

Several trained policies (all LSTMs, and every policy when the clock input is
present) behave close to a constant or time-of-day basal. This script measures how
far a single constant rate gets, so the paper can say whether RL adds anything.

The constant action a in [-1, 1] (same mapping as the RL agents) is swept on a grid.
To avoid choosing on the test set, the best rate is SELECTED on 20 training-style days
(seeds 0..19) and REPORTED on the same 20 held-out days every RL policy was scored on
(seeds 100000..100019). CGM lag is irrelevant to a constant policy.

    python scripts/fixed_basal_baseline.py --procs 6
Writes results/processed/fixed_basal_sweep.csv and fixed_basal_best.csv
"""
from __future__ import annotations

import argparse
import warnings
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs" / "main" / "mlp_lag0.yaml"))
SELECT_SEEDS = list(range(0, 20))
TEST_SEEDS = list(range(CFG["eval"]["seed"], CFG["eval"]["seed"] + CFG["eval"]["final_days"]))


def score(a: float, seeds: list[int]) -> dict:
    from glucose_rl.env import T1DBasalEnv
    from glucose_rl.metrics import glycaemic_metrics
    env_cfg = {k: v for k, v in CFG["env"].items() if k not in ("cgm_lag_minutes", "extra_noise_std_mgdl")}
    env = T1DBasalEnv(**env_cfg)
    rows = []
    for s in seeds:
        env.reset(seed=s)
        bgs, done, steps = [], False, 0
        while not done:
            _, _, term, trunc, info = env.step(np.array([a], dtype=np.float32))
            bgs.append(info["bg"])
            steps += 1
            done = term or trunc
        m = glycaemic_metrics(np.array(bgs))
        m["terminated_early"] = 100.0 * (steps < env.max_steps)
        rows.append(m)
    out = pd.DataFrame(rows).mean().to_dict()
    out["basal_U_per_h"] = env.action_to_basal(a) * 60
    return out


def job(args):
    a, split = args
    return {"action": a, "split": split, **score(a, SELECT_SEEDS if split == "select" else TEST_SEEDS)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--n", type=int, default=41, help="grid points over [-1, 1]")
    args = ap.parse_args()
    grid = np.round(np.linspace(-1, 1, args.n), 4)
    with Pool(args.procs) as pool:
        rows = pool.map(job, [(float(a), sp) for sp in ("select", "test") for a in grid], chunksize=1)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "fixed_basal_sweep.csv", index=False)
    sel = df[df.split == "select"]
    a_best = sel.loc[sel.tir_70_180.idxmax(), "action"]
    best = df[df.action == a_best]
    best.to_csv(out / "fixed_basal_best.csv", index=False)
    test = df[df.split == "test"]
    print(f"best constant action (chosen on select days) a={a_best}  "
          f"basal={best.basal_U_per_h.iloc[0]:.2f} U/h")
    print(best[["split", "tir_70_180", "tbr_70", "tbr_54", "tar_180", "terminated_early"]].round(2).to_string(index=False))
    print(f"oracle (best on test days): TIR={test.tir_70_180.max():.1f}% at a={test.loc[test.tir_70_180.idxmax(), 'action']}")
    print(f"steady-state basal (a=0): test TIR={test[test.action == 0].tir_70_180.iloc[0]:.1f}%")
