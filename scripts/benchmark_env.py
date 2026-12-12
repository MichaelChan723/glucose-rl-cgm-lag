"""Measure simulator throughput and sanity-check controllers.

Runs N simulated days with three fixed policies (no insulin, steady-state basal,
max basal) and reports steps/sec and glycaemic metrics. The steady-state-basal
policy is the reference any learned policy should beat.

Usage: python scripts/benchmark_env.py --days 5 --patient adolescent#001
"""
import argparse
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from glucose_rl.env import T1DBasalEnv  # noqa: E402
from glucose_rl.metrics import glycaemic_metrics  # noqa: E402


def run(env, policy, days, seed0=1000):
    bgs, steps, terms = [], 0, 0
    t0 = time.perf_counter()
    for d in range(days):
        env.reset(seed=seed0 + d)
        done = False
        while not done:
            _, _, term, trunc, info = env.step(np.array([policy(env)]))
            bgs.append(info["bg"])
            steps += 1
            done = term or trunc
        terms += int(term)
    dt = time.perf_counter() - t0
    return steps / dt, terms, glycaemic_metrics(np.array(bgs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--patient", default="adolescent#001")
    args = ap.parse_args()
    env = T1DBasalEnv(patient_name=args.patient)
    print(f"patient={args.patient} basal_ss={env.basal_ss:.4f} U/min  sample_time={env.sample_time} min  "
          f"steps/day={env.max_steps}")
    policies = {
        "zero_insulin": lambda e: -1.0,
        "steady_basal": lambda e: e.basal_to_action(e.basal_ss),
        "max_basal": lambda e: 1.0,
    }
    for name, pol in policies.items():
        sps, terms, m = run(env, pol, args.days)
        print(f"{name:13s} {sps:7.0f} steps/s  early_terms={terms}/{args.days}  "
              f"TIR={m['tir_70_180']:5.1f}%  TBR70={m['tbr_70']:5.1f}%  TAR180={m['tar_180']:5.1f}%  "
              f"meanBG={m['mean_bg']:6.1f}  risk={m['mean_risk']:5.2f}")
