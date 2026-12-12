"""Run the main grid (configs/main/*.yaml x seeds) with N jobs in parallel.

Resumable: a (config, seed) whose final_eval_days.csv already exists is skipped,
so you can stop and relaunch at any time.
Longest jobs (RecurrentPPO) are scheduled first to balance the workers.

    python scripts/run_grid.py --jobs 6 --seeds 0 1 2 3 4
Per-run stdout goes to results/logs/<run_name>_seed<k>.log.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def job(cfg_path: Path, seed: int) -> tuple[str, int, float]:
    name = yaml.safe_load(open(cfg_path))["run_name"]
    log = ROOT / "results" / "logs" / f"{name}_seed{seed}.log"
    t0 = time.time()
    # One process per run (DummyVecEnv) and single-threaded BLAS: the first launch with
    # 3 x 12 SubprocVecEnv workers (each loading its own torch) exhausted 16 GB RAM.
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable, "-u", "-W", "ignore", str(ROOT / "scripts" / "train.py"),
                              "--config", str(cfg_path), "--seed", str(seed), "--vec", "dummy"],
                             stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    return f"{name}/seed{seed}", rc, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--glob", default="*.yaml")
    ap.add_argument("--config-dir", default="main", help="subfolder of configs/ (main, notime)")
    args = ap.parse_args()
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)

    todo = []
    for cfg_path in sorted((ROOT / "configs" / args.config_dir).glob(args.glob)):
        cfg = yaml.safe_load(open(cfg_path))
        for s in args.seeds:
            if (ROOT / "results" / "raw" / cfg["run_name"] / f"seed{s}" / "final_eval_days.csv").exists():
                continue
            todo.append((cfg["algo"] != "recurrent_ppo", s, cfg_path))  # LSTM first, then by seed
    todo.sort()
    print(f"{len(todo)} runs to do, {args.jobs} in parallel", flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        futs = [pool.submit(job, p, s) for _, s, p in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            name, rc, secs = fut.result()
            print(f"[{i}/{len(todo)}] {name} rc={rc} {secs/60:.1f} min  ({time.strftime('%H:%M')})", flush=True)


if __name__ == "__main__":
    main()
