"""Does ONE constant basal policy work across patients, or is feedback needed?

The single-patient study found that a constant basal rate beats every trained policy, so
the task never required glucose feedback. The paper recommends randomising the patient per
episode to force feedback. This script tests that recommendation directly.

The action a in [-1, 1] is normalised per patient (a = 0 is that patient's own steady-state
basal), so one constant action already adapts to body weight. The question is therefore
whether a single constant *action* remains safe for all ten virtual adolescents.

Protocol matches scripts/fixed_basal_baseline.py: actions are SELECTED on 20 training-style
days (seeds 0..19) and REPORTED on the 20 held-out days (seeds 100000..100019).

    python scripts/multipatient_basal.py --procs 6
Writes results/processed/multipatient_basal_select.csv and multipatient_basal_test.csv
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
PATIENTS = [f"adolescent#{i:03d}" for i in range(1, 11)]
SELECT_SEEDS = list(range(0, 20))
TEST_SEEDS = list(range(CFG["eval"]["seed"], CFG["eval"]["seed"] + CFG["eval"]["final_days"]))


def score(patient: str, a: float, seeds: list[int]) -> dict:
    from glucose_rl.env import T1DBasalEnv
    from glucose_rl.metrics import glycaemic_metrics

    env_cfg = {k: v for k, v in CFG["env"].items()
               if k not in ("cgm_lag_minutes", "extra_noise_std_mgdl")}
    env_cfg["patient_name"] = patient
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
    patient, a, split = args
    seeds = SELECT_SEEDS if split == "select" else TEST_SEEDS
    return {"patient": patient, "action": a, "split": split, **score(patient, a, seeds)}


def write_table() -> Path:
    """Build the paper table from multipatient_basal_test.csv (written by the sweep)."""
    proc = ROOT / "results" / "processed"
    t = pd.read_csv(proc / "multipatient_basal_test.csv")
    safe = t[t.is_per_patient_safe].set_index("patient")
    sh = t[t.is_shared].set_index("patient")
    a_sh = sh.action.iloc[0]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Own safe rate} & "
             rf"\multicolumn{{2}}{{c}}{{Shared $a{{=}}{a_sh:g}$}} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Adolescent & U/h & TIR & TIR & TBR$_{<70}$ \\", r"\midrule"]
    for p in PATIENTS:
        lines.append(f"\\#{p.split('#')[1]} & {safe.basal_U_per_h[p]:.2f} & "
                     f"{safe.tir_70_180[p]:.1f} & {sh.tir_70_180[p]:.1f} & {sh.tbr_70[p]:.1f} \\\\")
    lines += [r"\midrule",
              f"Mean & & {safe.tir_70_180.mean():.1f} & {sh.tir_70_180.mean():.1f} & "
              f"{sh.tbr_70.mean():.1f} \\\\",
              f"Worst & & {safe.tir_70_180.min():.1f} & {sh.tir_70_180.min():.1f} & "
              f"{sh.tbr_70.max():.1f} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    dest = proc / "table_multipatient.tex"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {dest}")
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--n", type=int, default=41, help="grid points over [-1, 1]")
    args = ap.parse_args()
    grid = [float(a) for a in np.round(np.linspace(-1, 1, args.n), 4)]
    out = ROOT / "results" / "processed"
    out.mkdir(parents=True, exist_ok=True)

    # Phase 1: full sweep on the selection days.
    with Pool(args.procs) as pool:
        sel = pd.DataFrame(pool.map(
            job, [(p, a, "select") for p in PATIENTS for a in grid], chunksize=1))
    sel.to_csv(out / "multipatient_basal_select.csv", index=False)

    # Three choices, all made on the selection days only.
    # (1) one shared action, maximising the worst patient's TIR;
    # (2) each patient's best action by TIR;
    # (3) each patient's best action among those that never end a day early
    #     (BG < 40 or > 600), since (2) can pick rates that truncate the day.
    per_patient = {p: float(g.loc[g.tir_70_180.idxmax(), "action"]) for p, g in sel.groupby("patient")}
    worst = sel.groupby("action").tir_70_180.min()
    shared = float(worst.idxmax())
    safe = sel[sel.terminated_early == 0]
    per_patient_safe = {p: float(g.loc[g.tir_70_180.idxmax(), "action"])
                        for p, g in safe.groupby("patient")}
    n_safe_all = int((safe.groupby("action").patient.nunique() == len(PATIENTS)).sum())
    print(f"actions with no early termination for all {len(PATIENTS)} patients: "
          f"{n_safe_all} of {len(grid)}")
    print(f"shared action chosen on selection days: a={shared} "
          f"(worst-patient TIR {worst.max():.1f}%)")
    print("per-patient best actions:", per_patient)
    print("per-patient best SAFE actions:", per_patient_safe)

    # Phase 2: report all three choices on the held-out days.
    todo = ({(p, shared) for p in PATIENTS}
            | {(p, per_patient[p]) for p in PATIENTS}
            | {(p, per_patient_safe[p]) for p in PATIENTS})
    with Pool(args.procs) as pool:
        test = pd.DataFrame(pool.map(job, [(p, a, "test") for p, a in sorted(todo)], chunksize=1))
    test["is_shared"] = test.action == shared
    test["is_per_patient"] = [a == per_patient[p] for p, a in zip(test.patient, test.action)]
    test["is_per_patient_safe"] = [a == per_patient_safe[p] for p, a in zip(test.patient, test.action)]
    test.to_csv(out / "multipatient_basal_test.csv", index=False)

    cols = ["patient", "action", "basal_U_per_h", "tir_70_180", "tbr_70", "tbr_54",
            "tar_180", "terminated_early"]
    sh = test[test.is_shared].sort_values("patient")
    pp = test[test.is_per_patient].sort_values("patient")
    print(f"\n=== single shared action a={shared} on the held-out days ===")
    print(sh[cols].round(2).to_string(index=False))
    print(f"mean TIR {sh.tir_70_180.mean():.1f}%, worst {sh.tir_70_180.min():.1f}%, "
          f"max TBR<70 {sh.tbr_70.max():.1f}%, patients below 70% TIR: "
          f"{int((sh.tir_70_180 < 70).sum())}/10")
    print("\n=== each patient's own best constant action (by TIR) ===")
    print(pp[cols].round(2).to_string(index=False))
    print(f"mean TIR {pp.tir_70_180.mean():.1f}%, worst {pp.tir_70_180.min():.1f}%, "
          f"max TBR<70 {pp.tbr_70.max():.1f}%, days ended early for "
          f"{int((pp.terminated_early > 0).sum())}/10 patients")
    ps = test[test.is_per_patient_safe].sort_values("patient")
    print("\n=== each patient's own best SAFE constant action (fair upper bound) ===")
    print(ps[cols].round(2).to_string(index=False))
    print(f"mean TIR {ps.tir_70_180.mean():.1f}%, worst {ps.tir_70_180.min():.1f}%, "
          f"max TBR<70 {ps.tbr_70.max():.1f}%")
