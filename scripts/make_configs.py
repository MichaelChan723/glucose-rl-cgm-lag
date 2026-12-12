"""Generate every experiment config from one place, so all conditions share the
same budget, PPO hyperparameters and evaluation protocol by construction.

    python scripts/make_configs.py

Writes configs/pilot/*.yaml and configs/main/*.yaml.
The ONLY things that differ between main-grid configs are `algo`, `frame_stack`,
`policy_kwargs` (network type) and `env.cgm_lag_minutes`.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

BASE = {
    "n_envs": 12,
    # 300k steps (~1,042 simulated days). Reduced budget chosen from the pilot
    # (learning plateaus by ~250k for both MLP and LSTM on seed 0); see README.
    "total_timesteps": 300_000,
    "env": {
        "patient_name": "adolescent#001",
        "sensor_name": "GuardianRT",
        "episode_hours": 24,
        "max_basal_mult": 5.0,
        "include_time": True,
        "bg_low_term": 40.0,
        "bg_high_term": 600.0,
        "termination_penalty": 0.0,
        "extra_noise_std_mgdl": 0.0,
        "cgm_lag_minutes": 0,
    },
    # Shared PPO hyperparameters (identical for all three policy types).
    "ppo": {
        "n_steps": 288,          # one simulated day per env per rollout -> 3,456 samples/update
        "batch_size": 576,
        "n_epochs": 10,
        "learning_rate": 3.0e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
    },
    "eval": {"seed": 100_000, "curve_days": 10, "final_days": 20, "every_steps": 25_000},
}

# Network sizes chosen so parameter counts are in the same ballpark; exact counts
# are printed at train time and logged in meta.json for the paper.
POLICIES = {
    "mlp": {"algo": "ppo", "frame_stack": 1,
            "policy_kwargs": {"net_arch": {"pi": [64, 64], "vf": [64, 64]}}},
    "stack": {"algo": "ppo", "frame_stack": 4,
              "policy_kwargs": {"net_arch": {"pi": [64, 64], "vf": [64, 64]}}},
    "lstm": {"algo": "recurrent_ppo", "frame_stack": 1,
             "policy_kwargs": {"lstm_hidden_size": 32, "n_lstm_layers": 1,
                               "enable_critic_lstm": True,
                               "net_arch": {"pi": [64], "vf": [64]}}},
}
LAGS = [0, 5, 10, 15]
NOTIME_LAGS = [0, 15, 30]


def write(path: Path, cfg: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def build(policy: str, lag: int, run_name: str) -> dict:
    import copy
    cfg = copy.deepcopy(BASE)
    cfg = {"run_name": run_name, **POLICIES[policy], **cfg}
    cfg["env"]["cgm_lag_minutes"] = lag
    return cfg


if __name__ == "__main__":
    for pol in POLICIES:
        for lag in LAGS:
            write(ROOT / "configs" / "main" / f"{pol}_lag{lag}.yaml", build(pol, lag, f"main_{pol}_lag{lag}"))
    # Follow-up ("notime"): the main grid showed every policy learned an open-loop
    # time-of-day schedule that ignores CGM (scripts/cgm_ablation.py), so lag could not
    # matter. Removing the sin/cos clock forces the policy to infer state from CGM and
    # its own action history; lag range extended to 30 min.
    for pol in POLICIES:
        for lag in NOTIME_LAGS:
            cfg = build(pol, lag, f"notime_{pol}_lag{lag}")
            cfg["env"]["include_time"] = False
            write(ROOT / "configs" / "notime" / f"{pol}_lag{lag}.yaml", cfg)
    # Pilot: shorter budget, used to check learning happens and pick total_timesteps.
    for pol in ["mlp", "lstm"]:
        cfg = build(pol, 0, f"pilot_{pol}_lag0")
        cfg["eval"]["curve_days"] = 5  # as actually run for the pilot
        write(ROOT / "configs" / "pilot" / f"{pol}_lag0.yaml", cfg)
    print("configs written")
