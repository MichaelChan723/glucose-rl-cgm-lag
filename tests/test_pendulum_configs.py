"""The recorded Pendulum configs must match what scripts/repro_pendulum_novel.py runs."""
import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["full_ppo", "novel_ppo", "novel_lstm"])
def test_config_matches_script(name):
    spec = importlib.util.spec_from_file_location("repro", ROOT / "scripts" / "repro_pendulum_novel.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cfg = yaml.safe_load((ROOT / "configs" / "pendulum" / f"{name}.yaml").read_text(encoding="utf-8"))
    c = m.CONDITIONS[name]
    hp = {k: v for k, v in c["hp"].items()}
    if "policy_kwargs" in hp:
        hp["policy_kwargs"] = dict(hp["policy_kwargs"], activation_fn=hp["policy_kwargs"]["activation_fn"].__name__)
    assert cfg["hyperparams"] == hp
    assert (cfg["algo"], cfg["policy"], cfg["mask_velocity"], cfg["normalize"], cfg["total_timesteps"]) == (
        c["algo"].__name__, c["policy"], c["mask"], c["normalize"], m.TOTAL)
