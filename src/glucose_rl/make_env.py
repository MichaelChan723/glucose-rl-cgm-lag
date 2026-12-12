"""Build environments (single and vectorised) from a config dict."""
from __future__ import annotations

from typing import Any, Callable

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack, VecEnv

from .env import T1DBasalEnv
from .wrappers import CGMLagWrapper, ObsNoiseWrapper


def make_single_env(env_cfg: dict[str, Any], monitor_path: str | None = None) -> gym.Env:
    cfg = dict(env_cfg)
    lag = cfg.pop("cgm_lag_minutes", 0)
    noise = cfg.pop("extra_noise_std_mgdl", 0.0)
    env: gym.Env = T1DBasalEnv(**cfg)
    if noise > 0:
        env = ObsNoiseWrapper(env, noise)
    if lag > 0:
        env = CGMLagWrapper(env, lag)
    env = Monitor(env, monitor_path, info_keywords=())
    return env


def make_vec_env(env_cfg: dict[str, Any], n_envs: int, seed: int, frame_stack: int = 1,
                 subproc: bool = True, monitor_dir: str | None = None) -> VecEnv:
    def thunk(rank: int) -> Callable[[], gym.Env]:
        def _f():
            path = f"{monitor_dir}/env{rank}" if monitor_dir else None
            return make_single_env(env_cfg, path)
        return _f

    fns = [thunk(i) for i in range(n_envs)]
    venv: VecEnv = SubprocVecEnv(fns) if (subproc and n_envs > 1) else DummyVecEnv(fns)
    venv.seed(seed)
    if frame_stack > 1:
        venv = VecFrameStack(venv, n_stack=frame_stack)
    return venv
