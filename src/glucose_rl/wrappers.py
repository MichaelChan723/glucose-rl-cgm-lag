"""Observation wrappers that degrade the CGM channel (our contribution).

Both act only on observation index 0 (scaled CGM). The reward is computed from
true BG inside T1DBasalEnv, so these wrappers change what the agent *sees*,
never what it is rewarded for.

Note: simglucose's CGM already measures subcutaneous glucose (Gsub), so a
physiological plasma-to-interstitial delay is part of the patient model. The
lag added here represents additional sensor/processing/transmission delay on top
of it, and is described that way in the paper.
"""
from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np


class CGMLagWrapper(gym.ObservationWrapper):
    """Delays the CGM reading by `lag_minutes` (rounded to whole env steps).

    At reset the buffer is filled with the first reading, i.e. the agent sees a
    flat history until real lagged readings become available.
    """

    def __init__(self, env: gym.Env, lag_minutes: float, cgm_index: int = 0):
        super().__init__(env)
        sample_time = env.unwrapped.sample_time
        self.lag_steps = int(round(lag_minutes / sample_time))
        if abs(self.lag_steps * sample_time - lag_minutes) > 1e-6:
            raise ValueError(
                f"lag_minutes={lag_minutes} is not a multiple of the sensor sample time ({sample_time} min)"
            )
        self.cgm_index = cgm_index
        self._buf: deque[float] = deque(maxlen=self.lag_steps + 1)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._buf.clear()
        for _ in range(self.lag_steps + 1):
            self._buf.append(float(obs[self.cgm_index]))
        return self.observation(obs, push=False), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._buf.append(float(obs[self.cgm_index]))
        return self.observation(obs, push=False), reward, terminated, truncated, info

    def observation(self, obs, push: bool = False):
        out = np.array(obs, dtype=np.float32, copy=True)
        out[self.cgm_index] = self._buf[0]  # oldest = reading from lag_steps ago
        return out


class ObsNoiseWrapper(gym.ObservationWrapper):
    """Adds extra i.i.d. Gaussian noise (in mg/dL) to the CGM channel, on top of
    simglucose's own Johnson-distributed sensor noise. Seeded via reset(seed=...)."""

    def __init__(self, env: gym.Env, std_mgdl: float, cgm_index: int = 0,
                 cgm_range: tuple[float, float] = (39.0, 600.0)):
        super().__init__(env)
        self.std_scaled = std_mgdl / (cgm_range[1] - cgm_range[0])
        self.cgm_index = cgm_index
        self._rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed + 10_007)
        obs, info = self.env.reset(seed=seed, options=options)
        return self.observation(obs), info

    def observation(self, obs):
        out = np.array(obs, dtype=np.float32, copy=True)
        if self.std_scaled > 0:
            out[self.cgm_index] = np.clip(out[self.cgm_index] + self._rng.normal(0, self.std_scaled), 0.0, 1.0)
        return out
