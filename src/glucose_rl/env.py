"""Gymnasium environment for basal-insulin control on the UVA/Padova T1D simulator.

Built directly on simglucose's simulator core (`simglucose.simulation.env.T1DSimEnv`)
rather than simglucose's own gym wrappers, because those (v0.2.11):
  * depend on the 2017 `gym` seeding API (broken on current gym), and
  * re-use the same random meal scenario on every reset, so an agent would be
    trained on one repeated day.

This class re-seeds patient initial state, meal scenario, sensor noise and start
time on *every* reset from a single numpy Generator, so runs are reproducible
from one integer seed and episodes are i.i.d. days.

Everything that is inherited (patient model, sensor noise model, pump model,
meal generator, risk index) is simglucose's work (Xie, 2018). The observation,
action scaling, reward and seeding logic below are ours.
"""
from __future__ import annotations

import warnings
from datetime import datetime
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # simglucose imports legacy gym / pkg_resources
    from simglucose.actuator.pump import InsulinPump
    from simglucose.analysis.risk import risk_index
    from simglucose.controller.base import Action
    from simglucose.patient.t1dpatient import T1DPatient
    from simglucose.sensor.cgm import CGMSensor
    from simglucose.simulation.env import T1DSimEnv as _CoreSimEnv
    from simglucose.simulation.scenario_gen import RandomScenario

CGM_MIN, CGM_MAX = 39.0, 600.0  # sensor clamp range (mg/dL), from simglucose params


class FastT1DPatient(T1DPatient):
    """Numerically identical to simglucose's T1DPatient, ~10x faster.

    simglucose passes patient parameters to the ODE right-hand side as a pandas
    Series; ~90% of runtime is pandas attribute lookup. We hand the solver a
    SimpleNamespace holding the same float values instead. The model equations are
    untouched (verified by tests/test_env_wrappers.py::test_fast_patient_matches_original).
    """

    def reset(self):
        super().reset()
        fast = SimpleNamespace(**{
            k: (float(v) if isinstance(v, (int, float, np.number)) else v)
            for k, v in self._params.items()
        })
        orig_set = self._odesolver.set_f_params

        def set_f_params(action, _params, last_qsto, last_food):
            return orig_set(action, fast, last_qsto, last_food)

        self._odesolver.set_f_params = set_f_params


def patient_basal(patient_name: str) -> float:
    """Steady-state basal insulin (U/min) for a virtual patient: u2ss * BW / 6000."""
    from simglucose.patient.t1dpatient import PATIENT_PARA_FILE

    params = pd.read_csv(PATIENT_PARA_FILE)
    row = params.loc[params.Name == patient_name].squeeze()
    return float(row.u2ss * row.BW / 6000.0)


def magni_risk(bg: float) -> float:
    """Kovatchev risk index (simglucose's risk_index; the name magni_risk is historical) of a single BG value (0 at ~112 mg/dL, ~100 at extremes)."""
    return float(risk_index([max(bg, 1.0)], 1)[2])


class T1DBasalEnv(gym.Env):
    """One episode = one simulated day of basal-only insulin control.

    Observation (float32 vector):
        [0] CGM reading, scaled to [0, 1] by (cgm - 39) / (600 - 39)
        [1] previous action, in [-1, 1]
        [2] sin(2*pi*hour/24), [3] cos(2*pi*hour/24)   (if include_time=True)

    Index 0 is the only component that CGMLagWrapper / ObsNoiseWrapper modify.

    Action: a in [-1, 1] mapped piecewise-linearly to basal in [0, max_basal_mult * patient_basal]
    U/min, with a = 0 giving the patient's steady-state basal (see action_to_basal).
    Meals are unannounced and no bolus is given (the agent must handle them via basal).

    Reward: 1 - risk(BG_true)/100, clipped to [0, 1]. It uses *true* blood glucose,
    not the CGM reading, so changing sensor lag/noise changes only what the agent
    sees, never what it is rewarded for. Being positive per step, early termination
    is implicitly penalised (lost future reward); an extra penalty is configurable.

    Termination: BG < bg_low_term or BG > bg_high_term. Truncation: after one day.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        patient_name: str = "adolescent#001",
        sensor_name: str = "GuardianRT",  # 5-min sample time, same noise model as Dexcom
        pump_name: str = "Insulet",
        episode_hours: float = 24.0,
        max_basal_mult: float = 5.0,
        include_time: bool = True,
        bg_low_term: float = 40.0,
        bg_high_term: float = 600.0,
        termination_penalty: float = 0.0,
        random_start_hour: bool = True,
        fast_patient: bool = True,
    ):
        super().__init__()
        self.fast_patient = fast_patient
        self.patient_name = patient_name
        self.sensor_name = sensor_name
        self.pump_name = pump_name
        self.include_time = include_time
        self.bg_low_term = bg_low_term
        self.bg_high_term = bg_high_term
        self.termination_penalty = termination_penalty
        self.random_start_hour = random_start_hour

        self.basal_ss = patient_basal(patient_name)
        self.max_basal = max_basal_mult * self.basal_ss

        probe = CGMSensor.withName(sensor_name, seed=0)
        self.sample_time = float(probe.sample_time)  # minutes per env step
        self.max_steps = int(round(episode_hours * 60 / self.sample_time))

        obs_dim = 4 if include_time else 2
        low = np.array([0.0, -1.0] + ([-1.0, -1.0] if include_time else []), dtype=np.float32)
        high = np.ones(obs_dim, dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        self._rng = np.random.default_rng()
        self._core: _CoreSimEnv | None = None
        self._t = 0
        self._prev_action = -1.0

    # ------------------------------------------------------------------ helpers
    def action_to_basal(self, a: float) -> float:
        """Piecewise-linear: -1 -> 0 (suspend), 0 -> patient steady-state basal, +1 -> max_basal.
        Centring on the steady-state basal means an untrained (zero-mean) policy starts
        from the clinically sensible open-loop dose rather than an arbitrary one."""
        a = float(np.clip(a, -1.0, 1.0))
        if a <= 0:
            return (a + 1.0) * self.basal_ss
        return self.basal_ss + a * (self.max_basal - self.basal_ss)

    def basal_to_action(self, basal: float) -> float:
        if basal <= self.basal_ss:
            a = basal / self.basal_ss - 1.0
        else:
            a = (basal - self.basal_ss) / (self.max_basal - self.basal_ss)
        return float(np.clip(a, -1.0, 1.0))

    def _obs(self, cgm: float) -> np.ndarray:
        x = [(cgm - CGM_MIN) / (CGM_MAX - CGM_MIN), self._prev_action]
        if self.include_time:
            hour = self._core.time.hour + self._core.time.minute / 60.0
            x += [np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0)]
        return np.asarray(x, dtype=np.float32)

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        s_patient, s_scen, s_sensor = (int(x) for x in self._rng.integers(0, 2**31 - 1, size=3))
        hour = int(self._rng.integers(0, 24)) if self.random_start_hour else 0
        start = datetime(2018, 1, 1, hour, 0, 0)

        patient_cls = FastT1DPatient if self.fast_patient else T1DPatient
        patient = patient_cls.withName(self.patient_name, random_init_bg=True, seed=s_patient)
        sensor = CGMSensor.withName(self.sensor_name, seed=s_sensor)
        pump = InsulinPump.withName(self.pump_name)
        scenario = RandomScenario(start_time=start, seed=s_scen)
        self._core = _CoreSimEnv(patient, sensor, pump, scenario)
        step = self._core.reset()

        self._t = 0
        self._prev_action = self.basal_to_action(self.basal_ss)
        bg = float(step.info["bg"])
        info = {"bg": bg, "cgm": float(step.observation.CGM), "time": self._core.time}
        return self._obs(step.observation.CGM), info

    def step(self, action):
        a = float(np.asarray(action).reshape(-1)[0])
        basal = self.action_to_basal(a)
        step = self._core.step(Action(basal=basal, bolus=0.0), reward_fun=lambda _h: 0.0)
        self._t += 1
        self._prev_action = float(np.clip(a, -1.0, 1.0))

        bg = float(step.info["bg"])
        cgm = float(step.observation.CGM)
        reward = float(np.clip(1.0 - magni_risk(bg) / 100.0, 0.0, 1.0))
        terminated = bool(bg < self.bg_low_term or bg > self.bg_high_term)
        if terminated:
            reward -= self.termination_penalty
        truncated = bool(self._t >= self.max_steps and not terminated)
        info = {
            "bg": bg,
            "cgm": cgm,
            "basal": basal,
            "meal": float(step.info["meal"]),
            "lbgi": float(step.info["lbgi"]),
            "hbgi": float(step.info["hbgi"]),
            "risk": float(step.info["risk"]),
            "time": self._core.time,
        }
        return self._obs(cgm), reward, terminated, truncated, info
