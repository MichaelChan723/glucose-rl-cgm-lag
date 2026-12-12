import gymnasium as gym
import numpy as np
import pytest

from glucose_rl.env import T1DBasalEnv
from glucose_rl.wrappers import CGMLagWrapper, ObsNoiseWrapper


class CounterEnv(gym.Env):
    """Toy env whose obs[0] is the step counter, to test lag exactly."""

    sample_time = 5.0
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return np.array([0.0, 9.0], dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        return np.array([float(self.t), 9.0], dtype=np.float32), 0.0, False, False, {}


@pytest.mark.parametrize("lag_min,lag_steps", [(0, 0), (5, 1), (10, 2), (15, 3)])
def test_lag_wrapper_delays_only_cgm(lag_min, lag_steps):
    env = CGMLagWrapper(CounterEnv(), lag_min)
    obs, _ = env.reset()
    assert obs[0] == 0.0
    for t in range(1, 10):
        obs, *_ = env.step(np.zeros(1))
        assert obs[0] == max(0, t - lag_steps)
        assert obs[1] == 9.0  # other channels untouched


def test_lag_must_match_sample_time():
    with pytest.raises(ValueError):
        CGMLagWrapper(CounterEnv(), 7)


def test_env_reset_is_reproducible_and_days_differ():
    env = T1DBasalEnv()
    o1, i1 = env.reset(seed=123)
    traj1 = [env.step(np.array([0.0]))[4]["bg"] for _ in range(50)]
    o2, i2 = env.reset(seed=123)
    traj2 = [env.step(np.array([0.0]))[4]["bg"] for _ in range(50)]
    np.testing.assert_allclose(traj1, traj2)
    env.reset(seed=124)
    traj3 = [env.step(np.array([0.0]))[4]["bg"] for _ in range(50)]
    assert not np.allclose(traj1, traj3)


def test_consecutive_unseeded_resets_give_new_days():
    env = T1DBasalEnv()
    env.reset(seed=1)
    a = [env.step(np.array([0.0]))[4]["bg"] for _ in range(50)]
    env.reset()
    b = [env.step(np.array([0.0]))[4]["bg"] for _ in range(50)]
    assert not np.allclose(a, b)


def test_reward_uses_true_bg_not_cgm():
    base = T1DBasalEnv()
    noisy = ObsNoiseWrapper(T1DBasalEnv(), std_mgdl=50.0)
    base.reset(seed=7)
    noisy.reset(seed=7)
    for _ in range(30):
        _, r1, *_ = base.step(np.array([0.0]))
        _, r2, *_ = noisy.step(np.array([0.0]))
        assert r1 == pytest.approx(r2)


def test_fast_patient_matches_original():
    fast, slow = T1DBasalEnv(fast_patient=True), T1DBasalEnv(fast_patient=False)
    fast.reset(seed=42)
    slow.reset(seed=42)
    rng = np.random.default_rng(0)
    for _ in range(60):  # 5 h, includes at least one meal for most seeds
        a = np.array([rng.uniform(-1, 1)])
        _, rf, *_, inf = fast.step(a)
        _, rs, *_, ins = slow.step(a)
        assert inf["bg"] == ins["bg"] and inf["cgm"] == ins["cgm"] and rf == rs


def test_action_mapping_endpoints():
    env = T1DBasalEnv()
    assert env.action_to_basal(-1) == 0.0
    assert env.action_to_basal(1) == pytest.approx(env.max_basal)
    assert env.action_to_basal(0.0) == pytest.approx(env.basal_ss)
    for a in [-1.0, -0.4, 0.0, 0.3, 1.0]:
        assert env.basal_to_action(env.action_to_basal(a)) == pytest.approx(a)
