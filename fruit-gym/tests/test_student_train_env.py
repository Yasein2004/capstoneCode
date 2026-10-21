"""Tests for the training-side two-camera factory and the DrM adapter (no MuJoCo needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from student_rl import EnvConfig, make_env
from student_rl.drm_adapter import FruitGymWrapper, observation_to_arrays
from student_rl.train_env import TrainEnvConfig, make_train_env

H, W = 4, 5


def _state_space():
    return gym.spaces.Dict(
        {
            "tcp_pose": gym.spaces.Box(-np.inf, np.inf, (7,), np.float32),
            "tcp_vel": gym.spaces.Box(-np.inf, np.inf, (6,), np.float32),
            "gripper_pos": gym.spaces.Box(-1.0, 1.0, (1,), np.float32),
            "gripper_vec": gym.spaces.Box(0.0, 1.0, (4,), np.float32),
        }
    )


def _raw_obs(fill1=10, fill2=200):
    # negative-stride views, like gymnasium's renderer returns (rgb_img[::-1, :])
    img1 = np.full((H, W, 3), fill1, np.uint8)[::-1]
    img2 = np.full((H, W, 3), fill2, np.uint8)[::-1]
    img2[0, 0, 0] = 7  # marks orientation
    return {
        "images": {"wrist1": img1, "wrist2": img2},
        "state": {
            "tcp_pose": np.arange(0, 7, dtype=np.float32),
            "tcp_vel": np.arange(7, 13, dtype=np.float32),
            "gripper_pos": np.array([13], dtype=np.float32),
            "gripper_vec": np.arange(14, 18, dtype=np.float32),
        },
    }


class _TwoCamEnv(gym.Env):
    def __init__(self, outcomes=None):
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(
            {
                "state": _state_space(),
                "images": gym.spaces.Dict(
                    {c: gym.spaces.Box(0, 255, (H, W, 3), np.uint8) for c in ("wrist1", "wrist2")}
                ),
            }
        )
        self.outcomes = list(outcomes or [])
        self.reset_seeds = []

    def reset(self, *, seed=None, options=None):
        self.reset_seeds.append(seed)
        return _raw_obs(), {}

    def step(self, action):
        reward, terminated, truncated = self.outcomes.pop(0) if self.outcomes else (-1.0, False, False)
        return _raw_obs(), reward, terminated, truncated, {"r_red": -0.5, "success": terminated}


def _capture_make(monkeypatch, env_factory=_TwoCamEnv):
    captured = []

    def fake_make(env_id, **kwargs):
        captured.append((env_id, kwargs))
        return env_factory()

    monkeypatch.setattr(gym, "make", fake_make)
    return captured


def test_train_env_config_validation():
    with pytest.raises(ValueError):
        TrainEnvConfig(cameras=("wrist3",))
    with pytest.raises(ValueError):
        TrainEnvConfig(cameras=("wrist1", "wrist1"))
    with pytest.raises(ValueError):
        TrainEnvConfig(cameras=())
    with pytest.raises(ValueError):
        TrainEnvConfig(reward_mode="sparse")
    assert TrainEnvConfig(cameras=["wrist2"]).cameras == ("wrist2",)


def test_train_env_kwargs_match_the_student_factory_except_documented_fields(monkeypatch):
    captured = _capture_make(monkeypatch)
    make_env(EnvConfig(seed=3, episode_limit=50, camera="wrist1", resolution=84, randomize_domain=True))
    cfg = TrainEnvConfig(seed=3, episode_limit=50, cameras=("wrist1", "wrist2"), resolution=84,
                         randomize_domain=True, reward_mode="potential")
    make_train_env(cfg)
    (id1, official), (id2, train) = captured
    assert id1 == id2
    assert train == cfg.env_kwargs()
    extra = {"cameras", "use_potential_rewards", "physics_dt"}
    assert {k: v for k, v in train.items() if k not in extra} == {k: v for k, v in official.items() if k != "cameras"}
    assert train["cameras"] == ["wrist1", "wrist2"]
    assert train["use_potential_rewards"] is True
    assert TrainEnvConfig(reward_mode="dense").env_kwargs()["use_potential_rewards"] is False


def test_multicam_observation_keeps_camera_names_and_state_order(monkeypatch):
    _capture_make(monkeypatch)
    env = make_train_env(TrainEnvConfig(seed=5, cameras=("wrist1", "wrist2")))
    obs, _ = env.reset()
    assert set(obs) == {"images", "state"}
    assert set(obs["images"]) == {"wrist1", "wrist2"}
    np.testing.assert_array_equal(obs["state"], np.arange(18, dtype=np.float32))
    assert obs["images"]["wrist1"].flags["C_CONTIGUOUS"]
    assert env.observation_space.contains(obs)
    assert env.unwrapped.reset_seeds == [5]  # first reset uses the config seed


def test_adapter_concatenates_cameras_in_order_and_keeps_state(monkeypatch):
    _capture_make(monkeypatch)
    wrapper = FruitGymWrapper(make_train_env(TrainEnvConfig(cameras=("wrist1", "wrist2"))), ("wrist1", "wrist2"))
    ts = wrapper.reset(seed=11)
    assert ts.first()
    assert ts.observation.shape == (6, H, W) and ts.observation.dtype == np.uint8
    assert ts.observation.flags["C_CONTIGUOUS"]
    assert np.all(ts.observation[0:3] == 10)
    assert ts.observation[3, 0, 0] == 7 and np.all(ts.observation[4:6] == 200)  # no flip, wrist2 second
    np.testing.assert_array_equal(ts["observation_sensor"], np.arange(18, dtype=np.float32))
    assert wrapper.observation_spec().shape == (6, H, W)
    assert wrapper.observation_sensor_spec().shape == (18,)
    # swapping the camera order swaps the channel blocks
    wrapped = {"images": _raw_obs()["images"], "state": np.arange(18, dtype=np.float32)}
    swapped, _ = observation_to_arrays(wrapped, ("wrist2", "wrist1"))
    np.testing.assert_array_equal(swapped[3:6], ts.observation[0:3])


def test_adapter_reward_scale_and_discount_semantics(monkeypatch):
    outcomes = [(-2.0, False, False), (5.0, True, False), (-1.0, False, True)]
    _capture_make(monkeypatch, lambda: _TwoCamEnv(outcomes))
    wrapper = FruitGymWrapper(make_train_env(TrainEnvConfig()), ("wrist1", "wrist2"), reward_scale=0.1)
    wrapper.reset()
    a = np.zeros(5, np.float32)
    mid = wrapper.step(a)
    assert mid.step_type == "mid" and mid.discount == 1.0
    assert mid.raw_reward == -2.0 and mid["reward"][0] == pytest.approx(-0.2)
    term = wrapper.step(a)
    assert term.last() and term.terminated and term.discount == 0.0  # no bootstrap after success
    trunc = wrapper.step(a)
    assert trunc.last() and trunc.truncated and trunc.discount == 1.0  # time limit bootstraps
    assert trunc.info["r_red"] == -0.5


def test_single_camera_make_env_observation_is_supported():
    obs = {"image": np.zeros((H, W, 3), np.uint8)[::-1], "state": np.zeros(18, np.float32)}
    pixels, state = observation_to_arrays(obs, ("wrist1",))
    assert pixels.shape == (3, H, W) and pixels.flags["C_CONTIGUOUS"] and state.dtype == np.float32
    with pytest.raises(ValueError):
        observation_to_arrays(obs, ("wrist1", "wrist2"))


def test_replay_round_trip_returns_sensor_tuple(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("dm_env")
    from dm_env import specs

    drm = Path(__file__).resolve().parents[2] / "DrM"
    monkeypatch.syspath_prepend(str(drm))
    from replay_buffer import ReplayBuffer, ReplayBufferStorage

    class _Counting(_TwoCamEnv):
        """Pixels and state encode the step index, so the sampled offsets can be checked."""

        def __init__(self):
            super().__init__()
            self.t = 0

        def _obs(self):
            o = _raw_obs(fill1=self.t, fill2=100 + self.t)
            o["state"]["tcp_pose"] = np.full(7, self.t, np.float32)
            return o

        def reset(self, *, seed=None, options=None):
            self.t = 0
            return self._obs(), {}

        def step(self, action):
            self.t += 1
            return self._obs(), float(self.t), False, self.t == 10, {}

    _capture_make(monkeypatch, _Counting)
    wrapper = FruitGymWrapper(make_train_env(TrainEnvConfig()), ("wrist1", "wrist2"))
    data_specs = (wrapper.observation_spec(), wrapper.observation_sensor_spec(), wrapper.action_spec(),
                  specs.Array((1,), np.float32, "reward"), specs.Array((1,), np.float32, "discount"))
    storage = ReplayBufferStorage(data_specs, tmp_path)
    for _ in range(2):
        ts = wrapper.reset()
        storage.add(ts)
        while not ts.last():
            ts = wrapper.step(np.zeros(5, np.float32))
            storage.add(ts)
    assert len(storage) == 20 and len(list(tmp_path.glob("*.npz"))) == 2

    buffer = ReplayBuffer(tmp_path, 1000, 1, 3, 0.99, fetch_every=1, save_snapshot=True)
    for _ in range(20):
        obs, action, reward, discount, next_obs, sensor, next_sensor = buffer._sample()
        assert obs.shape == (6, H, W) and next_obs.shape == (6, H, W)
        assert sensor.shape == (18,) and sensor.dtype == np.float32 and action.shape == (5,)
        t = int(obs[0, 0, 0])
        assert int(next_obs[0, 0, 0]) == t + 3          # n-step = 3
        assert int(obs[3, 0, 1]) == 100 + t            # wrist2 block belongs to the same step
        assert sensor[0] == t and next_sensor[0] == t + 3
        assert reward[0] == pytest.approx((t + 1) + 0.99 * (t + 2) + 0.99 ** 2 * (t + 3))
