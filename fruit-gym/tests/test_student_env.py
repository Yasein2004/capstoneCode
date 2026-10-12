from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from student_rl import EnvConfig, make_env
from student_rl.env_factory import ENV_ID, RGBStateObservation


class _RawObservationEnv(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "tcp_pose": gym.spaces.Box(-np.inf, np.inf, (7,), np.float32),
                        "tcp_vel": gym.spaces.Box(-np.inf, np.inf, (6,), np.float32),
                        "gripper_pos": gym.spaces.Box(-1.0, 1.0, (1,), np.float32),
                        "gripper_vec": gym.spaces.Box(0.0, 1.0, (4,), np.float32),
                    }
                ),
                "images": gym.spaces.Dict(
                    {"wrist1": gym.spaces.Box(0, 255, (2, 3, 3), np.uint8)}
                ),
                "priv_state": gym.spaces.Dict(
                    {"hidden": gym.spaces.Box(-np.inf, np.inf, (1,), np.float32)}
                ),
            }
        )


def _raw_observation() -> dict:
    return {
        "images": {"wrist1": np.arange(18, dtype=np.uint8).reshape(2, 3, 3)},
        "state": {
            "tcp_pose": np.arange(0, 7, dtype=np.float32),
            "tcp_vel": np.arange(7, 13, dtype=np.float32),
            "gripper_pos": np.array([13], dtype=np.float32),
            "gripper_vec": np.arange(14, 18, dtype=np.float32),
        },
        "priv_state": {"hidden": np.array([999], dtype=np.float32)},
    }


def test_observation_adapter_uses_explicit_state_order_and_drops_privileged_data():
    env = RGBStateObservation(_RawObservationEnv(), camera="wrist1")

    observation = env.observation(_raw_observation())

    assert set(observation) == {"image", "state"}
    np.testing.assert_array_equal(observation["image"], _raw_observation()["images"]["wrist1"])
    np.testing.assert_array_equal(observation["state"], np.arange(18, dtype=np.float32))
    assert observation["image"].dtype == np.uint8
    assert observation["state"].dtype == np.float32
    assert env.observation_space.contains(observation)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", -1),
        ("episode_limit", 0),
        ("camera", ""),
        ("resolution", 0),
        ("randomize_domain", 1),
    ],
)
def test_env_config_rejects_invalid_values(field, value):
    values = {
        "seed": 17,
        "episode_limit": 1000,
        "camera": "wrist1",
        "resolution": 84,
        "randomize_domain": False,
    }
    values[field] = value

    with pytest.raises(ValueError):
        EnvConfig(**values)


def test_factory_builds_supported_hard_environment(monkeypatch):
    captured = {}

    class _FactoryEnv(_RawObservationEnv):
        def reset(self, *, seed=None, options=None):
            captured.setdefault("reset_seeds", []).append(seed)
            return _raw_observation(), {}

        def step(self, action):
            return _raw_observation(), 0.0, False, True, {}

    def fake_make(env_id, **kwargs):
        captured["env_id"] = env_id
        captured["kwargs"] = kwargs
        return _FactoryEnv()

    monkeypatch.setattr(gym, "make", fake_make)
    config = EnvConfig(
        seed=23,
        episode_limit=7,
        camera="wrist1",
        resolution=96,
        randomize_domain=True,
    )

    env = make_env(config)
    observation, _ = env.reset()
    env.reset(seed=31)

    assert captured["env_id"] == ENV_ID
    assert captured["kwargs"] == {
        "max_episode_steps": 7,
        "image_obs": True,
        "cameras": ["wrist1"],
        "width": 96,
        "height": 96,
        "ee_dof": 4,
        "reward_type": "dense",
        "randomize_domain": True,
        "include_privileged_obs": False,
        "gripper_pause": False,
        "discrete_gripper": True,
        "render_mode": "rgb_array",
    }
    assert captured["reset_seeds"] == [23, 31]
    assert env.action_space.shape == (5,)
    assert env.observation_space.contains(observation)
    assert isinstance(env, gym.wrappers.RecordEpisodeStatistics)


def test_real_factory_observation_and_time_limit():
    env = make_env(EnvConfig(seed=17, episode_limit=1, resolution=32))
    try:
        observation, _ = env.reset()
        assert env.unwrapped.spec.id == ENV_ID
        assert env.action_space.shape == (5,)
        assert observation["image"].shape == (32, 32, 3)
        assert observation["image"].dtype == np.uint8
        assert observation["state"].shape == (18,)
        assert observation["state"].dtype == np.float32
        assert env.observation_space.contains(observation)

        _, reward, terminated, truncated, info = env.step(np.zeros(5, dtype=np.float32))
        assert np.isfinite(reward)
        assert terminated or truncated
        assert "episode" in info
    finally:
        env.close()
