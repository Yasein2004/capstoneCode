"""Adapter between Fruit Gym observations and the DrM replay buffer / agent (no torch import).

Observation layout given to the agent and stored in replay:
- ``observation``: uint8 (3 * n_cams, H, W), cameras concatenated on the channel axis in
  ``cameras`` order (camera-major), each camera in CHW.
- ``observation_sensor``: float32 (18,), the arm state from ``env_factory.STATE_KEYS``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# dm_env is imported inside the *_spec methods: the evaluator plug-in only needs
# observation_to_arrays, and must not fail to import where dm_env is missing.


class TimeStep:
    """One environment transition in the form DrM's ReplayBufferStorage expects."""

    def __init__(self, observation, observation_sensor, reward, discount, step_type, action,
                 info=None, raw_reward=0.0, terminated=False, truncated=False):
        self.observation = observation
        self.observation_sensor = observation_sensor
        self.reward = reward            # scaled reward, the one stored in replay
        self.raw_reward = raw_reward    # environment reward (logs: task_reward of it, and the raw sum)
        self.discount = discount
        self.step_type = step_type
        self.action = action
        self.info = info or {}
        self.terminated = terminated
        self.truncated = truncated

    def first(self) -> bool:
        return self.step_type == "first"

    def last(self) -> bool:
        return self.step_type == "last"

    def __getitem__(self, key):
        if key == "observation":
            return self.observation
        if key == "observation_sensor":
            return self.observation_sensor
        if key == "action":
            return np.asarray(self.action, dtype=np.float32)
        if key == "reward":
            return np.full((1,), self.reward, dtype=np.float32)
        if key == "discount":
            return np.full((1,), self.discount, dtype=np.float32)
        raise KeyError(key)


def observation_to_arrays(observation: dict[str, Any], cameras) -> tuple[np.ndarray, np.ndarray]:
    """Convert {"images": {...}} (train_env) or {"image": ...} (make_env) to (pixels, state)."""
    if "images" in observation:
        images = [observation["images"][c] for c in cameras]
    else:
        if len(cameras) != 1:
            raise ValueError(f"observation has one image but {len(cameras)} cameras were requested")
        images = [observation["image"]]
    # The renders are negative-stride views and the transpose keeps a strided layout (np.concatenate
    # preserves it), so make one explicit C-contiguous copy.
    pixels = np.ascontiguousarray(
        np.concatenate([np.transpose(np.asarray(im, dtype=np.uint8), (2, 0, 1)) for im in images], axis=0)
    )
    state = np.asarray(observation["state"], dtype=np.float32).reshape(-1)
    return pixels, state


class FruitGymWrapper:
    """Wraps a Fruit Gym env (train_env.make_train_env or env_factory.make_env) for DrM."""

    def __init__(self, env, cameras, reward_scale: float = 1.0):
        self.env = env
        self.cameras = tuple(cameras)
        self.reward_scale = float(reward_scale)
        space = env.observation_space
        image_space = space["images"][self.cameras[0]] if "images" in space.spaces else space["image"]
        h, w, c = image_space.shape
        self._obs_shape = (c * len(self.cameras), h, w)
        self._state_dim = int(space["state"].shape[0])

    def reset(self, seed=None, options=None) -> TimeStep:
        observation, info = self.env.reset(seed=seed, **({} if options is None else {"options": options}))
        pixels, state = observation_to_arrays(observation, self.cameras)
        return TimeStep(pixels, state, 0.0, 1.0, "first",
                        np.zeros(self.env.action_space.shape, dtype=np.float32), info)

    def step(self, action) -> TimeStep:
        action = np.asarray(action, dtype=np.float32)
        observation, reward, terminated, truncated, info = self.env.step(action)
        pixels, state = observation_to_arrays(observation, self.cameras)
        reward = float(reward)
        return TimeStep(
            pixels, state,
            reward * self.reward_scale,
            0.0 if terminated else 1.0,   # truncation bootstraps, true termination does not
            "last" if (terminated or truncated) else "mid",
            action, info,
            raw_reward=reward, terminated=bool(terminated), truncated=bool(truncated),
        )

    def observation_spec(self):
        from dm_env import specs
        return specs.Array(self._obs_shape, np.uint8, "observation")

    def observation_sensor_spec(self):
        from dm_env import specs
        return specs.Array((self._state_dim,), np.float32, "observation_sensor")

    def action_spec(self):
        from dm_env import specs
        space = self.env.action_space
        return specs.BoundedArray(space.shape, np.float32, space.low, space.high, "action")

    def close(self) -> None:
        self.env.close()
