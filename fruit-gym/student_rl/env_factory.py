"""Stable Gymnasium environment interface for student-owned algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Mapping

import gymnasium as gym
import numpy as np
import sys


sys.path.append(r"C:\Users\ACER\Desktop\f_2\fruit-gym")


##import fruit_gym

import fruit_gym  # noqa: F401  # Registers the Fruit Gym environments.


ENV_ID = "PickMultiStrawbHardEnv-v1"
STATE_KEYS = ("tcp_pose", "tcp_vel", "gripper_pos", "gripper_vec")
STATE_SIZE = 18


@dataclass(frozen=True, slots=True)
class EnvConfig:
    """Configuration for the supported single-environment student interface."""

    seed: int = 17
    episode_limit: int = 1000
    camera: str = "wrist1"
    resolution: int = 84
    randomize_domain: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if (
            isinstance(self.episode_limit, bool)
            or not isinstance(self.episode_limit, Integral)
            or self.episode_limit <= 0
        ):
            raise ValueError("episode_limit must be a positive integer")
        if not isinstance(self.camera, str) or not self.camera.strip():
            raise ValueError("camera must be a non-empty string")
        if (
            isinstance(self.resolution, bool)
            or not isinstance(self.resolution, Integral)
            or self.resolution <= 0
        ):
            raise ValueError("resolution must be a positive integer")
        if not isinstance(self.randomize_domain, bool):
            raise ValueError("randomize_domain must be a boolean")


class RGBStateObservation(gym.ObservationWrapper):
    """Expose one RGB image and a fixed-order 18-element state vector."""

    def __init__(self, env: gym.Env, camera: str):
        super().__init__(env)
        self.camera = camera

        image_space = env.observation_space["images"][camera]
        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(
                    low=0,
                    high=255,
                    shape=image_space.shape,
                    dtype=np.uint8,
                ),
                "state": gym.spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(STATE_SIZE,),
                    dtype=np.float32,
                ),
            }
        )

    def observation(self, observation: Mapping[str, Any]) -> dict[str, np.ndarray]:
        image = np.asarray(observation["images"][self.camera], dtype=np.uint8)
        state_parts = observation["state"]
        state = np.concatenate(
            [np.asarray(state_parts[key], dtype=np.float32).reshape(-1) for key in STATE_KEYS]
        ).astype(np.float32, copy=False)

        if image.shape != self.observation_space["image"].shape:
            raise ValueError(
                f"camera {self.camera!r} returned image shape {image.shape}; "
                f"expected {self.observation_space['image'].shape}"
            )
        if state.shape != (STATE_SIZE,):
            raise ValueError(f"student state has shape {state.shape}; expected ({STATE_SIZE},)")

        return {"image": image, "state": state}


class _InitialSeed(gym.Wrapper):
    """Apply the configured seed to the first reset unless the caller overrides it."""

    def __init__(self, env: gym.Env, seed: int):
        super().__init__(env)
        self._initial_seed = int(seed)
        self._has_reset = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if not self._has_reset and seed is None:
            seed = self._initial_seed
        self._has_reset = True
        return self.env.reset(seed=seed, options=options)


def make_env(config: EnvConfig | None = None) -> gym.Env:
    """Create the supported single Hard-v1 environment for student algorithms."""

    config = EnvConfig() if config is None else config
    if not isinstance(config, EnvConfig):
        raise TypeError("config must be an EnvConfig instance or None")

    env = gym.make(
        ENV_ID,
        max_episode_steps=int(config.episode_limit),
        image_obs=True,
        cameras=[config.camera],
        width=int(config.resolution),
        height=int(config.resolution),
        ee_dof=4,
        reward_type="dense",
        randomize_domain=config.randomize_domain,
        include_privileged_obs=False,
        gripper_pause=False,
        discrete_gripper=True,
        render_mode="rgb_array",
    )
    env = RGBStateObservation(env, camera=config.camera)
    env = _InitialSeed(env, seed=int(config.seed))
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env.action_space.seed(int(config.seed))
    return env
