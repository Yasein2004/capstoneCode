#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Single-environment SAC reference for Fruit Gym RGB-plus-state observations.

This documentation listing adapts the single-file implementation style and the
continuous-action SAC update equations from CleanRL's
``sac_continuous_action.py`` at commit
``1ed80620842b4cdeb1edc07e12825dff18091da9``.  It targets Fruit Gym commit
``753725183a125907c004071774b896ff397cd8a1``.

Reference source:
https://github.com/vwxyzjn/cleanrl/blob/1ed80620842b4cdeb1edc07e12825dff18091da9/cleanrl/sac_continuous_action.py

The replay buffer is intentionally not saved in checkpoints.  A checkpoint
contains policy and optimizer state, but it cannot resume the exact replay
distribution of an interrupted training run.

This file is a documentation asset, not an installed Fruit Gym module. Copy it
to ``student_rl/algorithms/`` before using it as an evaluator plug-in.

MIT License

Copyright (c) 2019 Shengyi Huang and the CleanRL contributors
Copyright (c) 2026 Fruit Gym student-guide contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import random
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal

from student_rl import EnvConfig, make_env


FRUIT_GYM_COMMIT = "753725183a125907c004071774b896ff397cd8a1"
CLEANRL_COMMIT = "1ed80620842b4cdeb1edc07e12825dff18091da9"
CHECKPOINT_FORMAT = 1
EXPECTED_STATE_SIZE = 18
EXPECTED_ACTION_SIZE = 5


@dataclass(frozen=True, slots=True)
class SpaceSpec:
    """Validated dimensions and bounds of the student environment interface."""

    image_shape: tuple[int, int, int]
    state_size: int
    action_size: int
    action_low: np.ndarray
    action_high: np.ndarray


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Hyperparameters and local-environment settings for one SAC run."""

    seed: int = 17
    total_timesteps: int = 1_000_000
    episode_limit: int = 1_000
    camera: str = "wrist1"
    resolution: int = 84
    randomize_domain: bool = False
    device: str = "cpu"
    torch_deterministic: bool = True
    replay_size: int = 20_000
    batch_size: int = 256
    learning_starts: int = 5_000
    gamma: float = 0.99
    tau: float = 0.005
    policy_lr: float = 3e-4
    q_lr: float = 1e-3
    alpha_lr: float = 1e-3
    policy_frequency: int = 2
    target_network_frequency: int = 1
    autotune: bool = True
    alpha: float = 0.2
    checkpoint_interval: int = 50_000
    checkpoint_path: str | None = None
    log_dir: str = "runs"
    run_name: str | None = None

    def __post_init__(self) -> None:
        _require_non_negative("seed", self.seed)
        _require_positive("total_timesteps", self.total_timesteps)
        _require_positive("episode_limit", self.episode_limit)
        _require_positive("resolution", self.resolution)
        _require_positive("replay_size", self.replay_size)
        _require_positive("batch_size", self.batch_size)
        _require_non_negative("learning_starts", self.learning_starts)
        _require_positive("policy_frequency", self.policy_frequency)
        _require_positive("target_network_frequency", self.target_network_frequency)
        _require_non_negative("checkpoint_interval", self.checkpoint_interval)
        if self.batch_size > self.replay_size:
            raise ValueError("batch_size must not exceed replay_size")
        if not self.camera.strip():
            raise ValueError("camera must be a non-empty string")
        if self.device not in {"cpu", "mps"}:
            raise ValueError("device must be 'cpu' or 'mps'")
        for name in ("gamma", "tau"):
            value = float(getattr(self, name))
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        for name in ("policy_lr", "q_lr", "alpha_lr", "alpha"):
            if not math.isfinite(float(getattr(self, name))) or float(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be finite and greater than zero")


def _require_positive(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _require_non_negative(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def validate_spaces(
    observation_space: gym.Space[Any], action_space: gym.Space[Any]
) -> SpaceSpec:
    """Reject interfaces other than the documented image/state and five-action API."""

    if not isinstance(observation_space, gym.spaces.Dict):
        raise TypeError("observation_space must be gymnasium.spaces.Dict")
    if set(observation_space.spaces) != {"image", "state"}:
        raise ValueError("observation_space must contain exactly 'image' and 'state'")

    image_space = observation_space["image"]
    state_space = observation_space["state"]
    if not isinstance(image_space, gym.spaces.Box):
        raise TypeError("observation_space['image'] must be Box")
    if len(image_space.shape) != 3 or image_space.shape[2] != 3:
        raise ValueError("image observations must have HWC shape (height, width, 3)")
    if image_space.dtype != np.dtype(np.uint8):
        raise ValueError("image observations must use uint8")
    if not np.all(image_space.low == 0) or not np.all(image_space.high == 255):
        raise ValueError("image observation bounds must be [0, 255]")

    if not isinstance(state_space, gym.spaces.Box):
        raise TypeError("observation_space['state'] must be Box")
    if state_space.shape != (EXPECTED_STATE_SIZE,):
        raise ValueError(f"state observations must have shape ({EXPECTED_STATE_SIZE},)")
    if state_space.dtype != np.dtype(np.float32):
        raise ValueError("state observations must use float32")

    if not isinstance(action_space, gym.spaces.Box):
        raise TypeError("action_space must be gymnasium.spaces.Box")
    if action_space.shape != (EXPECTED_ACTION_SIZE,):
        raise ValueError(f"actions must have shape ({EXPECTED_ACTION_SIZE},)")
    if action_space.dtype != np.dtype(np.float32):
        raise ValueError("actions must use float32")
    if not np.all(np.isfinite(action_space.low)) or not np.all(np.isfinite(action_space.high)):
        raise ValueError("action bounds must be finite")
    if not np.all(action_space.low == -1.0) or not np.all(action_space.high == 1.0):
        raise ValueError("Fruit Gym student actions must be bounded by [-1, 1]")

    return SpaceSpec(
        image_shape=tuple(int(value) for value in image_space.shape),
        state_size=EXPECTED_STATE_SIZE,
        action_size=EXPECTED_ACTION_SIZE,
        action_low=np.asarray(action_space.low, dtype=np.float32).copy(),
        action_high=np.asarray(action_space.high, dtype=np.float32).copy(),
    )


def validate_observation(
    observation: Mapping[str, Any], spec: SpaceSpec
) -> tuple[np.ndarray, np.ndarray]:
    """Return contiguous arrays after strict runtime validation."""

    if not isinstance(observation, Mapping) or set(observation) != {"image", "state"}:
        raise ValueError("observation must contain exactly 'image' and 'state'")
    image = np.asarray(observation["image"])
    state = np.asarray(observation["state"])
    if image.shape != spec.image_shape or image.dtype != np.uint8:
        raise ValueError(
            f"image must have shape {spec.image_shape} and dtype uint8; "
            f"received {image.shape} and {image.dtype}"
        )
    if state.shape != (spec.state_size,) or state.dtype != np.float32:
        raise ValueError(
            f"state must have shape ({spec.state_size},) and dtype float32; "
            f"received {state.shape} and {state.dtype}"
        )
    if not np.all(np.isfinite(state)):
        raise ValueError("state observation contains non-finite values")
    return np.ascontiguousarray(image), np.ascontiguousarray(state)


def observation_to_tensors(
    observation: Mapping[str, Any], spec: SpaceSpec, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert one validated HWC observation to batched BCHW/state tensors."""

    image, state = validate_observation(observation, spec)
    image_tensor = (
        torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)
    )
    state_tensor = torch.from_numpy(state).unsqueeze(0).to(device)
    return image_tensor, state_tensor


class MultimodalEncoder(nn.Module):
    """Encode an RGB frame and 18 proprioceptive values into 256 features."""

    def __init__(self, image_shape: tuple[int, int, int], state_size: int):
        super().__init__()
        height, width, channels = image_shape
        self.image_encoder = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            try:
                conv_size = int(
                    self.image_encoder(torch.zeros(1, channels, height, width)).shape[1]
                )
            except RuntimeError as exc:
                raise ValueError(
                    f"image shape {image_shape} is too small for the three-layer CNN"
                ) from exc
        self.image_projection = nn.Sequential(nn.Linear(conv_size, 256), nn.ReLU())
        self.state_encoder = nn.Sequential(
            nn.LayerNorm(state_size),
            nn.Linear(state_size, 64),
            nn.Tanh(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 64, 256),
            nn.Tanh(),
        )
        self.output_size = 256

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("encoder image input must have BCHW layout with three channels")
        if state.ndim != 2 or state.shape[1] != EXPECTED_STATE_SIZE:
            raise ValueError(f"encoder state input must have shape (batch, {EXPECTED_STATE_SIZE})")
        image_features = self.image_projection(self.image_encoder(image.float().div(255.0)))
        state_features = self.state_encoder(state.float())
        return self.fusion(torch.cat((image_features, state_features), dim=1))


class Actor(nn.Module):
    """Tanh-squashed diagonal Gaussian policy."""

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(self, spec: SpaceSpec):
        super().__init__()
        self.encoder = MultimodalEncoder(spec.image_shape, spec.state_size)
        self.mean = nn.Linear(self.encoder.output_size, spec.action_size)
        self.log_std = nn.Linear(self.encoder.output_size, spec.action_size)
        action_scale = (spec.action_high - spec.action_low) / 2.0
        action_bias = (spec.action_high + spec.action_low) / 2.0
        self.register_buffer("action_scale", torch.as_tensor(action_scale))
        self.register_buffer("action_bias", torch.as_tensor(action_bias))

    def distribution_parameters(
        self, image: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(image, state)
        mean = self.mean(hidden)
        # Smoothly map an unconstrained output to the conventional SAC range.
        raw_log_std = torch.tanh(self.log_std(hidden))
        log_std = self.LOG_STD_MIN + 0.5 * (
            self.LOG_STD_MAX - self.LOG_STD_MIN
        ) * (raw_log_std + 1.0)
        return mean, log_std

    def sample(
        self, image: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.distribution_parameters(image, state)
        normal = Normal(mean, log_std.exp())
        pre_tanh = normal.rsample()
        squashed = torch.tanh(pre_tanh)
        action = squashed * self.action_scale + self.action_bias
        # Change-of-variables correction for tanh and affine action scaling.
        log_probability = normal.log_prob(pre_tanh)
        log_probability -= torch.log(
            self.action_scale * (1.0 - squashed.pow(2)) + 1e-6
        )
        log_probability = log_probability.sum(dim=1, keepdim=True)
        mean_action = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_probability, mean_action


class SoftQNetwork(nn.Module):
    """State-action value network with an independent multimodal encoder."""

    def __init__(self, spec: SpaceSpec):
        super().__init__()
        self.encoder = MultimodalEncoder(spec.image_shape, spec.state_size)
        self.value = nn.Sequential(
            nn.Linear(self.encoder.output_size + spec.action_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(
        self, image: torch.Tensor, state: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        features = self.encoder(image, state)
        return self.value(torch.cat((features, action.float()), dim=1))


@dataclass(slots=True)
class ReplayBatch:
    images: torch.Tensor
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_images: torch.Tensor
    next_states: torch.Tensor
    terminated: torch.Tensor


class ReplayBuffer:
    """Preallocated replay storage with paired HWC RGB frames kept as uint8."""

    def __init__(self, capacity: int, spec: SpaceSpec, seed: int):
        _require_positive("capacity", capacity)
        self.capacity = capacity
        self.spec = spec
        self.rng = np.random.default_rng(seed)
        self.images = np.empty((capacity, *spec.image_shape), dtype=np.uint8)
        self.next_images = np.empty((capacity, *spec.image_shape), dtype=np.uint8)
        self.states = np.empty((capacity, spec.state_size), dtype=np.float32)
        self.next_states = np.empty((capacity, spec.state_size), dtype=np.float32)
        self.actions = np.empty((capacity, spec.action_size), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        # This is deliberately a true-termination flag, not terminated-or-truncated.
        self.terminated = np.empty((capacity, 1), dtype=np.float32)
        self.position = 0
        self.size = 0

    @property
    def image_storage_bytes(self) -> int:
        """Bytes reserved for current and next RGB images."""

        return int(self.images.nbytes + self.next_images.nbytes)

    def add(
        self,
        observation: Mapping[str, Any],
        next_observation: Mapping[str, Any],
        action: np.ndarray,
        reward: float,
        terminated: bool,
    ) -> None:
        image, state = validate_observation(observation, self.spec)
        next_image, next_state = validate_observation(next_observation, self.spec)
        action_array = np.asarray(action, dtype=np.float32)
        if action_array.shape != (self.spec.action_size,):
            raise ValueError(f"action must have shape ({self.spec.action_size},)")
        if not np.all(np.isfinite(action_array)):
            raise ValueError("action contains non-finite values")
        if np.any(action_array < self.spec.action_low) or np.any(
            action_array > self.spec.action_high
        ):
            raise ValueError("action lies outside the environment bounds")
        if not math.isfinite(float(reward)):
            raise ValueError("reward must be finite")

        index = self.position
        self.images[index] = image
        self.states[index] = state
        self.actions[index] = action_array
        self.rewards[index, 0] = float(reward)
        self.next_images[index] = next_image
        self.next_states[index] = next_state
        self.terminated[index, 0] = float(bool(terminated))
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> ReplayBatch:
        _require_positive("batch_size", batch_size)
        if self.size < batch_size:
            raise ValueError(
                f"cannot sample {batch_size} transitions from a buffer of size {self.size}"
            )
        indices = self.rng.integers(0, self.size, size=batch_size)

        def images_to_bchw(values: np.ndarray) -> torch.Tensor:
            return (
                torch.from_numpy(values)
                .permute(0, 3, 1, 2)
                .contiguous()
                .to(device)
            )

        return ReplayBatch(
            images=images_to_bchw(self.images[indices]),
            states=torch.from_numpy(self.states[indices]).to(device),
            actions=torch.from_numpy(self.actions[indices]).to(device),
            rewards=torch.from_numpy(self.rewards[indices]).to(device),
            next_images=images_to_bchw(self.next_images[indices]),
            next_states=torch.from_numpy(self.next_states[indices]).to(device),
            terminated=torch.from_numpy(self.terminated[indices]).to(device),
        )


def replay_image_memory_gib(
    capacity: int, image_shape: tuple[int, int, int] = (84, 84, 3)
) -> float:
    """Return paired-image replay storage in GiB, excluding scalar/state arrays."""

    _require_positive("capacity", capacity)
    if len(image_shape) != 3 or any(value <= 0 for value in image_shape):
        raise ValueError("image_shape must contain three positive dimensions")
    return 2 * capacity * math.prod(image_shape) / 1024**3


def compute_bellman_target(
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    next_q: torch.Tensor,
    next_log_probability: torch.Tensor,
    alpha: torch.Tensor | float,
    gamma: float,
) -> torch.Tensor:
    """Compute the SAC target; time-limit truncation is intentionally not a mask."""

    return rewards + (1.0 - terminated) * gamma * (
        next_q - alpha * next_log_probability
    )


def _package_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "gymnasium": gym.__version__,
    }
    for package in ("mujoco", "fruit-gym", "tensorboard"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "mps" and hasattr(torch.mps, "get_rng_state"):
        state["torch_mps"] = torch.mps.get_rng_state()
    return state


def build_checkpoint(
    *,
    actor: Actor,
    q1: SoftQNetwork,
    q2: SoftQNetwork,
    q1_target: SoftQNetwork,
    q2_target: SoftQNetwork,
    actor_optimizer: torch.optim.Optimizer,
    q_optimizer: torch.optim.Optimizer,
    alpha_optimizer: torch.optim.Optimizer | None,
    log_alpha: torch.Tensor | None,
    alpha: float,
    config: TrainConfig,
    spec: SpaceSpec,
    global_step: int,
    device: torch.device,
) -> dict[str, Any]:
    return {
        "format_version": CHECKPOINT_FORMAT,
        "algorithm": "sac",
        "actor_state_dict": actor.state_dict(),
        "q1_state_dict": q1.state_dict(),
        "q2_state_dict": q2.state_dict(),
        "q1_target_state_dict": q1_target.state_dict(),
        "q2_target_state_dict": q2_target.state_dict(),
        "actor_optimizer_state_dict": actor_optimizer.state_dict(),
        "q_optimizer_state_dict": q_optimizer.state_dict(),
        "alpha_optimizer_state_dict": (
            None if alpha_optimizer is None else alpha_optimizer.state_dict()
        ),
        "log_alpha": None if log_alpha is None else log_alpha.detach().cpu(),
        "alpha": float(alpha),
        "global_step": int(global_step),
        "config": asdict(config),
        "space": {
            "image_shape": spec.image_shape,
            "state_size": spec.state_size,
            "action_size": spec.action_size,
        },
        "provenance": {
            "fruit_gym_commit": FRUIT_GYM_COMMIT,
            "cleanrl_reference_commit": CLEANRL_COMMIT,
            "package_versions": _package_versions(),
        },
        "rng_state": _rng_state(device),
        "replay_buffer_included": False,
        "resume_limitation": "Replay contents are absent; exact SAC training cannot resume.",
    }


def atomic_torch_save(payload: Mapping[str, Any], destination: str | Path) -> Path:
    """Write a checkpoint in the destination directory and atomically replace it."""

    path = Path(destination).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


class SACAgent:
    """Evaluator-compatible actor wrapper; SAC has no recurrent episode state."""

    def __init__(self, actor: Actor, spec: SpaceSpec, device: torch.device):
        self.actor = actor.eval()
        self.spec = spec
        self.device = device

    def reset(self) -> None:
        pass

    def act(self, observation: Mapping[str, Any], deterministic: bool) -> np.ndarray:
        image, state = observation_to_tensors(observation, self.spec, self.device)
        with torch.inference_mode():
            sampled, _, mean = self.actor.sample(image, state)
            selected = mean if deterministic else sampled
        action = selected.squeeze(0).cpu().numpy().astype(np.float32, copy=False)
        if action.shape != (self.spec.action_size,) or not np.all(np.isfinite(action)):
            raise RuntimeError("SAC actor produced an invalid action")
        # Tanh defines bounded actions; guard only against floating-point roundoff.
        return np.minimum(np.maximum(action, self.spec.action_low), self.spec.action_high)


def _load_checkpoint(path: str | Path) -> dict[str, Any]:
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_file():
        raise ValueError(f"checkpoint does not exist: {checkpoint_path}")
    # A torch checkpoint is executable pickle data. Load only files from trusted runs.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint root must be a dictionary")
    if checkpoint.get("algorithm") != "sac":
        raise ValueError("checkpoint is not a Fruit Gym SAC checkpoint")
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError("unsupported SAC checkpoint format")
    if not isinstance(checkpoint.get("actor_state_dict"), Mapping):
        raise ValueError("checkpoint is missing actor_state_dict")
    return checkpoint


def create_agent(
    observation_space: gym.Space[Any],
    action_space: gym.Space[Any],
    seed: int,
    checkpoint: str | Path | None = None,
) -> SACAgent:
    """Create the standard ``student_rl.evaluate`` SAC plug-in."""

    _require_non_negative("seed", seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    spec = validate_spaces(observation_space, action_space)
    actor = Actor(spec).to(device)
    if checkpoint is not None:
        payload = _load_checkpoint(checkpoint)
        stored_space = payload.get("space", {})
        expected_space = {
            "image_shape": spec.image_shape,
            "state_size": spec.state_size,
            "action_size": spec.action_size,
        }
        if stored_space != expected_space:
            raise ValueError(
                f"checkpoint space {stored_space!r} does not match evaluator space "
                f"{expected_space!r}"
            )
        actor.load_state_dict(payload["actor_state_dict"], strict=True)
    return SACAgent(actor, spec, device)


def _resolve_device(name: str) -> torch.device:
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("--device mps requested, but PyTorch reports MPS unavailable")
        return torch.device("mps")
    return torch.device("cpu")


def _markdown_config(config: TrainConfig) -> str:
    rows = ["|parameter|value|", "|-|-|"]
    rows.extend(f"|{key}|{value}|" for key, value in asdict(config).items())
    return "\n".join(rows)


def _checkpoint_payload(
    training: dict[str, Any], config: TrainConfig, spec: SpaceSpec, global_step: int
) -> dict[str, Any]:
    log_alpha = training["log_alpha"]
    return build_checkpoint(
        actor=training["actor"],
        q1=training["q1"],
        q2=training["q2"],
        q1_target=training["q1_target"],
        q2_target=training["q2_target"],
        actor_optimizer=training["actor_optimizer"],
        q_optimizer=training["q_optimizer"],
        alpha_optimizer=training["alpha_optimizer"],
        log_alpha=log_alpha,
        alpha=float(training["alpha"]),
        config=config,
        spec=spec,
        global_step=global_step,
        device=training["device"],
    )


def train(config: TrainConfig) -> Path:
    """Run one SAC experiment and return the final checkpoint path."""

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "TensorBoard is required for training; install torch==2.12.1 and "
            "tensorboard==2.20.0 as documented"
        ) from exc

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(config.torch_deterministic, warn_only=True)
    device = _resolve_device(config.device)

    run_name = config.run_name or f"sac_fruit__seed_{config.seed}__{int(time.time())}"
    checkpoint_path = Path(
        config.checkpoint_path or f"checkpoints/{run_name}.pt"
    )
    writer = SummaryWriter(Path(config.log_dir) / run_name)
    writer.add_text("configuration", _markdown_config(config))
    writer.add_text(
        "provenance",
        f"Fruit Gym `{FRUIT_GYM_COMMIT}`; CleanRL reference `{CLEANRL_COMMIT}`",
    )

    env: gym.Env[Any, Any] | None = None
    try:
        env = make_env(
            EnvConfig(
                seed=config.seed,
                episode_limit=config.episode_limit,
                camera=config.camera,
                resolution=config.resolution,
                randomize_domain=config.randomize_domain,
            )
        )
        spec = validate_spaces(env.observation_space, env.action_space)
        actor = Actor(spec).to(device)
        q1 = SoftQNetwork(spec).to(device)
        q2 = SoftQNetwork(spec).to(device)
        q1_target = copy.deepcopy(q1).to(device).requires_grad_(False)
        q2_target = copy.deepcopy(q2).to(device).requires_grad_(False)
        actor_optimizer = torch.optim.Adam(actor.parameters(), lr=config.policy_lr)
        q_optimizer = torch.optim.Adam(
            list(q1.parameters()) + list(q2.parameters()), lr=config.q_lr
        )

        target_entropy = -float(spec.action_size)
        if config.autotune:
            log_alpha: torch.Tensor | None = torch.zeros(
                1, requires_grad=True, device=device
            )
            alpha_optimizer: torch.optim.Optimizer | None = torch.optim.Adam(
                [log_alpha], lr=config.alpha_lr
            )
            alpha = float(log_alpha.exp().detach().item())
        else:
            log_alpha = None
            alpha_optimizer = None
            alpha = float(config.alpha)

        training: dict[str, Any] = {
            "actor": actor,
            "q1": q1,
            "q2": q2,
            "q1_target": q1_target,
            "q2_target": q2_target,
            "actor_optimizer": actor_optimizer,
            "q_optimizer": q_optimizer,
            "alpha_optimizer": alpha_optimizer,
            "log_alpha": log_alpha,
            "alpha": alpha,
            "device": device,
        }
        replay = ReplayBuffer(config.replay_size, spec, config.seed)
        print(
            json.dumps(
                {
                    "type": "replay_memory",
                    "capacity": config.replay_size,
                    "paired_image_gib": replay.image_storage_bytes / 1024**3,
                },
                sort_keys=True,
            )
        )

        observation, _ = env.reset(seed=config.seed)
        validate_observation(observation, spec)
        episode_return = 0.0
        episode_length = 0
        episode_index = 0
        start_time = time.perf_counter()
        last_metrics: dict[str, float] = {}

        for global_step in range(1, config.total_timesteps + 1):
            if global_step <= config.learning_starts:
                action = np.asarray(env.action_space.sample(), dtype=np.float32)
            else:
                image_tensor, state_tensor = observation_to_tensors(
                    observation, spec, device
                )
                with torch.no_grad():
                    action_tensor, _, _ = actor.sample(image_tensor, state_tensor)
                action = action_tensor.squeeze(0).cpu().numpy().astype(np.float32)

            next_observation, reward, terminated, truncated, info = env.step(action)
            # Store the post-transition observation before any reset.  Only a true
            # MDP terminal disables bootstrap; a TimeLimit truncation does not.
            replay.add(observation, next_observation, action, reward, terminated)
            episode_return += float(reward)
            episode_length += 1

            if global_step > config.learning_starts and replay.size >= config.batch_size:
                batch = replay.sample(config.batch_size, device)
                with torch.no_grad():
                    next_actions, next_log_probability, _ = actor.sample(
                        batch.next_images, batch.next_states
                    )
                    next_q = torch.minimum(
                        q1_target(batch.next_images, batch.next_states, next_actions),
                        q2_target(batch.next_images, batch.next_states, next_actions),
                    )
                    target = compute_bellman_target(
                        batch.rewards,
                        batch.terminated,
                        next_q,
                        next_log_probability,
                        training["alpha"],
                        config.gamma,
                    )

                q1_value = q1(batch.images, batch.states, batch.actions)
                q2_value = q2(batch.images, batch.states, batch.actions)
                q_loss = F.mse_loss(q1_value, target) + F.mse_loss(q2_value, target)
                q_optimizer.zero_grad(set_to_none=True)
                q_loss.backward()
                q_optimizer.step()
                last_metrics["losses/q_loss"] = float(q_loss.detach().item())

                if global_step % config.policy_frequency == 0:
                    policy_actions, log_probability, _ = actor.sample(
                        batch.images, batch.states
                    )
                    q_policy = torch.minimum(
                        q1(batch.images, batch.states, policy_actions),
                        q2(batch.images, batch.states, policy_actions),
                    )
                    actor_loss = (
                        training["alpha"] * log_probability - q_policy
                    ).mean()
                    actor_optimizer.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    actor_optimizer.step()
                    last_metrics["losses/actor_loss"] = float(
                        actor_loss.detach().item()
                    )

                    if config.autotune:
                        assert log_alpha is not None and alpha_optimizer is not None
                        alpha_loss = -(
                            log_alpha.exp()
                            * (log_probability + target_entropy).detach()
                        ).mean()
                        alpha_optimizer.zero_grad(set_to_none=True)
                        alpha_loss.backward()
                        alpha_optimizer.step()
                        training["alpha"] = float(log_alpha.exp().detach().item())
                        last_metrics["losses/alpha_loss"] = float(
                            alpha_loss.detach().item()
                        )
                    last_metrics["charts/alpha"] = float(training["alpha"])

                if global_step % config.target_network_frequency == 0:
                    with torch.no_grad():
                        for source, target_parameter in zip(
                            q1.parameters(), q1_target.parameters(), strict=True
                        ):
                            target_parameter.lerp_(source, config.tau)
                        for source, target_parameter in zip(
                            q2.parameters(), q2_target.parameters(), strict=True
                        ):
                            target_parameter.lerp_(source, config.tau)

            done = bool(terminated or truncated)
            if done:
                writer.add_scalar("charts/episodic_return", episode_return, global_step)
                writer.add_scalar("charts/episodic_length", episode_length, global_step)
                writer.add_scalar(
                    "charts/success", float(bool(info.get("success", False))), global_step
                )
                writer.add_scalar(
                    "charts/ripe_fruits_picked",
                    int(info.get("ripe_fruits_picked", 0)),
                    global_step,
                )
                writer.add_scalar(
                    "charts/unripe_fruits_picked",
                    int(info.get("unripe_fruits_picked", 0)),
                    global_step,
                )
                print(
                    json.dumps(
                        {
                            "type": "episode",
                            "episode": episode_index,
                            "step": global_step,
                            "return": episode_return,
                            "length": episode_length,
                            "terminated": bool(terminated),
                            "truncated": bool(truncated),
                            "success": bool(info.get("success", False)),
                        },
                        sort_keys=True,
                    )
                )
                episode_index += 1
                # Seed only the initial reset. Subsequent resets continue the
                # environment RNG stream, including seeded domain randomization.
                observation, _ = env.reset()
                episode_return = 0.0
                episode_length = 0
            else:
                observation = next_observation

            if global_step % 100 == 0:
                steps_per_second = global_step / (time.perf_counter() - start_time)
                writer.add_scalar("charts/steps_per_second", steps_per_second, global_step)
                for name, value in last_metrics.items():
                    writer.add_scalar(name, value, global_step)

            if (
                config.checkpoint_interval > 0
                and global_step % config.checkpoint_interval == 0
            ):
                atomic_torch_save(
                    _checkpoint_payload(training, config, spec, global_step),
                    checkpoint_path,
                )

        final_payload = _checkpoint_payload(
            training, config, spec, config.total_timesteps
        )
        saved_path = atomic_torch_save(final_payload, checkpoint_path)
        print(
            json.dumps(
                {
                    "type": "training_complete",
                    "global_step": config.total_timesteps,
                    "checkpoint": str(saved_path),
                    "replay_buffer_included": False,
                },
                sort_keys=True,
            )
        )
        return saved_path
    finally:
        if env is not None:
            env.close()
        writer.close()


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return parsed


def _unit_interval(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or not 0.0 < parsed <= 1.0:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a single-environment RGB-plus-state SAC agent in Fruit Gym.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", type=_non_negative_int, default=17)
    parser.add_argument("--total-timesteps", type=_positive_int, default=1_000_000)
    parser.add_argument("--episode-limit", type=_positive_int, default=1_000)
    parser.add_argument("--camera", default="wrist1")
    parser.add_argument("--resolution", type=_positive_int, default=84)
    parser.add_argument("--randomize-domain", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument(
        "--torch-deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--replay-size", type=_positive_int, default=20_000)
    parser.add_argument("--batch-size", type=_positive_int, default=256)
    parser.add_argument("--learning-starts", type=_non_negative_int, default=5_000)
    parser.add_argument("--gamma", type=_unit_interval, default=0.99)
    parser.add_argument("--tau", type=_unit_interval, default=0.005)
    parser.add_argument("--policy-lr", type=_positive_float, default=3e-4)
    parser.add_argument("--q-lr", type=_positive_float, default=1e-3)
    parser.add_argument(
        "--alpha-lr",
        type=_positive_float,
        default=1e-3,
        help="temperature learning rate; independently overridable from --q-lr",
    )
    parser.add_argument("--policy-frequency", type=_positive_int, default=2)
    parser.add_argument("--target-network-frequency", type=_positive_int, default=1)
    parser.add_argument(
        "--autotune", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--alpha", type=_positive_float, default=0.2)
    parser.add_argument(
        "--checkpoint-interval", type=_non_negative_int, default=50_000
    )
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--log-dir", default="runs")
    parser.add_argument("--run-name")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = TrainConfig(**vars(args))
    train(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
