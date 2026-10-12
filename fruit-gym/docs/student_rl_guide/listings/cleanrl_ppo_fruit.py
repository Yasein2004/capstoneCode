#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Single-environment PPO reference implementation for Fruit Gym.

This documentation listing is an independent adaptation of the single-file
style and PPO implementation published by CleanRL under the MIT License:

    https://github.com/vwxyzjn/cleanrl/blob/1ed80620842b4cdeb1edc07e12825dff18091da9/cleanrl/ppo_continuous_action.py
    https://github.com/vwxyzjn/cleanrl/blob/1ed80620842b4cdeb1edc07e12825dff18091da9/cleanrl/ppo_atari.py
    reference commit: 1ed80620842b4cdeb1edc07e12825dff18091da9

The environment interface is pinned to Fruit Gym commit:

    753725183a125907c004071774b896ff397cd8a1

This file is not part of the ``student_rl`` package. Copy it to
``student_rl/algorithms/`` before using it as an evaluator plug-in. It keeps
the CleanRL principle that the complete experiment is visible in one file;
it does not import or install the CleanRL package.

CleanRL MIT License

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
import json
import math
import os
import platform
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions.normal import Normal

from student_rl import EnvConfig, make_env


CLEANRL_REFERENCE_COMMIT = "1ed80620842b4cdeb1edc07e12825dff18091da9"
FRUIT_GYM_REFERENCE_COMMIT = "753725183a125907c004071774b896ff397cd8a1"
ALGORITHM_NAME = "cleanrl_ppo_fruit"
CHECKPOINT_FORMAT_VERSION = 1
IMAGE_CHANNELS = 3
STATE_SIZE = 18
ACTION_SIZE = 5
LATENT_SIZE = 256


@dataclass
class Args:
    """Training configuration; defaults follow the documented PPO baseline."""

    seed: int = 17
    total_timesteps: int = 1_000_000
    rollout_steps: int = 2_048
    num_minibatches: int = 32
    update_epochs: int = 10
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    anneal_lr: bool = True
    clip_vloss: bool = True
    normalize_advantages: bool = True
    torch_deterministic: bool = True
    device: str = "cpu"
    camera: str = "wrist1"
    resolution: int = 84
    episode_limit: int = 1_000
    randomize_domain: bool = False
    run_dir: Path = Path("runs/ppo_fruit")
    checkpoint_out: Path = Path("checkpoints/cleanrl_ppo_fruit.pt")
    save_interval_updates: int = 10


def _orthogonal_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
    return module


def validate_spaces(
    observation_space: gym.Space[Any],
    action_space: gym.Space[Any],
) -> tuple[tuple[int, int, int], np.ndarray, np.ndarray]:
    """Validate the public RGB-plus-state and continuous-action contracts."""
    if not isinstance(observation_space, gym.spaces.Dict):
        raise ValueError("observation_space must be gymnasium.spaces.Dict")
    if set(observation_space.spaces) != {"image", "state"}:
        raise ValueError("observation_space must contain exactly 'image' and 'state'")

    image_space = observation_space["image"]
    state_space = observation_space["state"]
    if not isinstance(image_space, gym.spaces.Box):
        raise ValueError("observation_space['image'] must be a Box")
    if image_space.dtype != np.dtype(np.uint8):
        raise ValueError("image observations must have dtype uint8")
    if len(image_space.shape) != 3 or image_space.shape[-1] != IMAGE_CHANNELS:
        raise ValueError("image observations must have HWC shape (height, width, 3)")
    if image_space.shape[0] < 36 or image_space.shape[1] < 36:
        raise ValueError("image height and width must each be at least 36 pixels")
    if not np.all(image_space.low == 0) or not np.all(image_space.high == 255):
        raise ValueError("image observation bounds must be [0, 255]")

    if not isinstance(state_space, gym.spaces.Box):
        raise ValueError("observation_space['state'] must be a Box")
    if state_space.shape != (STATE_SIZE,):
        raise ValueError(f"state observations must have shape ({STATE_SIZE},)")
    if state_space.dtype != np.dtype(np.float32):
        raise ValueError("state observations must have dtype float32")

    if not isinstance(action_space, gym.spaces.Box):
        raise ValueError("action_space must be gymnasium.spaces.Box")
    if action_space.shape != (ACTION_SIZE,):
        raise ValueError(f"action_space must have shape ({ACTION_SIZE},)")
    if action_space.dtype != np.dtype(np.float32):
        raise ValueError("action_space must have dtype float32")
    if not np.all(np.isfinite(action_space.low)) or not np.all(np.isfinite(action_space.high)):
        raise ValueError("action bounds must be finite")
    if not np.allclose(action_space.low, -1.0) or not np.allclose(action_space.high, 1.0):
        raise ValueError("Fruit Gym PPO expects action bounds [-1, 1]")

    image_shape = tuple(int(value) for value in image_space.shape)
    return (
        image_shape,
        np.asarray(action_space.low, dtype=np.float32),
        np.asarray(action_space.high, dtype=np.float32),
    )


def observation_arrays(
    observation: Mapping[str, Any],
    image_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Check one environment observation without silently changing its layout."""
    if not isinstance(observation, Mapping) or set(observation) != {"image", "state"}:
        raise ValueError("observation must contain exactly 'image' and 'state'")
    image = np.asarray(observation["image"])
    state = np.asarray(observation["state"])
    if image.shape != image_shape or image.dtype != np.uint8:
        raise ValueError(
            f"image must be uint8 with shape {image_shape}; got {image.dtype} {image.shape}"
        )
    if state.shape != (STATE_SIZE,) or state.dtype != np.float32:
        raise ValueError(
            f"state must be float32 with shape ({STATE_SIZE},); got {state.dtype} {state.shape}"
        )
    if not np.all(np.isfinite(state)):
        raise ValueError("state observation contains non-finite values")
    # MuJoCo's renderer can expose a vertically flipped view using a negative
    # NumPy stride. PyTorch does not accept negative-stride arrays.
    return np.ascontiguousarray(image), np.ascontiguousarray(state)


def observation_tensors(
    observation: Mapping[str, Any],
    image_shape: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    image, state = observation_arrays(observation, image_shape)
    return (
        torch.as_tensor(image, dtype=torch.uint8, device=device).unsqueeze(0),
        torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0),
    )


class MultimodalEncoder(nn.Module):
    """Encode HWC RGB and 18-value proprioception into 256 features."""

    def __init__(self, image_shape: tuple[int, int, int]):
        super().__init__()
        height, width, channels = image_shape
        if channels != IMAGE_CHANNELS:
            raise ValueError("the encoder requires three RGB channels")

        self.image_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            flattened_size = int(
                self.image_conv(torch.zeros(1, 3, height, width)).flatten(start_dim=1).shape[1]
            )
        self.image_projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 256),
            nn.ReLU(),
        )
        self.state_projection = nn.Sequential(
            nn.LayerNorm(STATE_SIZE),
            nn.Linear(STATE_SIZE, 64),
            nn.Tanh(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 64, LATENT_SIZE),
            nn.Tanh(),
        )
        self.apply(_orthogonal_init)

    def forward(self, image_hwc: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if image_hwc.ndim != 4 or image_hwc.shape[-1] != IMAGE_CHANNELS:
            raise ValueError("image tensor must have batch-HWC shape (B, H, W, 3)")
        if state.ndim != 2 or state.shape[-1] != STATE_SIZE:
            raise ValueError(f"state tensor must have shape (B, {STATE_SIZE})")
        if image_hwc.shape[0] != state.shape[0]:
            raise ValueError("image and state batch sizes differ")
        image_chw = image_hwc.permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
        image_features = self.image_projection(self.image_conv(image_chw))
        state_features = self.state_projection(state.to(dtype=torch.float32))
        latent = self.fusion(torch.cat((image_features, state_features), dim=1))
        if latent.shape[1] != LATENT_SIZE:
            raise RuntimeError(
                f"encoder produced {latent.shape[1]} features, expected {LATENT_SIZE}"
            )
        return latent


class PPOAgent(nn.Module):
    """Gaussian actor and value function with independent visual encoders."""

    def __init__(self, image_shape: tuple[int, int, int]):
        super().__init__()
        self.image_shape = image_shape
        self.actor_encoder = MultimodalEncoder(image_shape)
        self.critic_encoder = MultimodalEncoder(image_shape)
        self.actor_mean = _orthogonal_init(nn.Linear(LATENT_SIZE, ACTION_SIZE), gain=0.01)
        self.actor_log_std = nn.Parameter(torch.full((1, ACTION_SIZE), -0.5))
        self.critic = _orthogonal_init(nn.Linear(LATENT_SIZE, 1), gain=1.0)

    def actor_parameters(
        self,
        image: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(self.actor_encoder(image, state))
        log_std = self.actor_log_std.expand_as(mean)
        return mean, log_std.exp()

    def get_value(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_encoder(image, state)).squeeze(-1)

    def get_action_and_value(
        self,
        image: torch.Tensor,
        state: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std = self.actor_parameters(image, state)
        distribution = Normal(mean, std)
        if action is None:
            action = distribution.rsample()
        log_probability = distribution.log_prob(action).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        value = self.get_value(image, state)
        return action, log_probability, entropy, value


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_values: torch.Tensor,
    terminated: torch.Tensor,
    episode_ends: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute truncation-aware GAE for a single sequential environment.

    ``bootstrap_values[t]`` is V(s[t+1]) observed before any reset. A true
    termination suppresses this bootstrap. A time-limit truncation retains it,
    but both termination and truncation stop the recursive GAE trace so that an
    advantage never crosses into the next episode.
    """
    tensors = (rewards, values, bootstrap_values, terminated, episode_ends)
    if any(tensor.ndim != 1 for tensor in tensors):
        raise ValueError("GAE inputs must be one-dimensional")
    if len({tensor.shape for tensor in tensors}) != 1:
        raise ValueError("GAE inputs must have identical shapes")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("gae_lambda must be in [0, 1]")
    if torch.any(terminated > episode_ends):
        raise ValueError("every terminated transition must also end an episode")

    deltas = rewards + gamma * bootstrap_values * (1.0 - terminated) - values
    advantages = torch.zeros_like(rewards)
    running_advantage = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for index in range(rewards.shape[0] - 1, -1, -1):
        trace_continues = 1.0 - episode_ends[index]
        running_advantage = (
            deltas[index] + gamma * gae_lambda * trace_continues * running_advantage
        )
        advantages[index] = running_advantage
    return advantages, advantages + values


class EvaluatorAgent:
    """Stateless adapter implementing the ``student_rl.evaluate`` contract."""

    def __init__(
        self,
        model: PPOAgent,
        image_shape: tuple[int, int, int],
        action_low: np.ndarray,
        action_high: np.ndarray,
        seed: int,
    ):
        self.model = model.to(torch.device("cpu")).eval()
        self.image_shape = image_shape
        self.action_low = torch.as_tensor(action_low, dtype=torch.float32)
        self.action_high = torch.as_tensor(action_high, dtype=torch.float32)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)

    def reset(self) -> None:
        """PPO is feed-forward, so there is no per-episode hidden state."""

    def act(self, observation: Mapping[str, Any], deterministic: bool) -> np.ndarray:
        image, state = observation_tensors(observation, self.image_shape, torch.device("cpu"))
        with torch.inference_mode():
            mean, std = self.model.actor_parameters(image, state)
            if deterministic:
                raw_action = mean
            else:
                noise = torch.randn(mean.shape, generator=self.generator)
                raw_action = mean + std * noise
            bounded_action = torch.maximum(
                torch.minimum(raw_action.squeeze(0), self.action_high), self.action_low
            )
        action = bounded_action.numpy().astype(np.float32, copy=False)
        if action.shape != (ACTION_SIZE,) or not np.all(np.isfinite(action)):
            raise RuntimeError("PPO produced an invalid evaluator action")
        return action


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"checkpoint does not exist: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"could not load checkpoint {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain a dictionary")
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("unsupported checkpoint format version")
    if payload.get("algorithm") != ALGORITHM_NAME:
        raise ValueError(f"checkpoint algorithm must be {ALGORITHM_NAME!r}")
    if "model_state_dict" not in payload:
        raise ValueError("checkpoint is missing model_state_dict")
    return payload


def create_agent(
    observation_space: gym.Space[Any],
    action_space: gym.Space[Any],
    seed: int,
    checkpoint: str | os.PathLike[str] | None = None,
) -> EvaluatorAgent:
    """Create the standard evaluator plug-in, optionally loading a checkpoint."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    image_shape, action_low, action_high = validate_spaces(observation_space, action_space)
    torch.manual_seed(int(seed))
    model = PPOAgent(image_shape)
    if checkpoint is not None:
        payload = _load_checkpoint(Path(checkpoint))
        saved_shape = tuple(payload.get("image_shape", ()))
        if saved_shape != image_shape:
            raise ValueError(
                f"checkpoint image shape {saved_shape} does not match environment {image_shape}"
            )
        try:
            model.load_state_dict(payload["model_state_dict"], strict=True)
        except (RuntimeError, TypeError) as exc:
            raise ValueError("checkpoint model is incompatible with the PPO architecture") from exc
    return EvaluatorAgent(model, image_shape, action_low, action_high, int(seed))


def _package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "torch": torch.__version__}
    for distribution in ("fruit-gym", "gymnasium", "mujoco", "numpy", "tensorboard"):
        try:
            versions[distribution] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            versions[distribution] = "not-installed"
    return versions


def _rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.backends.mps.is_available():
        state["torch_mps"] = torch.mps.get_rng_state()
    return state


def _plain_args(args: Args) -> dict[str, Any]:
    values = asdict(args)
    values["run_dir"] = str(values["run_dir"])
    values["checkpoint_out"] = str(values["checkpoint_out"])
    return values


def save_checkpoint_atomic(
    path: Path,
    *,
    model: PPOAgent,
    optimizer: torch.optim.Optimizer,
    args: Args,
    global_step: int,
    update: int,
    image_shape: tuple[int, int, int],
) -> None:
    """Atomically replace a checkpoint after ``torch.save`` completes."""
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "algorithm": ALGORITHM_NAME,
        "cleanrl_reference_commit": CLEANRL_REFERENCE_COMMIT,
        "fruit_gym_reference_commit": FRUIT_GYM_REFERENCE_COMMIT,
        "package_versions": _package_versions(),
        "args": _plain_args(args),
        "global_step": int(global_step),
        "update": int(update),
        "image_shape": tuple(image_shape),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": _rng_state(),
    }
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _select_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("--device mps requested, but PyTorch MPS is unavailable")
        return torch.device("mps")
    raise ValueError("device must be 'cpu' or 'mps'")


def _validate_args(args: Args) -> None:
    integer_fields = {
        "seed": args.seed,
        "total_timesteps": args.total_timesteps,
        "rollout_steps": args.rollout_steps,
        "num_minibatches": args.num_minibatches,
        "update_epochs": args.update_epochs,
        "resolution": args.resolution,
        "episode_limit": args.episode_limit,
        "save_interval_updates": args.save_interval_updates,
    }
    for name, value in integer_fields.items():
        minimum = 0 if name == "seed" else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            comparator = "non-negative" if minimum == 0 else "positive"
            raise ValueError(f"{name} must be a {comparator} integer")
    if args.learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")
    for name, value in (("gamma", args.gamma), ("gae_lambda", args.gae_lambda)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if args.clip_coef <= 0.0 or args.max_grad_norm <= 0.0:
        raise ValueError("clip_coef and max_grad_norm must be positive")
    if args.ent_coef < 0.0 or args.vf_coef < 0.0:
        raise ValueError("ent_coef and vf_coef must be non-negative")
    if args.target_kl is not None and args.target_kl <= 0.0:
        raise ValueError("target_kl must be positive when supplied")


def _scalar(value: Any) -> float:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"expected one statistic value, got shape {array.shape}")
    return float(array.reshape(()))


def train(args: Args) -> Path:
    """Train PPO and return the final checkpoint path."""
    _validate_args(args)
    device = _select_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(args.seed)
    torch.use_deterministic_algorithms(args.torch_deterministic, warn_only=True)

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise RuntimeError(
            "TensorBoard is required for training; install torch and tensorboard as documented"
        ) from exc

    env = make_env(
        EnvConfig(
            seed=args.seed,
            episode_limit=args.episode_limit,
            camera=args.camera,
            resolution=args.resolution,
            randomize_domain=args.randomize_domain,
        )
    )
    writer = None
    try:
        image_shape, action_low, action_high = validate_spaces(
            env.observation_space, env.action_space
        )
        action_low_t = torch.as_tensor(action_low, dtype=torch.float32, device=device)
        action_high_t = torch.as_tensor(action_high, dtype=torch.float32, device=device)
        model = PPOAgent(image_shape).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, eps=1e-5)

        args.run_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(str(args.run_dir))
        writer.add_text(
            "configuration/args", json.dumps(_plain_args(args), indent=2, sort_keys=True)
        )
        writer.add_text(
            "configuration/source_commits",
            json.dumps(
                {
                    "cleanrl": CLEANRL_REFERENCE_COMMIT,
                    "fruit_gym": FRUIT_GYM_REFERENCE_COMMIT,
                },
                indent=2,
                sort_keys=True,
            ),
        )

        observation, _ = env.reset(seed=args.seed)
        observation_arrays(observation, image_shape)
        global_step = 0
        update = 0
        episode_index = 0
        episode_return = 0.0
        episode_length = 0
        start_time = time.perf_counter()

        while global_step < args.total_timesteps:
            update += 1
            steps = min(args.rollout_steps, args.total_timesteps - global_step)
            if args.anneal_lr:
                progress = global_step / max(args.total_timesteps, 1)
                optimizer.param_groups[0]["lr"] = args.learning_rate * (1.0 - progress)

            images = torch.empty((steps, *image_shape), dtype=torch.uint8)
            states = torch.empty((steps, STATE_SIZE), dtype=torch.float32)
            raw_actions = torch.empty((steps, ACTION_SIZE), dtype=torch.float32)
            log_probabilities = torch.empty(steps, dtype=torch.float32)
            rewards = torch.empty(steps, dtype=torch.float32)
            values = torch.empty(steps, dtype=torch.float32)
            bootstrap_values = torch.empty(steps, dtype=torch.float32)
            terminated_flags = torch.empty(steps, dtype=torch.float32)
            episode_end_flags = torch.empty(steps, dtype=torch.float32)

            for step in range(steps):
                image_array, state_array = observation_arrays(observation, image_shape)
                images[step].copy_(torch.from_numpy(image_array))
                states[step].copy_(torch.from_numpy(state_array))
                image_t = images[step].unsqueeze(0).to(device)
                state_t = states[step].unsqueeze(0).to(device)

                with torch.no_grad():
                    raw_action_t, log_probability_t, _, value_t = model.get_action_and_value(
                        image_t, state_t
                    )
                    bounded_action_t = torch.maximum(
                        torch.minimum(raw_action_t.squeeze(0), action_high_t), action_low_t
                    )
                env_action = bounded_action_t.cpu().numpy().astype(np.float32, copy=False)
                next_observation, reward, terminated, truncated, info = env.step(env_action)
                next_image_t, next_state_t = observation_tensors(
                    next_observation, image_shape, device
                )
                with torch.no_grad():
                    next_value_t = model.get_value(next_image_t, next_state_t).squeeze(0)

                raw_actions[step].copy_(raw_action_t.squeeze(0).cpu())
                log_probabilities[step] = log_probability_t.item()
                values[step] = value_t.item()
                rewards[step] = float(reward)
                bootstrap_values[step] = next_value_t.item()
                terminated_flags[step] = float(terminated)
                episode_end_flags[step] = float(terminated or truncated)

                global_step += 1
                episode_return += float(reward)
                episode_length += 1
                observation = next_observation

                if terminated or truncated:
                    writer.add_scalar("charts/episodic_return", episode_return, global_step)
                    writer.add_scalar("charts/episodic_length", episode_length, global_step)
                    writer.add_scalar(
                        "charts/success", float(bool(info.get("success", False))), global_step
                    )
                    writer.add_scalar(
                        "charts/ripe_fruits_picked",
                        float(info.get("ripe_fruits_picked", 0)),
                        global_step,
                    )
                    writer.add_scalar(
                        "charts/unripe_fruits_picked",
                        float(info.get("unripe_fruits_picked", 0)),
                        global_step,
                    )
                    if "episode" in info:
                        recorded_return = _scalar(info["episode"]["r"])
                        if not np.isclose(recorded_return, episode_return, rtol=1e-5, atol=1e-5):
                            raise RuntimeError("RecordEpisodeStatistics return disagrees with PPO")
                    print(
                        json.dumps(
                            {
                                "type": "episode",
                                "episode": episode_index,
                                "step": global_step,
                                "return": episode_return,
                                "length": episode_length,
                                "success": bool(info.get("success", False)),
                                "ripe_fruits_picked": int(info.get("ripe_fruits_picked", 0)),
                                "unripe_fruits_picked": int(
                                    info.get("unripe_fruits_picked", 0)
                                ),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    episode_index += 1
                    # Seed only the first reset. Subsequent resets continue the
                    # environment's seeded RNG stream, including domain randomization.
                    observation, _ = env.reset()
                    episode_return = 0.0
                    episode_length = 0

            advantages, returns = compute_gae(
                rewards,
                values,
                bootstrap_values,
                terminated_flags,
                episode_end_flags,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )
            batch_indices = np.arange(steps)
            clip_fractions: list[float] = []
            approximate_kl = torch.zeros((), device=device)
            entropy_loss = torch.zeros((), device=device)
            policy_loss = torch.zeros((), device=device)
            value_loss = torch.zeros((), device=device)

            for _epoch in range(args.update_epochs):
                np.random.shuffle(batch_indices)
                minibatches = np.array_split(
                    batch_indices, min(args.num_minibatches, len(batch_indices))
                )
                for minibatch in minibatches:
                    indices = torch.as_tensor(minibatch, dtype=torch.long)
                    mb_images = images[indices].to(device)
                    mb_states = states[indices].to(device)
                    mb_actions = raw_actions[indices].to(device)
                    mb_old_log_prob = log_probabilities[indices].to(device)
                    mb_advantages = advantages[indices].to(device)
                    mb_returns = returns[indices].to(device)
                    mb_old_values = values[indices].to(device)
                    if args.normalize_advantages:
                        mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                            mb_advantages.std(unbiased=False) + 1e-8
                        )

                    _, new_log_probability, entropy, new_value = model.get_action_and_value(
                        mb_images, mb_states, mb_actions
                    )
                    log_ratio = new_log_probability - mb_old_log_prob
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approximate_kl = ((ratio - 1.0) - log_ratio).mean()
                        clip_fractions.append(
                            float(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())
                        )

                    unclipped_policy_loss = -mb_advantages * ratio
                    clipped_policy_loss = -mb_advantages * torch.clamp(
                        ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef
                    )
                    policy_loss = torch.maximum(
                        unclipped_policy_loss, clipped_policy_loss
                    ).mean()

                    if args.clip_vloss:
                        unclipped_value_loss = (new_value - mb_returns).pow(2)
                        clipped_value = mb_old_values + torch.clamp(
                            new_value - mb_old_values, -args.clip_coef, args.clip_coef
                        )
                        clipped_value_loss = (clipped_value - mb_returns).pow(2)
                        value_loss = 0.5 * torch.maximum(
                            unclipped_value_loss, clipped_value_loss
                        ).mean()
                    else:
                        value_loss = 0.5 * (new_value - mb_returns).pow(2).mean()
                    entropy_loss = entropy.mean()
                    loss = (
                        policy_loss
                        - args.ent_coef * entropy_loss
                        + args.vf_coef * value_loss
                    )

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()

                if args.target_kl is not None and approximate_kl.item() > args.target_kl:
                    break

            returns_np = returns.numpy()
            values_np = values.numpy()
            return_variance = float(np.var(returns_np))
            explained_variance = (
                float("nan")
                if return_variance == 0.0
                else 1.0 - float(np.var(returns_np - values_np)) / return_variance
            )
            elapsed = max(time.perf_counter() - start_time, 1e-9)
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("charts/steps_per_second", global_step / elapsed, global_step)
            writer.add_scalar("losses/policy_loss", policy_loss.item(), global_step)
            writer.add_scalar("losses/value_loss", value_loss.item(), global_step)
            writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
            writer.add_scalar("losses/approximate_kl", approximate_kl.item(), global_step)
            writer.add_scalar(
                "losses/clip_fraction",
                float(np.mean(clip_fractions)) if clip_fractions else 0.0,
                global_step,
            )
            writer.add_scalar("losses/explained_variance", explained_variance, global_step)

            if update % args.save_interval_updates == 0:
                save_checkpoint_atomic(
                    args.checkpoint_out,
                    model=model,
                    optimizer=optimizer,
                    args=args,
                    global_step=global_step,
                    update=update,
                    image_shape=image_shape,
                )

        save_checkpoint_atomic(
            args.checkpoint_out,
            model=model,
            optimizer=optimizer,
            args=args,
            global_step=global_step,
            update=update,
            image_shape=image_shape,
        )
        return args.checkpoint_out
    finally:
        if writer is not None:
            writer.close()
        env.close()


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return value


def _unit_float(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("must be in [0, 1]")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if value <= 0.0 or not math.isfinite(value):
        raise argparse.ArgumentTypeError("must be a finite value greater than zero")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the documented single-environment PPO Fruit Gym baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", type=_non_negative_int, default=Args.seed)
    parser.add_argument("--total-timesteps", type=_positive_int, default=Args.total_timesteps)
    parser.add_argument("--rollout-steps", type=_positive_int, default=Args.rollout_steps)
    parser.add_argument("--num-minibatches", type=_positive_int, default=Args.num_minibatches)
    parser.add_argument("--update-epochs", type=_positive_int, default=Args.update_epochs)
    parser.add_argument("--learning-rate", type=_positive_float, default=Args.learning_rate)
    parser.add_argument("--gamma", type=_unit_float, default=Args.gamma)
    parser.add_argument("--gae-lambda", type=_unit_float, default=Args.gae_lambda)
    parser.add_argument("--clip-coef", type=_positive_float, default=Args.clip_coef)
    parser.add_argument("--ent-coef", type=float, default=Args.ent_coef)
    parser.add_argument("--vf-coef", type=float, default=Args.vf_coef)
    parser.add_argument("--max-grad-norm", type=_positive_float, default=Args.max_grad_norm)
    parser.add_argument("--target-kl", type=_positive_float)
    parser.add_argument(
        "--anneal-lr", action=argparse.BooleanOptionalAction, default=Args.anneal_lr
    )
    parser.add_argument(
        "--clip-vloss", action=argparse.BooleanOptionalAction, default=Args.clip_vloss
    )
    parser.add_argument(
        "--normalize-advantages",
        action=argparse.BooleanOptionalAction,
        default=Args.normalize_advantages,
    )
    parser.add_argument(
        "--torch-deterministic",
        action=argparse.BooleanOptionalAction,
        default=Args.torch_deterministic,
    )
    parser.add_argument("--device", choices=("cpu", "mps"), default=Args.device)
    parser.add_argument("--camera", default=Args.camera)
    parser.add_argument("--resolution", type=_positive_int, default=Args.resolution)
    parser.add_argument("--episode-limit", type=_positive_int, default=Args.episode_limit)
    parser.add_argument("--randomize-domain", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=Args.run_dir)
    parser.add_argument("--checkpoint-out", type=Path, default=Args.checkpoint_out)
    parser.add_argument(
        "--save-interval-updates", type=_positive_int, default=Args.save_interval_updates
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> Args:
    namespace = build_parser().parse_args(argv)
    args = Args(**vars(namespace))
    _validate_args(args)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    checkpoint = train(args)
    print(
        json.dumps(
            {"type": "training_complete", "checkpoint": str(checkpoint)}, sort_keys=True
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
