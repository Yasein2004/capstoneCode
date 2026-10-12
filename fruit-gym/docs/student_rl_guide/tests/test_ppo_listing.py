"""Focused checks for the exact PPO source printed in the student guide."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest


torch = pytest.importorskip("torch")

LISTING = (
    Path(__file__).resolve().parents[1] / "listings" / "cleanrl_ppo_fruit.py"
)


def _load_listing():
    spec = importlib.util.spec_from_file_location("student_guide_cleanrl_ppo_fruit", LISTING)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ppo():
    return _load_listing()


@pytest.fixture
def spaces():
    observation_space = gym.spaces.Dict(
        {
            "image": gym.spaces.Box(0, 255, (84, 84, 3), dtype=np.uint8),
            "state": gym.spaces.Box(-np.inf, np.inf, (18,), dtype=np.float32),
        }
    )
    action_space = gym.spaces.Box(-1.0, 1.0, (5,), dtype=np.float32)
    return observation_space, action_space


def test_encoder_and_losses_have_the_documented_shapes_and_finite_gradients(ppo, spaces):
    observation_space, action_space = spaces
    image_shape, _, _ = ppo.validate_spaces(observation_space, action_space)
    model = ppo.PPOAgent(image_shape)

    assert model.actor_encoder is not model.critic_encoder
    assert model.actor_encoder.image_projection[1].out_features == 256
    assert model.actor_encoder.state_projection[1].out_features == 64
    assert model.actor_encoder.fusion[0].in_features == 320
    assert model.actor_encoder.fusion[0].out_features == 256

    image = torch.randint(0, 256, (3, 84, 84, 3), dtype=torch.uint8)
    state = torch.randn(3, 18)
    action, log_probability, entropy, value = model.get_action_and_value(image, state)
    assert action.shape == (3, 5)
    assert log_probability.shape == entropy.shape == value.shape == (3,)
    loss = -(log_probability.mean() + 0.01 * entropy.mean()) + value.square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.all(torch.isfinite(gradient)) for gradient in gradients)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="PyTorch MPS is unavailable")
def test_mps_forward_and_backward(ppo):
    device = torch.device("mps")
    model = ppo.PPOAgent((84, 84, 3)).to(device)
    image = torch.zeros((2, 84, 84, 3), dtype=torch.uint8, device=device)
    state = torch.zeros((2, 18), dtype=torch.float32, device=device)
    _, log_probability, entropy, value = model.get_action_and_value(image, state)
    loss = -log_probability.mean() - 0.01 * entropy.mean() + value.square().mean()
    assert torch.isfinite(loss).item()
    loss.backward()


def test_gae_bootstraps_truncation_but_stops_the_trace(ppo):
    rewards = torch.tensor([1.0, 2.0, 3.0])
    values = torch.tensor([10.0, 20.0, 30.0])
    next_values = torch.tensor([20.0, 30.0, 40.0])
    terminated = torch.tensor([0.0, 0.0, 1.0])
    episode_ends = torch.tensor([0.0, 1.0, 1.0])

    advantages, returns = ppo.compute_gae(
        rewards,
        values,
        next_values,
        terminated,
        episode_ends,
        gamma=0.9,
        gae_lambda=0.8,
    )

    # Step 1 is truncated: delta = 2 + 0.9(30) - 20 = 9, but it does
    # not receive step 2's advantage because the episode ended.
    torch.testing.assert_close(advantages, torch.tensor([15.48, 9.0, -27.0]))
    torch.testing.assert_close(returns, advantages + values)

    terminated_at_step_one = terminated.clone()
    terminated_at_step_one[1] = 1.0
    terminal_advantages, _ = ppo.compute_gae(
        rewards,
        values,
        next_values,
        terminated_at_step_one,
        episode_ends,
        gamma=0.9,
        gae_lambda=0.8,
    )
    assert terminal_advantages[1].item() == pytest.approx(-18.0)


def test_negative_stride_renderer_image_becomes_torch_compatible(ppo):
    image = np.zeros((84, 84, 3), dtype=np.uint8)[::-1]
    assert image.strides[0] < 0
    image_array, _ = ppo.observation_arrays(
        {"image": image, "state": np.zeros(18, dtype=np.float32)}, (84, 84, 3)
    )
    assert image_array.flags.c_contiguous
    assert torch.from_numpy(image_array).shape == (84, 84, 3)


def test_checkpoint_round_trip_and_evaluator_actions(ppo, spaces, tmp_path):
    observation_space, action_space = spaces
    model = ppo.PPOAgent((84, 84, 3))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    checkpoint = tmp_path / "nested" / "ppo.pt"
    args = ppo.Args(
        total_timesteps=2,
        rollout_steps=2,
        num_minibatches=1,
        update_epochs=1,
        run_dir=tmp_path / "runs",
        checkpoint_out=checkpoint,
    )
    ppo.save_checkpoint_atomic(
        checkpoint,
        model=model,
        optimizer=optimizer,
        args=args,
        global_step=2,
        update=1,
        image_shape=(84, 84, 3),
    )
    assert checkpoint.is_file()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["cleanrl_reference_commit"] == ppo.CLEANRL_REFERENCE_COMMIT
    assert payload["fruit_gym_reference_commit"] == ppo.FRUIT_GYM_REFERENCE_COMMIT
    assert payload["global_step"] == 2
    assert "torch_cpu" in payload["rng_state"]
    if torch.backends.mps.is_available():
        assert "torch_mps" in payload["rng_state"]
    assert not list(checkpoint.parent.glob("*.tmp"))

    agent = ppo.create_agent(observation_space, action_space, 17, checkpoint=checkpoint)
    observation = {
        "image": np.zeros((84, 84, 3), dtype=np.uint8),
        "state": np.zeros(18, dtype=np.float32),
    }
    agent.reset()
    for deterministic in (True, False):
        action = agent.act(observation, deterministic=deterministic)
        assert action.shape == (5,)
        assert action.dtype == np.float32
        assert np.all(np.isfinite(action))
        assert np.all(action >= -1.0) and np.all(action <= 1.0)


def test_clear_failures_for_invalid_contracts_and_checkpoint(ppo, spaces, tmp_path):
    observation_space, action_space = spaces
    wrong_state_space = gym.spaces.Dict(
        {
            "image": observation_space["image"],
            "state": gym.spaces.Box(-np.inf, np.inf, (17,), dtype=np.float32),
        }
    )
    with pytest.raises(ValueError, match="state observations"):
        ppo.validate_spaces(wrong_state_space, action_space)
    float64_action_space = gym.spaces.Box(-1.0, 1.0, (5,), dtype=np.float64)
    with pytest.raises(ValueError, match="action_space must have dtype float32"):
        ppo.validate_spaces(observation_space, float64_action_space)
    with pytest.raises(ValueError, match="checkpoint does not exist"):
        ppo.create_agent(observation_space, action_space, 17, tmp_path / "missing.pt")


class _TinyEnv(gym.Env):
    """Fast deterministic environment for one collection-and-update smoke test."""

    metadata = {}

    def __init__(self):
        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(0, 255, (84, 84, 3), dtype=np.uint8),
                "state": gym.spaces.Box(-np.inf, np.inf, (18,), dtype=np.float32),
            }
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (5,), dtype=np.float32)
        self.steps = 0
        self.closed = False
        self.reset_seeds = []

    def _observation(self):
        return {
            "image": np.full((84, 84, 3), self.steps, dtype=np.uint8),
            "state": np.full(18, self.steps, dtype=np.float32),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.reset_seeds.append(seed)
        self.steps = 0
        return self._observation(), {}

    def step(self, action):
        assert self.action_space.contains(action)
        self.steps += 1
        truncated = self.steps == 2
        info = {}
        if truncated:
            info.update(
                {
                    "success": False,
                    "ripe_fruits_picked": 0,
                    "unripe_fruits_picked": 0,
                    "episode": {"r": np.float32(2.0), "l": np.int32(2)},
                }
            )
        return self._observation(), 1.0, False, truncated, info

    def close(self):
        self.closed = True


def test_four_step_cpu_training_smoke(ppo, monkeypatch, tmp_path):
    pytest.importorskip("tensorboard")
    environment = _TinyEnv()
    monkeypatch.setattr(ppo, "make_env", lambda _config: environment)
    checkpoint = tmp_path / "ppo-smoke.pt"
    result = ppo.train(
        ppo.Args(
            total_timesteps=4,
            rollout_steps=4,
            num_minibatches=2,
            update_epochs=1,
            episode_limit=2,
            run_dir=tmp_path / "runs",
            checkpoint_out=checkpoint,
            save_interval_updates=1,
        )
    )
    assert result == checkpoint
    assert checkpoint.is_file()
    assert environment.closed
    assert environment.reset_seeds == [17, None, None]
