"""Focused checks for the exact SAC program printed in the student guide."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest


torch = pytest.importorskip("torch")
LISTING = Path(__file__).parents[1] / "listings" / "cleanrl_sac_fruit.py"
SPEC = importlib.util.spec_from_file_location("student_guide_sac_listing", LISTING)
assert SPEC is not None and SPEC.loader is not None
sac = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sac
SPEC.loader.exec_module(sac)


def spaces():
    observation_space = gym.spaces.Dict(
        {
            "image": gym.spaces.Box(0, 255, shape=(84, 84, 3), dtype=np.uint8),
            "state": gym.spaces.Box(
                -np.inf, np.inf, shape=(18,), dtype=np.float32
            ),
        }
    )
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
    return observation_space, action_space


def observation(value: int = 0):
    return {
        "image": np.full((84, 84, 3), value, dtype=np.uint8),
        "state": np.linspace(-1.0, 1.0, 18, dtype=np.float32),
    }


def test_actor_critics_and_plugin_shapes_are_finite():
    observation_space, action_space = spaces()
    spec = sac.validate_spaces(observation_space, action_space)
    image, state = sac.observation_to_tensors(
        observation(), spec, torch.device("cpu")
    )
    actor = sac.Actor(spec)
    q1 = sac.SoftQNetwork(spec)
    q2 = sac.SoftQNetwork(spec)
    assert actor.encoder.image_projection[0].out_features == 256
    assert actor.encoder.state_encoder[1].out_features == 64
    assert isinstance(actor.encoder.state_encoder[2], torch.nn.Tanh)
    assert actor.encoder.fusion[0].in_features == 320
    assert actor.encoder.fusion[0].out_features == 256
    assert isinstance(actor.encoder.fusion[1], torch.nn.Tanh)
    assert not hasattr(actor, "trunk")
    action, log_probability, mean = actor.sample(image, state)

    assert action.shape == mean.shape == (1, 5)
    assert log_probability.shape == (1, 1)
    assert q1(image, state, action).shape == (1, 1)
    assert q2(image, state, action).shape == (1, 1)
    assert torch.isfinite(action).all()
    assert torch.isfinite(log_probability).all()
    assert torch.all(action >= -1.0) and torch.all(action <= 1.0)

    agent = sac.create_agent(observation_space, action_space, seed=7)
    deterministic = agent.act(observation(), deterministic=True)
    stochastic = agent.act(observation(), deterministic=False)
    assert deterministic.shape == stochastic.shape == (5,)
    assert deterministic.dtype == stochastic.dtype == np.float32
    assert np.all(np.isfinite(deterministic)) and np.all(np.isfinite(stochastic))


def test_one_critic_actor_temperature_and_target_update_is_finite():
    observation_space, action_space = spaces()
    spec = sac.validate_spaces(observation_space, action_space)
    replay = sac.ReplayBuffer(capacity=2, spec=spec, seed=2)
    replay.add(
        observation(1), observation(2), np.zeros(5, np.float32), 0.25, False
    )
    replay.add(
        observation(3), observation(4), np.ones(5, np.float32), -0.25, True
    )
    batch = replay.sample(2, torch.device("cpu"))
    actor = sac.Actor(spec)
    q1 = sac.SoftQNetwork(spec)
    q2 = sac.SoftQNetwork(spec)
    q1_target = sac.SoftQNetwork(spec)
    q2_target = sac.SoftQNetwork(spec)
    q1_target.load_state_dict(q1.state_dict())
    q2_target.load_state_dict(q2.state_dict())
    q_optimizer = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()))
    actor_optimizer = torch.optim.Adam(actor.parameters())
    log_alpha = torch.zeros(1, requires_grad=True)
    alpha_optimizer = torch.optim.Adam([log_alpha])

    with torch.no_grad():
        next_action, next_log_probability, _ = actor.sample(
            batch.next_images, batch.next_states
        )
        next_q = torch.minimum(
            q1_target(batch.next_images, batch.next_states, next_action),
            q2_target(batch.next_images, batch.next_states, next_action),
        )
        target = sac.compute_bellman_target(
            batch.rewards,
            batch.terminated,
            next_q,
            next_log_probability,
            log_alpha.exp(),
            0.99,
        )
    q_loss = torch.nn.functional.mse_loss(
        q1(batch.images, batch.states, batch.actions), target
    ) + torch.nn.functional.mse_loss(
        q2(batch.images, batch.states, batch.actions), target
    )
    q_optimizer.zero_grad()
    q_loss.backward()
    q_optimizer.step()

    sampled_action, log_probability, _ = actor.sample(batch.images, batch.states)
    policy_q = torch.minimum(
        q1(batch.images, batch.states, sampled_action),
        q2(batch.images, batch.states, sampled_action),
    )
    actor_loss = (log_alpha.exp().detach() * log_probability - policy_q).mean()
    actor_optimizer.zero_grad()
    actor_loss.backward()
    actor_optimizer.step()

    alpha_loss = -(log_alpha.exp() * (log_probability + -5.0).detach()).mean()
    alpha_optimizer.zero_grad()
    alpha_loss.backward()
    alpha_optimizer.step()
    with torch.no_grad():
        for source, target_parameter in zip(
            q1.parameters(), q1_target.parameters(), strict=True
        ):
            target_parameter.lerp_(source, 0.005)

    assert torch.isfinite(q_loss)
    assert torch.isfinite(actor_loss)
    assert torch.isfinite(alpha_loss)
    assert torch.isfinite(log_alpha)


def test_replay_uses_uint8_images_and_true_termination_only():
    observation_space, action_space = spaces()
    spec = sac.validate_spaces(observation_space, action_space)
    replay = sac.ReplayBuffer(capacity=3, spec=spec, seed=1)
    replay.add(
        observation(1), observation(2), np.zeros(5, np.float32), 1.5, False
    )
    replay.add(
        observation(3), observation(4), np.ones(5, np.float32), -0.5, True
    )
    batch = replay.sample(2, torch.device("cpu"))

    assert replay.images.dtype == replay.next_images.dtype == np.uint8
    assert batch.images.shape == batch.next_images.shape == (2, 3, 84, 84)
    assert batch.states.shape == batch.next_states.shape == (2, 18)
    assert set(replay.terminated[: replay.size].flatten().tolist()) == {0.0, 1.0}
    assert replay.image_storage_bytes == 2 * 3 * 84 * 84 * 3
    assert sac.replay_image_memory_gib(20_000) == pytest.approx(0.78856945)


def test_bellman_target_bootstraps_truncations_but_not_terminations():
    rewards = torch.tensor([[2.0], [2.0]])
    # The first transition represents a truncation: terminated remains zero.
    terminated = torch.tensor([[0.0], [1.0]])
    target = sac.compute_bellman_target(
        rewards,
        terminated,
        next_q=torch.tensor([[10.0], [10.0]]),
        next_log_probability=torch.tensor([[-1.0], [-1.0]]),
        alpha=0.2,
        gamma=0.9,
    )
    assert target[0].item() == pytest.approx(2.0 + 0.9 * 10.2)
    assert target[1].item() == pytest.approx(2.0)


def test_space_and_observation_validation_is_strict():
    observation_space, action_space = spaces()
    bad_observation_space = gym.spaces.Dict(
        {
            "image": observation_space["image"],
            "state": observation_space["state"],
            "priv_state": gym.spaces.Box(-1.0, 1.0, (1,), np.float32),
        }
    )
    with pytest.raises(ValueError, match="exactly"):
        sac.validate_spaces(bad_observation_space, action_space)

    spec = sac.validate_spaces(observation_space, action_space)
    wrong_dtype = observation()
    wrong_dtype["image"] = wrong_dtype["image"].astype(np.float32)
    with pytest.raises(ValueError, match="dtype uint8"):
        sac.validate_observation(wrong_dtype, spec)

    defaults = sac.TrainConfig()
    assert defaults.total_timesteps == 1_000_000
    assert defaults.alpha_lr == defaults.q_lr == pytest.approx(1e-3)


def test_checkpoint_round_trip_loads_evaluator_actor(tmp_path):
    observation_space, action_space = spaces()
    spec = sac.validate_spaces(observation_space, action_space)
    actor = sac.Actor(spec)
    q1 = sac.SoftQNetwork(spec)
    q2 = sac.SoftQNetwork(spec)
    q1_target = sac.SoftQNetwork(spec)
    q2_target = sac.SoftQNetwork(spec)
    actor_optimizer = torch.optim.Adam(actor.parameters())
    q_optimizer = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()))
    config = sac.TrainConfig(total_timesteps=1, replay_size=1, batch_size=1)
    payload = sac.build_checkpoint(
        actor=actor,
        q1=q1,
        q2=q2,
        q1_target=q1_target,
        q2_target=q2_target,
        actor_optimizer=actor_optimizer,
        q_optimizer=q_optimizer,
        alpha_optimizer=None,
        log_alpha=None,
        alpha=0.2,
        config=config,
        spec=spec,
        global_step=1,
        device=torch.device("cpu"),
    )
    checkpoint = sac.atomic_torch_save(payload, tmp_path / "sac.pt")
    loaded = sac.create_agent(
        observation_space, action_space, seed=17, checkpoint=checkpoint
    )
    assert loaded.act(observation(), deterministic=True).shape == (5,)
    restored = torch.load(checkpoint, weights_only=False)
    assert restored["replay_buffer_included"] is False
    assert "exact SAC training cannot resume" in restored["resume_limitation"]


def test_invalid_checkpoint_is_rejected(tmp_path):
    observation_space, action_space = spaces()
    wrong_algorithm = tmp_path / "ppo.pt"
    torch.save(
        {"format_version": sac.CHECKPOINT_FORMAT, "algorithm": "ppo"},
        wrong_algorithm,
    )
    with pytest.raises(ValueError, match="not a Fruit Gym SAC"):
        sac.create_agent(
            observation_space, action_space, seed=17, checkpoint=wrong_algorithm
        )

    missing_actor = tmp_path / "missing_actor.pt"
    torch.save(
        {"format_version": sac.CHECKPOINT_FORMAT, "algorithm": "sac"},
        missing_actor,
    )
    with pytest.raises(ValueError, match="missing actor_state_dict"):
        sac.create_agent(
            observation_space, action_space, seed=17, checkpoint=missing_actor
        )
