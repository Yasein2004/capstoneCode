"""The hybrid reward mode: staged plus a progress term that cannot be farmed."""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

import fruit_gym  # noqa: F401 - registers the environments
from fruit_gym.envs import reward as reward_module
from fruit_gym.envs.reward import RewardConfig, _hybrid_phi, init_hybrid_state, reset_staged_state
from student_rl.train_env import REWARD_MODES, TrainEnvConfig

ENV_ID = "PickMultiStrawbHardEnv-v1"
HOLD = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
STEMS = [[0.30, -0.10, 0.80], [0.30, 0.05, 0.80]]


class _Site:
    def __init__(self, pos):
        self.xpos = np.asarray(pos, dtype=float)


def fake_env(tcp, stems=STEMS):
    """Just enough state for _hybrid_phi and init_hybrid_state: fruit ids are indices."""
    site = _Site(tcp)
    geom_xpos = np.asarray(stems, dtype=float).copy()
    env = SimpleNamespace(
        data=SimpleNamespace(site=lambda name: site, geom_xpos=geom_xpos),
        fruit_instances={i: SimpleNamespace(stem_geom=i, fruit_geoms=[i]) for i in range(len(stems))},
        red_blocks=list(range(len(stems))),
        _grasped_pending=set(),
        _ripe_fruits_picked=0,
    )
    reset_staged_state(env)
    init_hybrid_state(env)
    return env, site


def make_env(reward_type="hybrid"):
    # default settling, as in training: with settle_extra_s=0 the arm is still sliding ~1 cm
    return gym.make(ENV_ID, image_obs=False, ee_dof=4, reward_type=reward_type,
                    randomize_domain=False, max_episode_steps=100)


def test_hybrid_is_a_training_mode_with_the_staged_scales_plus_shaping():
    assert "hybrid" in REWARD_MODES
    kwargs = TrainEnvConfig(reward_mode="hybrid").env_kwargs()
    assert kwargs["reward_type"] == "hybrid" and kwargs["use_potential_rewards"] is False
    hybrid, staged = RewardConfig(reward_type="hybrid").scales(), RewardConfig(reward_type="staged").scales()
    assert hybrid.pop("r_shaping") == 100.0
    assert hybrid == staged
    assert "r_shaping" not in RewardConfig().scales()


def test_approaching_pays_and_a_round_trip_earns_nothing():
    env, site = fake_env([0.10, -0.10, 0.80])
    start = _hybrid_phi(env)
    site.xpos[:] = [0.20, -0.10, 0.80]
    closer = _hybrid_phi(env)
    assert closer - start == pytest.approx(0.10, abs=5e-3)  # 10 cm closer = ~+0.1 m of progress
    site.xpos[:] = [0.10, -0.10, 0.80]
    assert _hybrid_phi(env) == pytest.approx(start)  # telescopes: no farming by going back and forth


def test_dragging_the_plant_towards_the_gripper_earns_nothing():
    env, _ = fake_env([0.10, -0.10, 0.80])
    before = _hybrid_phi(env)
    env.data.geom_xpos[:, 0] -= 0.15  # every stem pulled 15 cm towards the TCP
    assert _hybrid_phi(env) == pytest.approx(before)


def test_a_pick_raises_progress_even_though_the_next_stem_is_farther():
    env, site = fake_env(STEMS[0])
    at_stem = _hybrid_phi(env)
    env._grasped_pending.add(0)
    env._ripe_fruits_picked = 1
    after = _hybrid_phi(env)
    gap = np.linalg.norm(np.subtract(STEMS[1], STEMS[0]))
    assert after - at_stem == pytest.approx(reward_module._HYBRID_PICK_M - gap, abs=1e-3)
    assert after > at_stem


def test_progress_is_continuous_across_the_midpoint_between_two_stems():
    env, site = fake_env([0.25, -0.025, 0.80])
    values = []
    for y in np.linspace(-0.029, -0.021, 9):
        site.xpos[1] = y
        values.append(_hybrid_phi(env))
    assert np.max(np.abs(np.diff(values))) < 2e-3


def test_hybrid_rejects_potential_shaping():
    with pytest.raises(ValueError):
        gym.make(ENV_ID, image_obs=False, ee_dof=4, reward_type="hybrid", use_potential_rewards=True).unwrapped


def test_real_env_holding_still_has_no_shaping_and_matches_staged():
    hybrid, staged = make_env("hybrid"), make_env("staged")
    try:
        hybrid.reset(seed=17)
        staged.reset(seed=17)
        assert hybrid.unwrapped._hybrid_stem_rest  # rest positions recorded at reset
        for _ in range(3):
            _, r_h, *_, info_h = hybrid.step(HOLD)
            _, r_s, *_, info_s = staged.step(HOLD)
            assert info_h["r_shaping"] == pytest.approx(0.0, abs=0.02)  # residual sag ~0.1 mm/step
            assert "r_shaping" not in info_s
            assert r_h == pytest.approx(r_s + info_h["r_shaping"], abs=1e-6)
    finally:
        hybrid.close()
        staged.close()


def test_real_env_reset_clears_and_reinitialises_the_hybrid_state():
    env = make_env()
    try:
        env.reset(seed=17)
        state = env.unwrapped
        state._hybrid_prev_phi = 123.0
        env.reset(seed=17)
        assert state._hybrid_prev_phi == pytest.approx(_hybrid_phi(state))
        assert set(state._hybrid_stem_rest) == set(state.red_blocks)
    finally:
        env.close()
