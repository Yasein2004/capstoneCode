"""The staged reward mode: a pick always pays, and contact can never cancel it."""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

import fruit_gym  # noqa: F401 - registers the environments
from fruit_gym.envs import reward as reward_module
from fruit_gym.envs.reward import RewardConfig, _staged_progress, _staged_terms, reset_staged_state
from student_rl.train_env import REWARD_MODES, TrainEnvConfig

ENV_ID = "PickMultiStrawbHardEnv-v1"
HOLD = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)


def make_staged_env():
    return gym.make(
        ENV_ID,
        image_obs=False,
        ee_dof=4,
        reward_type="staged",
        randomize_domain=False,
        settle_extra_s=0.0,
        max_episode_steps=100,
    )


class _Site:
    def __init__(self, pos):
        self.xpos = np.asarray(pos, dtype=float)
        self.xmat = np.eye(3).ravel()


def fake_env(tcp, stems):
    """Minimal state for the geometry helpers: fruit ids are the indices of `stems`."""
    sites = {
        "long_pinch": _Site(tcp),
        "pinch": _Site(tcp),
        "left_pinch": _Site(np.asarray(tcp) + [0.0, 0.004, 0.0]),
        "right_pinch": _Site(np.asarray(tcp) - [0.0, 0.004, 0.0]),
    }
    instances = {
        i: SimpleNamespace(stem_geom=i, fruit_geoms=[100 + i]) for i in range(len(stems))
    }
    geom_xpos = np.zeros((101 + len(stems), 3))
    geom_xpos[: len(stems)] = stems
    geom_xpos[100 : 100 + len(stems)] = stems
    return SimpleNamespace(
        data=SimpleNamespace(site=lambda name: sites[name], geom_xpos=geom_xpos),
        fruit_instances=instances,
        red_blocks=list(range(len(stems))),
        green_blocks=[],
        red_positions={i: np.array(s, dtype=float) for i, s in enumerate(stems)},
        green_positions={},
        _grasped_pending=set(),
    )


def privileged(**overrides):
    base = dict(
        collision_detected=False,
        touched_fruit_geoms=(),
        held_fruit_ids=frozenset(),
        green_stems_in_box_count=0,
    )
    base.update(overrides)
    return base


def test_staged_is_a_training_mode_and_old_modes_keep_their_kwargs():
    assert "staged" in REWARD_MODES
    staged = TrainEnvConfig(reward_mode="staged").env_kwargs()
    assert staged["reward_type"] == "staged"
    assert staged["use_potential_rewards"] is False
    for mode, potential in (("dense", False), ("potential", True)):
        kwargs = TrainEnvConfig(reward_mode=mode).env_kwargs()
        assert kwargs["reward_type"] == "dense"
        assert kwargs["use_potential_rewards"] is potential


def test_old_mode_scales_are_unchanged():
    assert "contact_budget" not in RewardConfig().scales()
    assert "contact_budget" not in RewardConfig(use_potential_rewards=True).scales()
    assert RewardConfig().scales()["r_red"] == 4.0
    assert RewardConfig(use_potential_rewards=True).scales()["r_red"] == 100.0


def test_staged_scales_keep_the_ordering_guarantees():
    s = RewardConfig(reward_type="staged").scales()
    refund = s["r_red"] + s["r_alignment"] + s["r_in_box"]
    contact = s["r_col"] + s["r_dist"] + s["r_green_in_box_penalty"]
    assert "contact_budget" not in s
    assert refund + contact < s["r_alive"]  # a pick pays even with contact at its worst
    assert contact / (1.0 - 0.99) < s["r_grasp"]  # contact cannot cancel a pick


def test_progress_is_continuous_across_the_midpoint_between_two_stems():
    stems = [[0.3, -0.1, 0.8], [0.3, 0.1, 0.8]]
    values = []
    for y in np.linspace(-0.004, 0.004, 9):
        env = fake_env([0.25, y, 0.8], stems)
        reach, align, _, _ = _staged_progress(env, privileged(), [0, 1])
        values.append(reach + align)
    assert np.max(np.abs(np.diff(values))) < 1e-3


def scaled_total(terms, scales):
    return sum(value * scales[key] for key, value in terms.items())


def test_contact_cost_is_the_same_every_step_with_no_hidden_budget():
    stems = [[0.3, -0.1, 0.8], [0.3, 0.1, 0.8]]
    env = fake_env([0.1, 0.0, 0.8], stems)
    reset_staged_state(env)
    scales = RewardConfig(reward_type="staged").scales()
    # a finger on a berry that is not the nearest ripe fruit
    priv = privileged(collision_detected=True, touched_fruit_geoms=(101,))
    env.red_positions[1] = np.array(stems[1]) + 1.0  # neighbour displaced: r_dist saturated

    totals = {scaled_total(_staged_terms(env, priv, close_issued=False), scales) for _ in range(600)}
    assert len(totals) == 1


def test_a_credit_raises_the_reward_even_with_persistent_contact():
    stems = [[0.3, -0.1, 0.8], [0.3, 0.1, 0.8], [0.6, 0.3, 0.8]]
    env = fake_env(stems[0], stems)
    reset_staged_state(env)
    scales = RewardConfig(reward_type="staged").scales()
    priv = privileged(collision_detected=True, touched_fruit_geoms=(102,))
    env.red_positions[2] = np.array(stems[2]) + 1.0  # a third fruit stays displaced

    before = scaled_total(_staged_terms(env, priv, close_issued=False), scales)
    env._grasped_pending.add(0)
    after = scaled_total(_staged_terms(env, priv, close_issued=False), scales)
    assert after > before


def test_touching_only_the_target_berry_has_a_short_grace_period_per_fruit():
    stems = [[0.3, -0.1, 0.8], [0.3, 0.1, 0.8]]
    env = fake_env([0.28, -0.1, 0.8], stems)
    reset_staged_state(env)
    priv = privileged(collision_detected=True, touched_fruit_geoms=(100,))  # berry of fruit 0
    charged = [
        _staged_terms(env, priv, close_issued=False)["r_col"]
        for _ in range(reward_module._STAGED_TARGET_GRACE + 1)
    ]
    assert all(c == 0.0 for c in charged[:-1])
    assert charged[-1] < 0.0

    # using up the grace on fruit 0 leaves the grace of fruit 1 intact
    env.data.site("long_pinch").xpos[:] = [0.28, 0.1, 0.8]
    priv = privileged(collision_detected=True, touched_fruit_geoms=(101,))
    assert _staged_terms(env, priv, close_issued=False)["r_col"] == 0.0


def test_close_bonus_needs_the_stem_in_the_box_and_is_paid_once_per_fruit():
    stems = [[0.3, 0.0, 0.8], [0.6, 0.3, 0.8]]

    far = fake_env([0.1, 0.0, 0.8], stems)
    reset_staged_state(far)
    assert _staged_terms(far, privileged(), close_issued=True)["r_attempt_close"] == 0.0

    env = fake_env(stems[0], stems)
    reset_staged_state(env)
    paid = [_staged_terms(env, privileged(), close_issued=True)["r_attempt_close"] for _ in range(3)]
    assert paid == [1.0, 0.0, 0.0]

    # a close on a second stem still pays its own bonus, with no pick in between
    for name in ("long_pinch", "pinch"):
        env.data.site(name).xpos[:] = stems[1]
    env.data.site("left_pinch").xpos[:] = np.asarray(stems[1]) + [0.0, 0.004, 0.0]
    env.data.site("right_pinch").xpos[:] = np.asarray(stems[1]) - [0.0, 0.004, 0.0]
    assert _staged_terms(env, privileged(), close_issued=True)["r_attempt_close"] == 1.0


def test_a_stem_whose_berry_is_past_the_credit_gate_earns_no_box_or_close_reward():
    stems = [[0.3, 0.0, 0.8], [0.6, 0.3, 0.8]]
    env = fake_env(stems[0], stems)
    reset_staged_state(env)
    env.red_positions[0] = np.array(stems[0]) + [reward_module._STAGED_CREDIT_GATE + 0.01, 0.0, 0.0]
    terms = _staged_terms(env, privileged(), close_issued=True)
    assert terms["r_in_box"] == 0.0
    assert terms["r_attempt_close"] == 0.0


def test_staged_rejects_potential_shaping():
    with pytest.raises(ValueError):
        gym.make(ENV_ID, image_obs=False, ee_dof=4, reward_type="staged", use_potential_rewards=True).unwrapped


def test_real_env_idle_is_negative_and_a_credit_raises_the_step_reward():
    env = make_staged_env()
    try:
        env.reset(seed=17)
        state = env.unwrapped
        n = len(state.red_blocks)
        scale = state.reward_cfg.scales()["r_alive"]

        _, before, *_, info = env.step(HOLD)
        assert before < 0.0
        assert info["r_alive"] == pytest.approx(-scale * n)

        fid = state.red_blocks[0]
        state._grasped_pending.add(fid)
        state._pending_removals = {fid: 2}
        _, after, *_, info = env.step(HOLD)
        assert info["r_alive"] == pytest.approx(-scale * (n - 1))
        assert after > before
    finally:
        env.close()


def test_real_env_ends_when_the_last_fruit_is_removed_with_no_penalty():
    env = make_staged_env()
    try:
        env.reset(seed=17)
        state = env.unwrapped
        for fid in list(state.red_blocks):
            state._grasped_pending.add(fid)
        state._pending_removals = {fid: 1 for fid in state.red_blocks}
        reward, terminated = None, False
        for _ in range(3):
            _, reward, terminated, _, info = env.step(HOLD)
            assert info["r_alive"] == 0.0
            if terminated:
                break
        assert terminated
        assert reward >= -0.05  # no step cost is left, only small contact/action terms
    finally:
        env.close()


def test_reset_clears_the_per_target_state():
    env = make_staged_env()
    try:
        env.reset(seed=17)
        state = env.unwrapped
        state._staged_target_contact_steps = {state.red_blocks[0]: 7}
        state._staged_close_paid = {state.red_blocks[0]}
        env.reset(seed=17)
        assert state._staged_target_contact_steps == {}
        assert state._staged_close_paid == set()
        held = reward_module._compute_privileged_info(state)["held_fruit_ids"]
        assert isinstance(held, tuple)  # the privileged dict stays JSON-serializable
    finally:
        env.close()
