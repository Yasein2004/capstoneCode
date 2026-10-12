from types import SimpleNamespace

import numpy as np
import pytest

from fruit_gym.envs import reward as reward_module
from fruit_gym.envs import pick_multi_strawb_hard as hard_env_module
from fruit_gym.envs.mujoco_utils import (
    snapshot_pending_removals,
    tick_removal_timers,
)
from fruit_gym.envs.reward import RewardConfig, compute_reward


def _removal_env(*, fruit_ids=(7,)):
    model = SimpleNamespace(
        geom_group=np.zeros(3, dtype=np.int32),
        geom_contype=np.ones(3, dtype=np.int32),
        geom_conaffinity=np.ones(3, dtype=np.int32),
        geom_rgba=np.ones((3, 4), dtype=np.float32),
        geom_bodyid=np.ones(3, dtype=np.int32),
        body_geomadr=np.array([0, 0], dtype=np.int32),
        body_geomnum=np.array([0, 3], dtype=np.int32),
        body_parentid=np.array([0, 0], dtype=np.int32),
        nbody=2,
    )
    instance = SimpleNamespace(
        fruit_geoms=[0],
        calyx_geoms=[1],
        stem_geom=2,
    )
    return SimpleNamespace(
        model=model,
        fruit_instances={fruit_id: instance for fruit_id in fruit_ids},
        active_indices=np.array(fruit_ids, dtype=np.int32),
        red_blocks=list(fruit_ids),
        _pending_removals={},
        _grasped_pending=set(fruit_ids),
    )


def _reward_env(delay):
    return SimpleNamespace(
        reward_cfg=RewardConfig(disappear_delay_steps=delay),
        fruit_instances={7: SimpleNamespace(fruit_geoms=[0])},
        data=SimpleNamespace(geom_xpos=np.zeros((1, 3), dtype=np.float64)),
        red_positions={7: np.zeros(3, dtype=np.float64)},
        red_blocks=[7],
        gripper_vec=np.array([0.0]),
        gripper_dict={
            "closing": np.array([1.0]),
            "opening": np.array([-1.0]),
        },
        prev_action=np.zeros(4, dtype=np.float64),
        _pending_removals={},
        _grasped_pending=set(),
        _ripe_fruits_picked=0,
        _unripe_fruits_picked=0,
    )


@pytest.fixture
def successful_grasp(monkeypatch):
    privileged = {
        "min_red_dist": 0.01,
        "radial_dist": 0.0,
        "red_stems_in_box_count": 1,
        "green_stems_in_box_count": 0,
        "collision_detected": False,
        "total_displacement": 0.0,
        "good_grasp": True,
        "bad_grasp": False,
        "grasped_idx": 7,
        "grasped_unripe_idx": None,
    }
    monkeypatch.setattr(
        reward_module,
        "_compute_privileged_info",
        lambda env: dict(privileged),
    )


def test_ripe_grasp_is_credited_only_once(successful_grasp):
    env = _reward_env(delay=2)
    action = np.zeros(4, dtype=np.float64)

    _, first_info = compute_reward(env, action)
    _, repeated_info = compute_reward(env, action)

    assert first_info["r_grasp"] == RewardConfig().scales()["r_grasp"]
    assert repeated_info["r_grasp"] == 0.0
    assert env._ripe_fruits_picked == 1
    assert env._grasped_pending == {7}
    assert env._pending_removals == {7: 2}


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_removal_delay_counts_subsequent_transitions(delay):
    env = _removal_env()

    pending_before = snapshot_pending_removals(env)
    env._pending_removals[7] = delay
    removed = tick_removal_timers(env, pending_before)

    if delay == 0:
        assert removed == (7,)
    else:
        assert removed == ()
        assert env._pending_removals[7] == delay
        for transition in range(1, delay + 1):
            pending_before = snapshot_pending_removals(env)
            removed = tick_removal_timers(env, pending_before)
            if transition < delay:
                assert removed == ()
                assert env._pending_removals[7] == delay - transition
            else:
                assert removed == (7,)

    assert env._pending_removals == {}
    assert env.red_blocks == []
    assert env.active_indices.size == 0
    assert env._grasped_pending == {7}
    np.testing.assert_array_equal(env.model.geom_group, np.full(3, 3))
    np.testing.assert_array_equal(env.model.geom_contype, np.zeros(3))
    np.testing.assert_array_equal(env.model.geom_conaffinity, np.zeros(3))
    np.testing.assert_array_equal(env.model.geom_rgba[:, 3], np.zeros(3))


def test_only_preexisting_removal_timers_are_decremented():
    env = _removal_env(fruit_ids=(7, 8))
    env._pending_removals[7] = 2
    pending_before = snapshot_pending_removals(env)

    env._pending_removals[8] = 2
    removed = tick_removal_timers(env, pending_before)

    assert removed == ()
    assert env._pending_removals == {7: 1, 8: 2}


def test_zero_delay_removal_is_observed_and_terminates_same_transition(monkeypatch):
    env = hard_env_module.PickMultiStrawbHardEnv(
        image_obs=False,
        randomize_domain=False,
        cameras=["wrist1"],
        width=24,
        height=20,
        ee_dof=4,
        disappear_delay_steps=0,
    )
    try:
        env.reset(seed=0)
        fruit_id = env.red_blocks[0]
        env.red_blocks = [fruit_id]
        instance = env.fruit_instances[fruit_id]

        def credit_final_fruit(state, action):
            state._grasped_pending.add(fruit_id)
            state._pending_removals[fruit_id] = 0
            return 8.0, {"r_grasp": 8.0, "success": False}

        def observe_post_removal_state(state):
            geom_ids = [*instance.fruit_geoms, *instance.calyx_geoms, instance.stem_geom]
            return {
                "remaining_ripe": tuple(state.red_blocks),
                "alpha": state.model.geom_rgba[geom_ids, 3].copy(),
                "contype": state.model.geom_contype[geom_ids].copy(),
            }

        monkeypatch.setattr(hard_env_module, "compute_reward", credit_final_fruit)
        monkeypatch.setattr(hard_env_module, "get_obs", observe_post_removal_state)
        monkeypatch.setattr(hard_env_module, "handle_gripper_control", lambda *args: None)
        monkeypatch.setattr(hard_env_module, "run_opspace_substeps", lambda *args, **kwargs: None)

        obs, _, terminated, truncated, info = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )

        assert terminated is True
        assert truncated is False
        assert info["success"] is True
        assert obs["remaining_ripe"] == ()
        np.testing.assert_array_equal(obs["alpha"], np.zeros_like(obs["alpha"]))
        np.testing.assert_array_equal(obs["contype"], np.zeros_like(obs["contype"]))
    finally:
        env.close()
