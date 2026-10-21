import hashlib
import math
import warnings

import gymnasium as gym
import numpy as np
import pytest

import fruit_gym  # noqa: F401 - registers the environments


def make_env(**kwargs):
    defaults = {
        "image_obs": False,
        "cameras": ["wrist1"],
        "width": 24,
        "height": 20,
        "render_mode": "rgb_array",
    }
    defaults.update(kwargs)
    return gym.make("PickMultiStrawbHardEnv-v1", **defaults)


def scene_fingerprint(env) -> str:
    env = env.unwrapped
    parts = [env.model.names]
    for array in (
        env.model.body_pos,
        env.model.body_quat,
        env.model.geom_matid,
        env.model.mesh_vert,
    ):
        parts.append(np.ascontiguousarray(array).tobytes())
    return hashlib.sha256(b"".join(parts)).hexdigest()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"control_dt": 0}, "control_dt"),
        ({"physics_dt": -0.001}, "physics_dt"),
        ({"control_dt": 0.05, "physics_dt": 0.003}, "integer multiple"),
        ({"ee_dof": 5}, "ee_dof"),
        ({"disappear_delay_steps": -1}, "disappear_delay_steps"),
        ({"disappear_delay_steps": 1.5}, "disappear_delay_steps"),
    ],
)
def test_constructor_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        make_env(**kwargs)


def test_deterministic_scene_and_complete_reset_isolation():
    env = make_env(randomize_domain=False)
    try:
        obs, _ = env.reset(seed=1)
        first = scene_fingerprint(env)
        assert env.observation_space.contains(obs)
        assert len(env.unwrapped.fruit_instances) > 1
        assert env.unwrapped.red_blocks
        assert env.unwrapped.stem_to_fruit
        for stem_id, fruit_id in env.unwrapped.stem_to_fruit.items():
            assert 0 <= stem_id < env.unwrapped.model.ngeom
            assert fruit_id in env.unwrapped.fruit_instances

        action = np.zeros(env.action_space.shape, dtype=np.float32)
        _, reward, terminated, truncated, _ = env.step(action)
        assert math.isfinite(reward)
        assert not terminated
        assert not truncated

        state = env.unwrapped
        state.prev_action[:] = 1
        state.prev_grasp = 1.0
        state._pending_removals[99] = 4
        state._grasped_pending.add(99)
        state._grasped_unripe_pending = {100}
        state._ripe_fruits_picked = 3
        state._unripe_fruits_picked = 2
        state._prev_phi_red = 1.0
        state._prev_phi_align = 2.0
        state._prev_phi_inbox = 3.0
        state.current_privileged_info = {"stale": True}

        obs, _ = env.reset(seed=999)
        assert scene_fingerprint(env) == first
        assert env.observation_space.contains(obs)
        assert np.array_equal(state.prev_action, np.zeros(state.action_space.shape))
        assert state.prev_grasp == 0.0
        assert state.prev_grasp_time <= state.data.time - state.gripper_sleep
        assert state._pending_removals == {}
        assert state._grasped_pending == set()
        assert state._grasped_unripe_pending == set()
        assert state._ripe_fruits_picked == 0
        assert state._unripe_fruits_picked == 0
        assert state._prev_phi_red == state._prev_phi_align == state._prev_phi_inbox == 0.0
        assert state.current_privileged_info is None
        assert state.pos_scale == state._base_pos_scale
        assert state.rot_scale == state._base_rot_scale
    finally:
        env.close()


def test_seeded_randomized_scene_is_repeatable():
    env = make_env(randomize_domain=True)
    try:
        env.reset(seed=123)
        first = scene_fingerprint(env)
        env.reset(seed=123)
        assert scene_fingerprint(env) == first
        env.reset(seed=124)
        assert scene_fingerprint(env) != first
    finally:
        env.close()


def test_timing_is_restored_after_recompile_and_step_is_exact():
    env = make_env(randomize_domain=False, control_dt=0.024, physics_dt=0.004)
    try:
        env.reset(seed=0)
        state = env.unwrapped
        assert state.model.opt.timestep == pytest.approx(0.004)
        assert state.dt == pytest.approx(0.024)
        start = state.data.time
        env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        assert state.data.time - start == pytest.approx(0.024)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("render_mode", "expected_shape"),
    [("rgb_array", (20, 24, 3)), ("depth_array", (20, 24))],
)
def test_one_renderer_handles_two_cameras_and_close_is_idempotent(render_mode, expected_shape):
    env = make_env(
        image_obs=True,
        randomize_domain=False,
        cameras=["wrist1", "wrist2"],
        render_mode=render_mode,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            obs, _ = env.reset(seed=0)
            renderer = env.unwrapped.mujoco_renderer
            assert obs["images"]["wrist1"].shape == (20, 24, 3)
            assert obs["images"]["wrist2"].shape == (20, 24, 3)
            rendered = env.render()
            assert rendered.shape == expected_shape
            assert rendered.dtype == (np.uint8 if render_mode == "rgb_array" else np.float32)
            assert np.all(np.isfinite(rendered))
            env.reset(seed=1)
            # The renderer (and its OpenGL context) is intentionally reused across
            # resets; only its model/data pointers and GPU assets are refreshed.
            state = env.unwrapped
            assert state.mujoco_renderer is renderer
            assert renderer.model is state.model
            assert renderer.data is state.data
            assert renderer._viewers
            for viewer in renderer._viewers.values():
                assert viewer.model is state.model
                assert viewer.data is state.data
    finally:
        env.close()
        env.close()


def test_gripper_accepts_first_close_command_after_reset():
    env = make_env(randomize_domain=False)
    try:
        env.reset(seed=0)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        action[-1] = 1.0
        env.step(action)
        assert env.unwrapped.gripper_state == 1
        assert np.array_equal(
            env.unwrapped.gripper_vec,
            env.unwrapped.gripper_dict["closing"],
        )
    finally:
        env.close()
