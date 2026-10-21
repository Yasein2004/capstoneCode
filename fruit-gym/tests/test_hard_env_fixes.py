"""Regression tests for the PickMultiStrawbHardEnv-v1 fixes.

E1 stale GPU assets after reset, E2 OpenGL context binding with several envs,
E3 fruit reference snapshot taken after the vines settle, E4 reward fixes,
E5 light position offset, E6 MuJoCo arena size, E7 reset retry cap.
"""
import copy
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import mujoco
import numpy as np
import pytest

import fruit_gym  # noqa: F401 - registers the environments
from fruit_gym.envs import reward as reward_module
from fruit_gym.envs.reward import RewardConfig, compute_reward
from fruit_gym.randomisers.lighting import LightingRandomiser

SCENE_XML = Path(fruit_gym.__file__).parent / "envs" / "xmls" / "scene.xml"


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


def render_with_fresh_context(state, camera_name, viewer_key="rgb_array"):
    """Render `camera_name` with a freshly built MjrContext of the current model.

    The context is built in the OpenGL context of the env's `viewer_key` viewer
    and swapped in only for this render.
    """
    viewer = state.mujoco_renderer._get_viewer(viewer_key)
    viewer.make_context_current()
    reference = mujoco.MjrContext(state.model, mujoco.mjtFontScale.mjFONTSCALE_150)
    original = viewer.con
    viewer.con = reference
    try:
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, reference)
        camera_id = mujoco.mj_name2id(state.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        return viewer.render("rgb_array", camera_id=camera_id)
    finally:
        viewer.con = original
        viewer._set_mujoco_buffer()
        reference.free()


def shaping_potential(state):
    """Scaled potential Phi(s) used by the potential-mode shaping terms."""
    scales = state.reward_cfg.scales()
    priv = reward_module.get_privileged_info(state)
    return (
        scales["r_red"] * reward_module._phi_red(priv)
        + scales["r_alignment"] * reward_module._phi_align(priv)
        + scales["r_in_box"] * reward_module._phi_inbox(priv)
    )


def shaping_reward(info):
    return info["r_red"] + info["r_alignment"] + info["r_in_box"]


# ---------------------------------------------------------------------------
# E1: GPU meshes/textures follow the recompiled model
# ---------------------------------------------------------------------------

def test_randomized_resets_render_like_a_fresh_context():
    # Seeds whose scenes visibly differ from the first compiled model; with the
    # re-upload disabled 7-22 % of the 64x64 wrist pixels were wrong.
    env = make_env(
        image_obs=True,
        randomize_domain=True,
        width=64,
        height=64,
        settle_extra_s=0.0,
    )
    try:
        state = env.unwrapped
        for seed in (0, 2, 3):
            obs, _ = env.reset(seed=seed)
            image = obs["images"]["wrist1"]
            reference = render_with_fresh_context(state, "wrist1")
            np.testing.assert_array_equal(image, reference, err_msg=f"seed {seed}")
            # The env context is untouched by the reference render.
            np.testing.assert_array_equal(state._render_camera("wrist1"), image)

        # If the asset layout ever differs from the model the context was built
        # for, the context is rebuilt in place instead of re-uploaded into.
        viewer = state.mujoco_renderer._get_viewer("rgb_array")
        old_con = viewer.con
        plan = state._refresh_viewer_gpu_assets(viewer, SimpleNamespace(nmesh=-1))
        assert plan["rebuilt"] and not plan["stale"]
        assert sorted(plan["compiled"]) == list(range(state.model.ntex))
        assert viewer.con is not old_con
        np.testing.assert_array_equal(
            state._render_camera("wrist1"), render_with_fresh_context(state, "wrist1")
        )
        obs, _ = env.reset(seed=4)
        np.testing.assert_array_equal(
            obs["images"]["wrist1"], render_with_fresh_context(state, "wrist1")
        )
    finally:
        env.close()


def test_stale_texture_in_the_context_is_reuploaded_on_reset():
    # The skybox randomiser uploads the only texture that differs between compiled
    # models itself, so make a visible non-skybox texture stale: upload inverted
    # pixels into the context and let the viewer's model (what the context mirrors)
    # say so.  The reset must upload the compiled pixels again.
    env = make_env(image_obs=True, randomize_domain=False, width=64, height=64, settle_extra_s=0.0)
    try:
        state = env.unwrapped
        env.reset(seed=0)
        viewer = state.mujoco_renderer._get_viewer("rgb_array")
        tid = mujoco.mj_name2id(state.model, mujoco.mjtObj.mjOBJ_TEXTURE, "table")
        assert tid >= 0
        stale = copy.copy(state.model)
        seg = state._texture_segment(stale, tid)
        stale.tex_data[seg] = 255 - stale.tex_data[seg]
        viewer.make_context_current()
        mujoco.mjr_uploadTexture(stale, viewer.con, tid)
        viewer.model = stale
        assert not np.array_equal(
            state._render_camera("wrist1"), render_with_fresh_context(state, "wrist1")
        )  # the table is visible from wrist1, so the stale texture shows

        obs, _ = env.reset(seed=5)
        np.testing.assert_array_equal(
            obs["images"]["wrist1"], render_with_fresh_context(state, "wrist1")
        )
    finally:
        env.close()


def test_rebuilt_context_of_another_viewer_receives_the_randomised_skybox(monkeypatch):
    # Only the "rgb_array" context is passed to the skybox randomiser.  A second
    # viewer (the "human" window takes the same path; "depth_array" is used here)
    # whose context is rebuilt during reset must still get the randomised skybox.
    env = make_env(randomize_domain=True, width=48, height=48, settle_extra_s=0.0)
    try:
        state = env.unwrapped
        env.reset(seed=0)
        other = state.mujoco_renderer._get_viewer("depth_array")
        assert other is not state.mujoco_renderer._get_viewer("rgb_array")
        refresh = state._refresh_viewer_gpu_assets

        def force_rebuild_of_other(viewer, built_from):
            if viewer is other:
                built_from = SimpleNamespace(nmesh=-1)  # asset layout "differs"
            return refresh(viewer, built_from)

        monkeypatch.setattr(state, "_refresh_viewer_gpu_assets", force_rebuild_of_other)
        for seed in (1, 2):
            old_con = other.con
            env.reset(seed=seed)
            assert other.con is not old_con
            camera_id = mujoco.mj_name2id(state.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist1")
            other.make_context_current()
            image = other.render("rgb_array", camera_id=camera_id)
            np.testing.assert_array_equal(
                image, render_with_fresh_context(state, "wrist1", viewer_key="depth_array")
            )
            # The "rgb_array" viewer (normal re-upload path) is unaffected.
            np.testing.assert_array_equal(
                state._render_camera("wrist1"), render_with_fresh_context(state, "wrist1")
            )
    finally:
        env.close()


# ---------------------------------------------------------------------------
# E2: each env renders with its own OpenGL context
# ---------------------------------------------------------------------------

def test_two_envs_in_one_process_render_their_own_scene():
    kwargs = {
        "randomize_domain": True,
        "width": 48,
        "height": 48,
        "settle_extra_s": 0.0,
    }
    env_a = make_env(**kwargs)
    env_b = None
    try:
        env_a.reset(seed=1)
        image_a = env_a.render()

        env_b = make_env(**kwargs)
        env_b.reset(seed=2)  # env B's context is now the current one
        image_b = env_b.render()
        assert not np.array_equal(image_a, image_b)

        np.testing.assert_array_equal(env_a.render(), image_a)
        np.testing.assert_array_equal(env_b.render(), image_b)

        # Reset env A while env B's context is current (a train env and an eval env
        # in one process): A's mesh and skybox uploads must go to A's own context.
        env_b.render()
        env_a.reset(seed=3)
        image_a = env_a.render()
        np.testing.assert_array_equal(image_a, render_with_fresh_context(env_a.unwrapped, "wrist1"))
        np.testing.assert_array_equal(env_b.render(), image_b)

        # Closing one env must not destroy the other env's context.
        env_b.close()
        np.testing.assert_array_equal(env_a.render(), image_a)
    finally:
        if env_b is not None:
            env_b.close()
        env_a.close()


# ---------------------------------------------------------------------------
# E3: fruit reference positions are recorded after the vines settled
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"settle_extra_s": -1.0}, "settle_extra_s"),
        ({"settle_v_tol": 0.0}, "settle_v_tol"),
        ({"settle_damping_scale": 0.0}, "settle_damping_scale"),
        ({"settle_damping_scale": 1.5}, "settle_damping_scale"),
        ({"settle_extra_s": float("nan")}, "settle_extra_s"),
    ],
)
def test_settle_kwargs_are_validated(kwargs, message):
    with pytest.raises(ValueError, match=message):
        make_env(**kwargs)


def test_idle_robot_keeps_fruit_at_their_reference_positions():
    env = make_env(randomize_domain=False)
    try:
        env.reset(seed=0)
        state = env.unwrapped
        stats = state._last_reset_stats
        assert 0.0 < stats["settle_extra_time"] <= 3.0 + 1e-9
        # Plant damping is restored after settling.
        np.testing.assert_array_equal(
            state.model.dof_damping, state._mj_spec.compile().dof_damping
        )

        ripe_geoms = {
            fid: int(state.fruit_instances[fid].fruit_geoms[0]) for fid in state.red_positions
        }
        assert ripe_geoms
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        r_dist = []
        for _ in range(60):
            _, _, _, _, info = env.step(action)
            r_dist.append(info["r_dist"])
        drift = max(
            np.linalg.norm(state.data.geom_xpos[gid] - state.red_positions[fid])
            for fid, gid in ripe_geoms.items()
        )
        assert drift < 0.01
        assert min(r_dist) > -0.05
    finally:
        env.close()


def test_plant_damping_is_restored_when_the_settle_hits_its_time_cap():
    # 0.2 s is too short to converge, so the settle ends while the plant damping is
    # still reduced; it must be restored all the same.
    env = make_env(randomize_domain=False, settle_extra_s=0.2)
    try:
        env.reset(seed=0)
        state = env.unwrapped
        stats = state._last_reset_stats
        assert stats["settle_extra_time"] == pytest.approx(0.2)
        assert stats["settle_final_speed"] >= state._settle_v_tol
        np.testing.assert_array_equal(
            state.model.dof_damping, state._mj_spec.compile().dof_damping
        )
    finally:
        env.close()


def test_r_dist_is_normalised_by_fruit_count(monkeypatch):
    privileged = {
        "min_red_dist": 0.2,
        "radial_dist": 0.0,
        "red_stems_in_box_count": 0,
        "green_stems_in_box_count": 0,
        "collision_detected": False,
        "total_displacement": 0.10,
        "good_grasp": False,
        "bad_grasp": False,
        "grasped_idx": None,
        "grasped_unripe_idx": None,
    }
    monkeypatch.setattr(reward_module, "_compute_privileged_info", lambda env: dict(privileged))
    env = _reward_env()
    env.red_blocks = [1, 2]
    env.green_blocks = [3, 4, 5, 6, 7, 8, 9, 10]
    _, info = compute_reward(env, np.zeros(4))
    assert info["r_dist"] == pytest.approx(-np.tanh(20.0 * 0.10 / 10))

    del env.green_blocks  # minimal envs without green_blocks still work
    _, info = compute_reward(env, np.zeros(4))
    assert info["r_dist"] == pytest.approx(-np.tanh(20.0 * 0.10 / 2))


# ---------------------------------------------------------------------------
# E4: reward fixes
# ---------------------------------------------------------------------------

def _reward_env(**cfg):
    return SimpleNamespace(
        reward_cfg=RewardConfig(**cfg),
        fruit_instances={},
        red_positions={},
        red_blocks=[7],
        green_blocks=[],
        gripper_vec=np.array([1.0, 0.0, 0.0, 0.0]),
        gripper_dict={
            "open": np.array([1.0, 0.0, 0.0, 0.0]),
            "closed": np.array([0.0, 1.0, 0.0, 0.0]),
            "opening": np.array([0.0, 0.0, 1.0, 0.0]),
            "closing": np.array([0.0, 0.0, 0.0, 1.0]),
        },
        gripper_state=0,
        prev_gripper_state=0,
        prev_action=np.zeros(4),
        _pending_removals={},
        _grasped_pending=set(),
        _ripe_fruits_picked=0,
        _unripe_fruits_picked=0,
    )


@pytest.mark.parametrize("use_potential_rewards", [False, True])
def test_close_bonus_is_paid_once_per_close_command(monkeypatch, use_potential_rewards):
    privileged = {
        "min_red_dist": 0.01,
        "radial_dist": 0.0,
        "red_stems_in_box_count": 1,
        "green_stems_in_box_count": 0,
        "collision_detected": False,
        "total_displacement": 0.0,
        "good_grasp": False,
        "bad_grasp": False,
        "grasped_idx": None,
        "grasped_unripe_idx": None,
    }
    monkeypatch.setattr(reward_module, "_compute_privileged_info", lambda env: dict(privileged))
    env = _reward_env(use_potential_rewards=use_potential_rewards)
    scale = env.reward_cfg.scales()["r_attempt_close"]
    action = np.zeros(4)

    def transition(gripper_state, gripper_vec):
        # Mirrors env.step: the gripper is updated before compute_reward and
        # prev_gripper_state only afterwards.
        env.gripper_state = gripper_state
        env.gripper_vec = env.gripper_dict[gripper_vec]
        _, info = compute_reward(env, action)
        env.prev_gripper_state = env.gripper_state
        return info["r_attempt_close"]

    paid = [transition(1, "closing")]                       # close command issued
    paid += [transition(1, "closing") for _ in range(11)]   # gripper lock-out
    paid += [transition(1, "closed") for _ in range(3)]
    paid += [transition(0, "opening") for _ in range(12)]   # open command + lock-out
    paid += [transition(1, "closing")]                      # second close command
    assert paid[0] == scale
    assert paid[-1] == scale
    assert sum(paid) == 2 * scale

    privileged["min_red_dist"] = 0.2  # far from any ripe stem: no bonus
    env.gripper_state = env.prev_gripper_state = 0
    assert transition(1, "closing") == 0.0


NEAR_STEM_PRIVILEGED = {
    "min_red_dist": 0.01,
    "radial_dist": 0.0,
    "red_stems_in_box_count": 0,
    "green_stems_in_box_count": 0,
    "left_finger_contacts": 0,
    "right_finger_contacts": 0,
    "collision_detected": False,
    "total_displacement": 0.0,
    "good_grasp": False,
    "bad_grasp": False,
    "grasped_idx": None,
    "grasped_unripe_idx": None,
}


@pytest.mark.parametrize("use_potential_rewards", [False, True])
def test_real_env_pays_the_close_bonus_only_on_the_close_command(monkeypatch, use_potential_rewards):
    env = make_env(
        randomize_domain=False, settle_extra_s=0.0, use_potential_rewards=use_potential_rewards
    )
    try:
        env.reset(seed=0)
        state = env.unwrapped
        scale = state.reward_cfg.scales()["r_attempt_close"]
        # Pretend the gripper is 1 cm from a ripe stem, so every close command qualifies.
        monkeypatch.setattr(
            reward_module, "_compute_privileged_info", lambda env: dict(NEAR_STEM_PRIVILEGED)
        )
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        paid, close_commands = [], []
        for grasp in [1.0] * 15 + [-1.0] * 15 + [1.0] * 15:
            action[-1] = grasp
            before = state.gripper_state
            _, _, _, _, info = env.step(action)
            paid.append(info["r_attempt_close"])
            close_commands.append(before == 0 and state.gripper_state == 1)
        # The first step issues a close command; the next 11 are the 0.6 s lock-out.
        assert paid[0] == scale
        assert paid[1:12] == [0.0] * 11
        assert sum(close_commands) == 2
        assert paid == [scale if issued else 0.0 for issued in close_commands]
    finally:
        env.close()


def test_potential_mode_scales():
    scales = RewardConfig(use_potential_rewards=True).scales()
    assert scales == {
        "r_grasp": 10.0,
        "r_red": 100.0,
        "r_alignment": 100.0,
        "r_in_box": 1.0,
        "r_green_in_box_penalty": 1.0,
        "r_col": 1.0,
        "r_dist": 1.0,
        "r_attempt_close": 1.0,
        "r_bad_grasp": 2.0,
        "r_energy": 0.05,
        "r_smooth": 0.05,
        "r_gripper": 0.0,
        "r_alive": 0.05,
    }
    # Dense mode (the evaluator's default) keeps its scales.
    dense = RewardConfig().scales()
    assert dense["r_attempt_close"] == 2.0 and dense["r_energy"] == 1.0 and dense["r_alive"] == 0.0


def test_potential_mode_first_step_has_no_spike_and_shaping_telescopes():
    env = make_env(randomize_domain=False, use_potential_rewards=True, settle_extra_s=0.0)
    try:
        env.reset(seed=0)
        state = env.unwrapped
        gamma = state.reward_cfg.shaping_gamma
        phi_0 = shaping_potential(state)
        assert abs(phi_0) > 10.0  # the old zero initialisation gave a ~phi_0 spike

        # Idle first step: no spike.
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        first = shaping_reward(info)
        assert abs(first) < 1.0
        phi_1 = shaping_potential(state)
        assert first == pytest.approx(gamma * phi_1 - phi_0, abs=1e-9)

        # Scripted rollout: sum_t gamma^t F_t == gamma^T Phi_T - Phi_0.
        rng = np.random.default_rng(0)
        discounted = first
        steps = 1
        for _ in range(14):
            action = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
            action[-1] = -1.0  # keep the gripper open
            _, _, _, _, info = env.step(action)
            discounted += gamma**steps * shaping_reward(info)
            steps += 1
        phi_t = shaping_potential(state)
        assert discounted == pytest.approx(gamma**steps * phi_t - phi_0, rel=1e-9, abs=1e-9)
    finally:
        env.close()


def _stored_potential(state):
    scales = state.reward_cfg.scales()
    return (
        scales["r_red"] * state._prev_phi_red
        + scales["r_alignment"] * state._prev_phi_align
        + scales["r_in_box"] * state._prev_phi_inbox
    )


def test_potential_shaping_reaches_zero_when_the_last_ripe_fruit_is_removed():
    env = make_env(randomize_domain=False, use_potential_rewards=True, settle_extra_s=0.0)
    try:
        env.reset(seed=0)
        state = env.unwrapped
        gamma = state.reward_cfg.shaping_gamma
        assert len(state.red_blocks) >= 2
        # One ripe fruit left, credited 18 steps ago: it disappears after 2 more steps.
        fid = state.red_blocks[0]
        state.red_blocks = [fid]
        state._grasped_pending.add(fid)
        state._pending_removals = {fid: 2}
        reward_module.init_potentials(state)
        phi_0 = shaping_potential(state)
        assert abs(phi_0) > 1.0

        action = np.zeros(env.action_space.shape, dtype=np.float32)
        _, _, terminated, _, info = env.step(action)
        assert not terminated
        discounted = shaping_reward(info)
        phi_prev = _stored_potential(state)
        _, reward, terminated, _, info = env.step(action)
        assert terminated and info["success"] and state.red_blocks == []
        # gamma * Phi(terminal) - Phi(s_{T-1}) with Phi(terminal) = 0 ...
        assert shaping_reward(info) == pytest.approx(-phi_prev, rel=1e-9, abs=1e-9)
        assert (state._prev_phi_red, state._prev_phi_align, state._prev_phi_inbox) == (0.0, 0.0, 0.0)
        # ... so the episode's shaping telescopes to gamma^T * 0 - Phi(s_0).
        discounted += gamma * shaping_reward(info)
        assert discounted == pytest.approx(-phi_0, rel=1e-9, abs=1e-9)
        non_shaping = sum(v for k, v in info.items() if k.startswith("r_") and k not in ("r_red", "r_alignment", "r_in_box"))
        assert reward == pytest.approx(shaping_reward(info) + non_shaping)
    finally:
        env.close()


def test_potential_shaping_uses_the_post_removal_fruit_set():
    env = make_env(randomize_domain=False, use_potential_rewards=True, settle_extra_s=0.0)
    try:
        env.reset(seed=0)
        state = env.unwrapped
        gamma = state.reward_cfg.shaping_gamma
        assert len(state.red_blocks) >= 2
        # Remove the ripe fruit nearest to the gripper, so the potential jumps.
        priv = reward_module.get_privileged_info(state)
        long_pinch = state.data.site("long_pinch").xpos
        fid = min(
            state.red_blocks,
            key=lambda f: np.linalg.norm(
                state.data.geom_xpos[int(state.fruit_instances[f].stem_geom)] - long_pinch
            ),
        )
        assert priv["min_red_dist"] > 0
        state._grasped_pending.add(fid)
        state._pending_removals = {fid: 1}
        phi_prev = _stored_potential(state)

        _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        assert not terminated and fid not in state.red_blocks
        phi_now = shaping_potential(state)  # Phi of the state step() returned
        assert _stored_potential(state) == pytest.approx(phi_now, rel=1e-12, abs=1e-12)
        assert shaping_reward(info) == pytest.approx(gamma * phi_now - phi_prev, rel=1e-9, abs=1e-9)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# E5: the light randomiser applies an offset to the nominal light position
# ---------------------------------------------------------------------------

def test_light_position_is_randomised_around_its_nominal_position():
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    light = model.body("light0").id
    nominal = model.body_pos[light].copy()
    low, high = np.array([-0.8, -0.5, -0.05]), np.array([1.2, 0.5, 0.2])
    randomiser = LightingRandomiser(pos_range_low=low, pos_range_high=high)

    randomiser.apply(spec=None, model=model, data=None, rng=np.random.default_rng(3))

    offset = model.body_pos[light] - nominal
    assert np.all(offset >= low) and np.all(offset <= high)
    assert model.body_pos[light][2] > 1.0  # above the scene, not at z in [-0.05, 0.2]


# ---------------------------------------------------------------------------
# E6: arena size
# ---------------------------------------------------------------------------

ARENA_ROLLOUT_SCRIPT = """
import json
import mujoco
import numpy as np
import gymnasium as gym
import fruit_gym

env = gym.make(
    "PickMultiStrawbHardEnv-v1", image_obs=False, cameras=["wrist1"], width=24, height=20,
    render_mode="rgb_array", randomize_domain=True, ee_dof=4, settle_extra_s=0.0,
)
state = env.unwrapped
# Seed 2 used to peak at ~1.2 GB of arena during reset while all spawned plants
# overlapped at their default mounts (with a 1024M arena that is a hard crash).
env.reset(seed=2)
out = {"narena": int(state.model.narena), "reset_peak": int(state.data.maxuse_arena)}
finger = {mujoco.mj_name2id(state.model, mujoco.mjtObj.mjOBJ_GEOM, n)
          for n in ("left_finger_inner", "right_finger_inner", "left_finger_outer", "right_finger_outer")}
finger_steps = 0
for k in range(90):
    # Drive the pinch site towards the nearest ripe stem in the tool frame and
    # close/open the gripper on whatever it reaches.
    pinch = state.data.site("pinch").xpos.copy()
    stems = [state.data.geom_xpos[int(state.fruit_instances[f].stem_geom)] for f in state.red_blocks]
    stem = min(stems, key=lambda p: np.linalg.norm(p - pinch))
    rot = state.data.site("pinch").xmat.reshape(3, 3)
    a = np.clip(rot.T @ (stem - pinch) / state.pos_scale, -1.0, 1.0)
    grasp = 1.0 if k >= 30 and ((k - 30) // 15) % 2 == 0 else -1.0
    _, _, terminated, _, _ = env.step(np.array([a[2], a[1], a[0], 0.0, grasp], dtype=np.float32))
    contacts = state.data.contact
    if any(int(g) in finger for g in np.concatenate([contacts.geom1, contacts.geom2])):
        finger_steps += 1
    if terminated:
        break
out.update(
    rollout_peak=int(state.data.maxuse_arena),
    finger_steps=finger_steps,
    warnings=int(sum(state.data.warning[i].number for i in range(len(state.data.warning)))),
)
env.close()
print("RESULT " + json.dumps(out))
"""


def test_arena_is_1024m_and_contact_heavy_rollouts_stay_well_below_it():
    # Run in a subprocess: an arena overflow can crash the interpreter outright
    # (access violation in mj_forward) instead of raising, which would abort the
    # whole pytest session rather than fail this test.
    process = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(ARENA_ROLLOUT_SCRIPT)],
        cwd=os.getcwd(),
        env=os.environ.copy(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=600,
    )
    assert process.returncode == 0, process.stdout
    lines = [line for line in process.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, process.stdout
    result = json.loads(lines[-1][len("RESULT "):])
    assert result["narena"] == 1024 * 2**20
    assert result["reset_peak"] < 0.25 * result["narena"]
    assert result["rollout_peak"] < 0.25 * result["narena"]
    assert result["finger_steps"] > 0  # the rollout did push the gripper into the plants
    assert result["warnings"] == 0


# ---------------------------------------------------------------------------
# E7: reset retries are capped on every failure path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("failing_check", ["_pinch_pose_is_finite", "_settle_fruit_before_snapshot"])
def test_reset_gives_up_after_the_attempt_cap_on_every_failure_path(monkeypatch, failing_check):
    # _pinch_pose_is_finite: the pose is non-finite after the 0.5 s settle (the
    # branch that used to bypass the cap).  _settle_fruit_before_snapshot: the
    # extra settle went non-finite.
    env = make_env(randomize_domain=False, settle_extra_s=0.0)
    try:
        state = env.unwrapped
        state._max_reset_attempts = 3
        calls = []

        def always_fails():
            calls.append(1)
            if len(calls) > 6:
                raise AssertionError("reset kept retrying past the attempt cap")
            return False

        monkeypatch.setattr(state, failing_check, always_fails)
        with pytest.raises(RuntimeError, match="Failed to achieve valid reset after 3 attempts"):
            env.reset(seed=0)
        assert len(calls) == 3
    finally:
        env.close()


def test_touching_the_berry_being_picked_is_not_a_collision():
    from types import SimpleNamespace

    from fruit_gym.envs.reward import collision_from_contacts

    fruits = {7: SimpleNamespace(fruit_geoms=[70, 71]), 8: SimpleNamespace(fruit_geoms=[80])}
    assert collision_from_contacts([70], set(), fruits)            # nothing held: a berry touch is a collision
    assert not collision_from_contacts([70, 71], {7}, fruits)      # the held fruit's own berry: allowed
    assert collision_from_contacts([70, 80], {7}, fruits)          # another berry as well: still a collision
    assert not collision_from_contacts([], {7}, fruits)
