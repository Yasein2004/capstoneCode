"""The potential_v3ve reward mode: potential_v3 with the shaping target moved to the vine end of each stem.

potential_v3ve = potential_v3 + exactly one setting:
* potential_stem_rule "min_d_plus_rho" -> "min_d_plus_rho_vine_end": in the shaping potential
  Phi = Phi_red + Phi_align = -min_i(d_i + rho_i) over the remaining ripe fruit, d_i and rho_i are
  measured to p_i = c_i + L_i * u_i, the vine-side end of stem capsule i (c_i its live centre, L_i its
  half-length, u_i its axis pointing away from the fruit's own berry), instead of to c_i.
min_red_dist, radial_dist, closest_red_id, the credit gate, r_attempt_close, the r_col grace, r_dist and
r_in_box stay on the stem centre, so every reward term except r_alignment equals potential_v3's.
Every other mode, potential_v3 included, must not change.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import mujoco
import numpy as np
import pytest

import fruit_gym  # noqa: F401 - registers the environments
from fruit_gym.envs import reward as reward_module
from fruit_gym.envs.reward import RewardConfig, compute_reward, get_privileged_info
from fruit_gym.randomisers import Randomiser
from student_rl.train_env import POTENTIAL_MODES, REWARD_MODES, TrainEnvConfig, make_train_env

ENV_ID = "PickMultiStrawbHardEnv-v1"
HOLD = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
POTENTIAL_SCALES = RewardConfig(use_potential_rewards=True).scales()
TERMS = tuple(POTENTIAL_SCALES)
GAMMA = 0.992
V3_RUN = Path(__file__).resolve().parents[1] / "student_rl" / "runs" / "20261204_022226_wrist1-wrist2_seed17"
CAPSULE, CYLINDER = int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

# env_kwargs.json of the potential_v3 run (runs/20261204_022226_wrist1-wrist2_seed17), as pinned in
# test_potential_v3b_reward.py
RECORDED_V3_KWARGS = {
    "max_episode_steps": 2500, "image_obs": True, "cameras": ["wrist1", "wrist2"], "width": 84,
    "height": 84, "ee_dof": 4, "reward_type": "dense", "randomize_domain": False,
    "include_privileged_obs": False, "gripper_pause": False, "discrete_gripper": True,
    "render_mode": "rgb_array", "use_potential_rewards": True, "physics_dt": 0.001,
    "potential_stem_rule": "min_d_plus_rho", "shaping_gamma": 0.992, "disp_tol_m": 0.025,
    "target_berry_grace_m": 0.05, "reward_scales": {"r_grasp": 50.0},
}


def test_potential_v3ve_is_potential_v3_with_the_vine_end_rule():
    assert "potential_v3ve" in REWARD_MODES and "potential_v3ve" in POTENTIAL_MODES
    assert "min_d_plus_rho_vine_end" in reward_module.POTENTIAL_STEM_RULES
    v3 = TrainEnvConfig(reward_mode="potential_v3", episode_limit=2500).env_kwargs()
    ve = TrainEnvConfig(reward_mode="potential_v3ve", episode_limit=2500).env_kwargs()
    assert list(ve) == list(v3)  # same keys in the same order
    assert ve["potential_stem_rule"] == "min_d_plus_rho_vine_end"
    assert {k: v for k, v in ve.items() if k != "potential_stem_rule"} == {
        k: v for k, v in v3.items() if k != "potential_stem_rule"}
    assert (ve["shaping_gamma"], ve["disp_tol_m"], ve["target_berry_grace_m"]) == (0.992, 0.025, 0.05)
    assert ve["reward_scales"] == {"r_grasp": 50.0}
    # explicit reward_scales still win over the mode's r_grasp
    over = TrainEnvConfig(reward_mode="potential_v3ve", reward_scales={"r_grasp": 75, "r_col": 2}).env_kwargs()
    assert over["reward_scales"] == {"r_grasp": 75.0, "r_col": 2.0}
    # no other mode gets the new rule
    for mode in REWARD_MODES:
        if mode != "potential_v3ve":
            rule = TrainEnvConfig(reward_mode=mode).env_kwargs().get("potential_stem_rule")
            assert rule in (None, "min_d_plus_rho"), mode


def test_potential_v3_still_matches_the_recorded_v3_run():
    common = dict(episode_limit=2500, cameras=("wrist1", "wrist2"), resolution=84)
    v3 = TrainEnvConfig(reward_mode="potential_v3", **common).env_kwargs()
    assert json.loads(json.dumps(v3)) == RECORDED_V3_KWARGS
    ve = TrainEnvConfig(reward_mode="potential_v3ve", **common).env_kwargs()
    assert json.loads(json.dumps(ve)) == {**RECORDED_V3_KWARGS, "potential_stem_rule": "min_d_plus_rho_vine_end"}
    path = V3_RUN / "env_kwargs.json"  # the run folder is git-ignored; compare when it is present
    if path.is_file():
        assert json.loads(path.read_text()) == RECORDED_V3_KWARGS


def test_vine_end_rule_is_validated():
    RewardConfig(use_potential_rewards=True, potential_stem_rule="min_d_plus_rho_vine_end")
    with pytest.raises(ValueError):  # like min_d_plus_rho, it only applies to the potential reward
        RewardConfig(potential_stem_rule="min_d_plus_rho_vine_end")
    with pytest.raises(ValueError):
        RewardConfig(use_potential_rewards=True, potential_stem_rule="vine_end")


def test_potential_v3ve_env_config():
    env = make_mode_env("potential_v3ve", episode_limit=50)
    try:
        cfg = env.unwrapped.reward_cfg
        assert cfg.use_potential_rewards and cfg.reward_type == "dense"
        assert cfg.potential_stem_rule == "min_d_plus_rho_vine_end" and cfg.disappear_delay_steps == 20
        assert (cfg.shaping_gamma, cfg.disp_tol_m, cfg.target_berry_grace_m) == (0.992, 0.025, 0.05)
        assert cfg.scales() == {**POTENTIAL_SCALES, "r_grasp": 50.0}
    finally:
        env.close()
    # the trainer's own factory (two cameras, image observations) builds the same reward
    env = make_train_env(TrainEnvConfig(reward_mode="potential_v3ve", episode_limit=50))
    try:
        cfg = env.unwrapped.reward_cfg
        assert cfg.potential_stem_rule == "min_d_plus_rho_vine_end"
        assert cfg.shaping_gamma == 0.992 and cfg.scales()["r_grasp"] == 50.0
    finally:
        env.close()


def test_trainer_accepts_potential_v3ve_without_trainer_changes(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("dm_env")
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "DrM"))
    monkeypatch.syspath_prepend(str(root / "fruit-gym" / "student_rl"))
    import train_fruitgym

    assert train_fruitgym.parse_args(["--reward-mode", "potential_v3ve"]).reward_mode == "potential_v3ve"
    cfg = train_fruitgym.Config(reward_mode="potential_v3ve")
    cfg.finalize()
    cfg.validate()
    kwargs = cfg.env_config().env_kwargs()
    assert kwargs["potential_stem_rule"] == "min_d_plus_rho_vine_end"
    assert kwargs["shaping_gamma"] == 0.992 and kwargs["reward_scales"] == {"r_grasp": 50.0}
    assert train_fruitgym.REWARD_TERMS == TERMS  # same train.csv columns as potential_v3


# ---------------------------------------------------------------------------
# privileged info on a fake env (no MuJoCo)
# ---------------------------------------------------------------------------

def fake_env(tcp, rule):
    """Two ripe fruit with vertical stem capsules (half-length 1.2 cm) and their berries 2 cm below
    the stem centres; identity gripper frame, no contacts.  Stem 0's axis points up (to the vine),
    stem 1's axis points down (to its berry), so stem 1 needs the sign flip."""
    ids = {"pinch": 0, "long_pinch": 1, "left_pinch": 2, "right_pinch": 3}
    site_xpos = np.tile(np.asarray(tcp, dtype=float), (4, 1))
    site_xpos[2, 1] += 0.004
    site_xpos[3, 1] -= 0.004
    stems = np.array([[0.40, 0.00, 0.80], [0.30, 0.10, 0.80]])
    geom_xpos = np.vstack([stems, stems - [0.0, 0.0, 0.02]])
    up, down = np.eye(3), np.diag([1.0, -1.0, -1.0])
    geom_xmat = np.vstack([up.ravel(), down.ravel(), up.ravel(), up.ravel()])
    mesh = int(mujoco.mjtGeom.mjGEOM_MESH)
    return SimpleNamespace(
        model=SimpleNamespace(site=lambda name: SimpleNamespace(id=ids[name]),
                              geom_type=np.array([CAPSULE, CAPSULE, mesh, mesh]),
                              geom_size=np.array([[0.0007, 0.012, 0.0]] * 2 + [[0.01, 0.0, 0.0]] * 2)),
        data=SimpleNamespace(site_xpos=site_xpos, site_xmat=np.tile(np.eye(3).ravel(), (4, 1)),
                             geom_xpos=geom_xpos, geom_xmat=geom_xmat, ncon=0, contact=[]),
        fruit_instances={i: SimpleNamespace(stem_geom=i, fruit_geoms=[2 + i]) for i in range(2)},
        red_blocks=[0, 1],
        green_blocks=[],
        red_positions={i: geom_xpos[2 + i].copy() for i in range(2)},
        green_positions={},
        reward_cfg=RewardConfig(use_potential_rewards=True, potential_stem_rule=rule),
        _grasped_pending=set(),
        _pending_removals={},
    )


def phi_metres(priv):
    return reward_module._phi_red(priv) + reward_module._phi_align(priv)


def test_vine_end_points_away_from_the_berry_on_a_fake_env():
    env = fake_env([0.25, 0.0, 0.80], "min_d_plus_rho_vine_end")
    for i in (0, 1):  # both stems end at z = 0.812, above the centre, whichever way the axis points
        np.testing.assert_allclose(reward_module._stem_vine_end(env, env.fruit_instances[i]),
                                   env.data.geom_xpos[i] + [0.0, 0.0, 0.012], rtol=0, atol=1e-15)
    priv = reward_module._compute_privileged_info(env)
    # min_red_dist and closest_red_id stay on the stem centres: stem 1 is the nearest centre
    assert priv["closest_red_id"] == 1 and priv["min_red_dist"] == pytest.approx(np.hypot(0.05, 0.10))
    # Phi = -min_i(d_i + rho_i) to the vine ends: stem 0, d = |(0.15, 0, 0.012)|, rho = 0
    assert phi_metres(priv) == pytest.approx(-np.hypot(0.15, 0.012), abs=1e-15)
    # the stem-centre rule of potential_v2/v3 is unchanged: stem 0, d = 0.15, rho = 0
    centre = reward_module._compute_privileged_info(fake_env([0.25, 0.0, 0.80], "min_d_plus_rho"))
    assert phi_metres(centre) == pytest.approx(-0.15, abs=1e-15)
    assert {k: v for k, v in centre.items() if k != "pot_align"} == {
        k: v for k, v in priv.items() if k != "pot_align"}


def test_phi_is_zero_at_the_vine_end_and_without_ripe_fruit_on_a_fake_env():
    # at stem 0's vine end: Phi = 0 although its centre is 1.2 cm away, so pot_align is negative
    priv = reward_module._compute_privileged_info(fake_env([0.40, 0.0, 0.812], "min_d_plus_rho_vine_end"))
    assert priv["closest_red_id"] == 0 and priv["min_red_dist"] == pytest.approx(0.012, abs=1e-15)
    assert priv["pot_align"] == pytest.approx(-0.012, abs=1e-15)
    assert phi_metres(priv) == pytest.approx(0.0, abs=1e-15)
    env = fake_env([0.40, 0.0, 0.812], "min_d_plus_rho_vine_end")
    env.red_blocks = []
    priv = reward_module._compute_privileged_info(env)
    assert priv["pot_align"] == 0.0 and priv["min_red_dist"] == 0.0 and phi_metres(priv) == 0.0


def test_vine_end_rule_refuses_a_fruit_without_a_berry_geom_on_a_fake_env():
    # without a berry there is no side to point away from: fail loudly rather than fall back to the
    # stem centre (potential_v3's target)
    env = fake_env([0.25, 0.0, 0.80], "min_d_plus_rho_vine_end")
    env.fruit_instances[1].fruit_geoms = []
    with pytest.raises(ValueError, match="min_d_plus_rho_vine_end"):
        reward_module._stem_vine_end(env, env.fruit_instances[1])
    with pytest.raises(ValueError, match="min_d_plus_rho_vine_end"):
        reward_module._compute_privileged_info(env)


# ---------------------------------------------------------------------------
# real environment
# ---------------------------------------------------------------------------

def make_mode_env(mode, episode_limit=200, **config):
    kwargs = TrainEnvConfig(reward_mode=mode, episode_limit=episode_limit, **config).env_kwargs()
    kwargs["image_obs"] = False
    return gym.make(ENV_ID, **kwargs)


def tcp_frame(state):
    tcp = state.data.site_xpos[state.model.site("long_pinch").id].copy()
    gripper_y = state.data.site_xmat[state.model.site("pinch").id].reshape(3, 3)[:, 1].copy()
    return tcp, gripper_y


def stem_centre(state, fid):
    return state.data.geom_xpos[int(state.fruit_instances[fid].stem_geom)].copy()


def vine_end(state, fid):
    """The end of the stem capsule farther from the fruit's own berry, from the geom data alone.

    The same criterion as reward._stem_vine_end (|c + L u - b|^2 - |c - L u - b|^2 = 4 L u.(c - b)) written
    another way, so it only cross-checks the implementation; check_vine_ends checks against the vine
    geometry that this end is physically the vine side."""
    inst = state.fruit_instances[fid]
    g = int(inst.stem_geom)
    centre = state.data.geom_xpos[g]
    half_axis = float(state.model.geom_size[g][1]) * state.data.geom_xmat[g].reshape(3, 3)[:, 2]
    berry = state.data.geom_xpos[int(inst.fruit_geoms[0])]
    ends = (centre + half_axis, centre - half_axis)
    return max(ends, key=lambda end: np.linalg.norm(end - berry)).copy()


def d_plus_rho(state, point):
    tcp, gripper_y = tcp_frame(state)
    vec = point - tcp
    return float(np.linalg.norm(vec) + abs(vec @ gripper_y))


def phi_vine_end(state):
    """Phi_red + Phi_align of potential_v3ve in metres: -min_i(d_i + rho_i) to the vine ends."""
    values = [d_plus_rho(state, vine_end(state, fid)) for fid in state.red_blocks]
    return -min(values) if values else 0.0


def phi_centre(state):
    """Phi_red + Phi_align of potential_v3 in metres: -min_i(d_i + rho_i) to the stem centres."""
    values = [d_plus_rho(state, stem_centre(state, fid)) for fid in state.red_blocks]
    return -min(values) if values else 0.0


def vine_end_target(state):
    return min(state.red_blocks, key=lambda fid: d_plus_rho(state, vine_end(state, fid)))


def schedule_removal(state, fid):
    """Credit fid and let the next step remove it, as a pick does after its delay."""
    state._grasped_pending.add(fid)
    state._pending_removals[fid] = 1


def capsule_ends(state, body):
    """Both ends of every capsule/cylinder geom of `body`."""
    model, data = state.model, state.data
    ends = []
    for g in range(int(model.body_geomadr[body]), int(model.body_geomadr[body] + model.body_geomnum[body])):
        if int(model.geom_type[g]) in (CAPSULE, CYLINDER):
            half_axis = float(model.geom_size[g][1]) * data.geom_xmat[g].reshape(3, 3)[:, 2]
            ends += [data.geom_xpos[g] + half_axis, data.geom_xpos[g] - half_axis]
    return ends


def check_vine_ends(state):
    # EnsureMinRipeBerries(min_ripe=2) keeps two ripe fruit under domain randomisation too, so the
    # min over several stems is always exercised
    assert len(state.red_blocks) >= 2
    model = state.model
    for fid in state.red_blocks:
        inst = state.fruit_instances[fid]
        g = int(inst.stem_geom)
        assert int(model.geom_type[g]) in (CAPSULE, CYLINDER)
        half = float(model.geom_size[g][1])
        assert half > 0.0
        # asset invariants the rule relies on: one berry geom, and the berry hangs rigidly from the
        # stem's body, which hangs rigidly from the vine
        stem_body = int(model.geom_bodyid[g])
        assert len(inst.fruit_geoms) == 1
        assert stem_body == int(model.body_parentid[inst.fruit_body])
        assert int(model.body_jntnum[inst.fruit_body]) == 0 and int(model.body_jntnum[stem_body]) == 0
        centre = stem_centre(state, fid)
        axis = state.data.geom_xmat[g].reshape(3, 3)[:, 2]
        berry = state.data.geom_xpos[int(inst.fruit_geoms[0])]
        end = reward_module._stem_vine_end(state, inst)
        offset = end - centre
        assert np.linalg.norm(offset) == pytest.approx(half, rel=1e-12)  # exactly L from the centre
        assert np.linalg.norm(np.cross(offset, axis)) < 1e-12               # along the capsule axis
        # on the far side from the berry, and not a near tie: the berry centre lies more than L/2
        # behind the stem centre along the axis
        assert offset @ (centre - berry) > 0.5 * half ** 2
        assert np.linalg.norm(end - berry) > np.linalg.norm(centre - berry)
        np.testing.assert_allclose(end, vine_end(state, fid), rtol=0, atol=1e-15)
        # physically the vine side, checked without the berry: the chosen end meets an end of a vine
        # capsule of the body the stem hangs from, and the other end (2c - end) does not
        vine = capsule_ends(state, int(model.body_parentid[stem_body]))
        assert vine
        assert min(np.linalg.norm(end - p) for p in vine) < 0.1 * half
        assert min(np.linalg.norm(2.0 * centre - end - p) for p in vine) > half


def test_vine_ends_of_the_fixed_scene_lie_beyond_the_centre_from_the_berry():
    env = make_mode_env("potential_v3ve", episode_limit=50)
    try:
        env.reset(seed=0)
        state = env.unwrapped
        check_vine_ends(state)
        # the target really moved: Phi(s0) differs from potential_v3's stem-centre Phi(s0)
        assert abs(phi_vine_end(state) - phi_centre(state)) > 1e-3
        assert state._prev_phi_red + state._prev_phi_align == pytest.approx(phi_vine_end(state), abs=1e-12)
    finally:
        env.close()


def test_vine_ends_under_domain_randomisation():
    """The rule has no scene-specific numbers: randomised scenes reset and satisfy the same checks."""
    env = make_mode_env("potential_v3ve", episode_limit=50, randomize_domain=True)
    try:
        for seed in (0, 1):
            env.reset(seed=seed)
            state = env.unwrapped
            check_vine_ends(state)
            assert state._prev_phi_red + state._prev_phi_align == pytest.approx(phi_vine_end(state), abs=1e-12)
    finally:
        env.close()


def test_v3ve_shaping_is_potential_based_on_the_vine_end_through_every_removal():
    """r_red + r_alignment == 100 * (0.992 * Phi(s') - Phi(s)) on every step, with Phi recomputed from
    the geom data; each ripe fruit is removed in turn (the one the potential aims at), so the
    removal rows are covered and the episode ends at Phi = 0."""
    env = make_mode_env("potential_v3ve", episode_limit=400)
    try:
        env.reset(seed=0)
        state = env.unwrapped
        assert state.reward_cfg.shaping_gamma == GAMMA
        n_ripe = len(state.red_blocks)
        phi = phi_vine_end(state)
        rng = np.random.default_rng(3)
        removal_rows = 0
        terminated = False
        for t in range(400):
            if t % 25 == 10 and state.red_blocks:
                schedule_removal(state, vine_end_target(state))
            before = len(state.red_blocks)
            action = rng.uniform(-1.0, 1.0, size=HOLD.shape).astype(np.float32)
            action[-1] = -1.0 if t % 50 < 40 else 1.0
            _, _, terminated, _, info = env.step(action)
            new_phi = phi_vine_end(state)
            assert info["r_red"] + info["r_alignment"] == pytest.approx(
                100.0 * (GAMMA * new_phi - phi), abs=1e-9)
            assert state._prev_phi_red + state._prev_phi_align == pytest.approx(new_phi, abs=1e-12)
            removal_rows += len(state.red_blocks) < before
            phi = new_phi
            if terminated:
                break
        assert terminated and info["success"] and not state.red_blocks
        assert removal_rows >= 2 and n_ripe >= 2
        assert phi == 0.0
        assert (state._prev_phi_red, state._prev_phi_align, state._prev_phi_inbox) == (0.0, 0.0, 0.0)
        priv = get_privileged_info(state)
        assert priv["min_red_dist"] == 0.0 and priv["pot_align"] == 0.0
    finally:
        env.close()


def test_v3ve_differs_from_v3_in_r_alignment_only():
    """Same actions in both modes: the physics is identical, every reward term except r_alignment is
    bitwise equal (r_red stays on the nearest stem centre), and potential_v3 is still the stem-centre
    shaping.  Two forced removals cover the rebase rows."""
    envs = {m: make_mode_env(m, episode_limit=400) for m in ("potential_v3", "potential_v3ve")}
    try:
        v3, ve = envs["potential_v3"].unwrapped, envs["potential_v3ve"].unwrapped
        o3, _ = envs["potential_v3"].reset(seed=0)
        oe, _ = envs["potential_v3ve"].reset(seed=0)
        np.testing.assert_array_equal(o3["state"]["tcp_pose"], oe["state"]["tcp_pose"])
        assert (ve._prev_phi_red, ve._prev_phi_inbox) == (v3._prev_phi_red, v3._prev_phi_inbox)
        phi_c, phi_v = phi_centre(v3), phi_vine_end(ve)
        rng = np.random.default_rng(1)
        differs = 0
        for t in range(150):
            if t in (50, 100):
                fid = vine_end_target(ve)
                for state in (v3, ve):
                    schedule_removal(state, fid)
            action = rng.uniform(-1.0, 1.0, size=HOLD.shape).astype(np.float32)
            action[-1] = -1.0 if t % 50 < 40 else 1.0
            (o3, r3, t3, _, i3), (oe, re, te, _, ie) = (envs[m].step(action) for m in envs)
            np.testing.assert_array_equal(o3["state"]["tcp_pose"], oe["state"]["tcp_pose"])
            assert v3.red_blocks == ve.red_blocks and t3 == te
            for k in TERMS:
                if k != "r_alignment":
                    assert ie[k] == i3[k], k
            for k in ("ripe_fruits_picked", "unripe_fruits_picked", "success"):
                assert ie[k] == i3[k], k
            assert re - r3 == pytest.approx(ie["r_alignment"] - i3["r_alignment"], abs=1e-9)
            new_c, new_v = phi_centre(v3), phi_vine_end(ve)
            assert i3["r_red"] + i3["r_alignment"] == pytest.approx(100.0 * (GAMMA * new_c - phi_c), abs=1e-9)
            assert ie["r_red"] + ie["r_alignment"] == pytest.approx(100.0 * (GAMMA * new_v - phi_v), abs=1e-9)
            differs += ie["r_alignment"] != i3["r_alignment"]
            phi_c, phi_v = new_c, new_v
        assert len(ve.red_blocks) == len(ve.ripe_ids) - 2
        assert differs > 0
    finally:
        for e in envs.values():
            e.close()


def test_vine_end_rule_refuses_non_capsule_stems():
    env = make_mode_env("potential_v3ve", episode_limit=50)
    try:
        env.reset(seed=0)
        state = env.unwrapped
        fid = state.red_blocks[0]
        inst = state.fruit_instances[fid]
        g = int(inst.stem_geom)
        original = int(state.model.geom_type[g])
        assert original == CAPSULE
        try:
            state.model.geom_type[g] = int(mujoco.mjtGeom.mjGEOM_BOX)
            with pytest.raises(ValueError, match="min_d_plus_rho_vine_end"):
                reward_module._stem_vine_end(state, inst)
            with pytest.raises(ValueError, match="min_d_plus_rho_vine_end"):
                compute_reward(state, HOLD)
            # the stem-centre rule of potential_v3 does not use the geom type
            state.reward_cfg.potential_stem_rule = "min_d_plus_rho"
            get_privileged_info(state)
            state.reward_cfg.potential_stem_rule = "min_d_plus_rho_vine_end"
            # a cylinder has the same half-length convention and is accepted
            state.model.geom_type[g] = CYLINDER
            np.testing.assert_allclose(reward_module._stem_vine_end(state, inst), vine_end(state, fid),
                                       rtol=0, atol=1e-15)
        finally:
            state.model.geom_type[g] = original
            state.reward_cfg.potential_stem_rule = "min_d_plus_rho_vine_end"
    finally:
        env.close()


class BoxStemRandomiser(Randomiser):
    """Test-only spec randomiser, run after the env's own: it makes one named stem geom a box (the
    stems are spawned per reset, so the base spec cannot be edited instead).  It draws no random
    numbers, so the scene is otherwise unchanged."""
    affects_spec = True
    needs_ctx = False

    def __init__(self, name):
        self.name, self.hits = name, 0

    def apply(self, *, spec, model, data, rng, ctx=None):
        geom = spec.geom(self.name)
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = [geom.size[0], geom.size[1], geom.size[0]]
        self.hits += 1


def test_vine_end_rule_refuses_non_capsule_stems_at_reset():
    """init_potentials is the first caller of the rule: a box stem must already fail env.reset under
    potential_v3ve, while the stem-centre rule of potential_v3 (the only other difference, set on the
    same env) resets on it."""
    env = make_mode_env("potential_v3ve", episode_limit=50)
    try:
        env.reset(seed=0)
        state = env.unwrapped
        g = int(state.fruit_instances[state.red_blocks[0]].stem_geom)
        box = BoxStemRandomiser(mujoco.mj_id2name(state.model, mujoco.mjtObj.mjOBJ_GEOM, g))
        state._randomisers = [*state._randomisers, box]
        with pytest.raises(ValueError, match="min_d_plus_rho_vine_end"):
            env.reset(seed=0)
        assert box.hits == 1
        state.reward_cfg.potential_stem_rule = "min_d_plus_rho"
        env.reset(seed=0)
        assert box.hits == 2
        gid = state.model.geom(box.name).id
        assert int(state.model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX)
        assert state.stem_to_fruit[gid] in state.red_blocks  # still a ripe stem in that scene
    finally:
        env.close()
