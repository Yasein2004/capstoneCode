"""The potential_v3 reward mode: potential_v2 plus a proximity cost and two contact reliefs.

potential_v3 = potential_v2 + exactly three settings:
* shaping_gamma 0.99 -> 0.992: F = 100 * (0.992 * Phi(s') - Phi(s)) is the exact 0.99 shaping plus
  0.2 * Phi(s'), i.e. a cost of 0.2 * min_i(d_i + rho_i)(s') per step (plus 0.002 * Phi_inbox(s'));
* disp_tol_m 0.025: r_dist ignores the first 2.5 cm of each fruit's displacement;
* target_berry_grace_m 0.05: within 5 cm of the nearest ripe stem, finger contact with that fruit's
  own berry alone is not a collision (r_col only; held_fruit_ids is unchanged).
Every other mode, potential_v2 included, must not change.
"""

import inspect
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

import fruit_gym  # noqa: F401 - registers the environments
from fruit_gym.envs import reward as reward_module
from fruit_gym.envs.pick_multi_strawb_hard import PickMultiStrawbHardEnv
from fruit_gym.envs.reward import RewardConfig, _phi_align, _phi_inbox, _phi_red, compute_reward
from student_rl.train_env import REWARD_MODES, TrainEnvConfig

ENV_ID = "PickMultiStrawbHardEnv-v1"
HOLD = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
POTENTIAL_SCALES = RewardConfig(use_potential_rewards=True).scales()
V3_KEYS = {"shaping_gamma": 0.992, "disp_tol_m": 0.025, "target_berry_grace_m": 0.05}
TERMS = tuple(POTENTIAL_SCALES)


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

def test_potential_v3_is_potential_v2_plus_three_kwargs():
    assert "potential_v3" in REWARD_MODES
    v2 = TrainEnvConfig(reward_mode="potential_v2", episode_limit=2500).env_kwargs()
    v3 = TrainEnvConfig(reward_mode="potential_v3", episode_limit=2500).env_kwargs()
    for key, value in V3_KEYS.items():
        assert v3.pop(key) == value
    assert v3 == v2
    assert v2["potential_stem_rule"] == "min_d_plus_rho" and v2["reward_scales"] == {"r_grasp": 50.0}
    # explicit reward_scales still win over the mode's r_grasp
    over = TrainEnvConfig(reward_mode="potential_v3", reward_scales={"r_grasp": 75, "r_col": 2}).env_kwargs()
    assert over["reward_scales"] == {"r_grasp": 75.0, "r_col": 2.0}
    # no other mode, potential_v2 included, gets the new keys
    for mode in ("dense", "potential", "staged", "hybrid", "potential_v2"):
        assert not set(V3_KEYS) & set(TrainEnvConfig(reward_mode=mode).env_kwargs()), mode


def test_contact_relief_defaults_are_off():
    cfg = RewardConfig()
    assert (cfg.shaping_gamma, cfg.disp_tol_m, cfg.target_berry_grace_m) == (0.99, 0.0, 0.0)
    params = inspect.signature(PickMultiStrawbHardEnv).parameters
    assert params["shaping_gamma"].default == 0.99
    assert params["disp_tol_m"].default == 0.0 and params["target_berry_grace_m"].default == 0.0


def test_potential_v3_env_config():
    env = make_mode_env("potential_v3", episode_limit=50)
    try:
        cfg = env.unwrapped.reward_cfg
        assert cfg.use_potential_rewards and cfg.reward_type == "dense"
        assert cfg.potential_stem_rule == "min_d_plus_rho" and cfg.disappear_delay_steps == 20
        assert (cfg.shaping_gamma, cfg.disp_tol_m, cfg.target_berry_grace_m) == (0.992, 0.025, 0.05)
        assert cfg.scales() == {**POTENTIAL_SCALES, "r_grasp": 50.0}
    finally:
        env.close()


def test_trainer_accepts_potential_v3_without_trainer_changes(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("dm_env")
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "DrM"))
    monkeypatch.syspath_prepend(str(root / "fruit-gym" / "student_rl"))
    import train_fruitgym

    assert train_fruitgym.parse_args(["--reward-mode", "potential_v3"]).reward_mode == "potential_v3"
    cfg = train_fruitgym.Config(reward_mode="potential_v3")
    cfg.finalize()
    cfg.validate()
    kwargs = cfg.env_config().env_kwargs()
    assert {k: kwargs[k] for k in V3_KEYS} == V3_KEYS
    assert train_fruitgym.REWARD_TERMS == TERMS  # same train.csv columns as potential


@pytest.mark.parametrize("name", ["disp_tol_m", "target_berry_grace_m"])
def test_contact_relief_settings_are_validated(name):
    for bad in (-0.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            RewardConfig(use_potential_rewards=True, **{name: bad})
    for mode in ("staged", "hybrid"):  # they replace r_col / r_dist: the setting would do nothing
        with pytest.raises(ValueError):
            RewardConfig(reward_type=mode, **{name: 0.05})
        RewardConfig(reward_type=mode, **{name: 0.0})
    with pytest.raises(ValueError):
        gym.make(ENV_ID, image_obs=False, ee_dof=4, reward_type="staged", **{name: 0.05})


# ---------------------------------------------------------------------------
# privileged info on a fake env (no MuJoCo)
# ---------------------------------------------------------------------------

STEMS = [[0.40, 0.00, 0.80], [0.30, 0.10, 0.80]]


def fake_env(tcp, stems, **cfg):
    """Just enough state for _compute_privileged_info: no contacts, identity gripper frame;
    fruit i has stem geom i and berry geom n + i, both at stems[i] until moved."""
    ids = {"pinch": 0, "long_pinch": 1, "left_pinch": 2, "right_pinch": 3}
    site_xpos = np.tile(np.asarray(tcp, dtype=float), (4, 1))
    site_xpos[2, 1] += 0.004
    site_xpos[3, 1] -= 0.004
    n = len(stems)
    geom_xpos = np.zeros((2 * n, 3))
    geom_xpos[:n] = stems
    geom_xpos[n:] = stems
    return SimpleNamespace(
        model=SimpleNamespace(site=lambda name: SimpleNamespace(id=ids[name])),
        data=SimpleNamespace(site_xpos=site_xpos, site_xmat=np.tile(np.eye(3).ravel(), (4, 1)),
                             geom_xpos=geom_xpos, ncon=0, contact=[]),
        fruit_instances={i: SimpleNamespace(stem_geom=i, fruit_geoms=[n + i]) for i in range(n)},
        red_blocks=list(range(n)),
        green_blocks=[],
        red_positions={i: np.array(s, dtype=float) for i, s in enumerate(stems)},
        green_positions={},
        reward_cfg=RewardConfig(use_potential_rewards=True, **cfg),
        _grasped_pending=set(),
        _pending_removals={},
    )


def test_closest_red_id_is_the_nearest_stem_and_none_without_ripe_fruit():
    # nearest is stem 1 (d 0.1118) although stem 0 has the smaller d + rho
    priv = reward_module._compute_privileged_info(fake_env([0.25, 0.0, 0.8], STEMS))
    assert priv["closest_red_id"] == 1 and priv["min_red_dist"] == pytest.approx(np.hypot(0.05, 0.10))
    priv = reward_module._compute_privileged_info(fake_env([0.39, 0.0, 0.8], STEMS))
    assert priv["closest_red_id"] == 0
    env = fake_env([0.25, 0.0, 0.8], STEMS)
    env.red_blocks = []
    priv = reward_module._compute_privileged_info(env)
    assert priv["closest_red_id"] is None and priv["min_red_dist"] == 0.0


def test_excess_displacement_ignores_the_per_fruit_tolerance():
    for tol in (0.0, 0.025):
        env = fake_env([0.25, 0.0, 0.8], STEMS, disp_tol_m=tol)
        env.data.geom_xpos[2, 2] += 0.010  # berry 0 moved 1 cm (inside the tolerance)
        env.data.geom_xpos[3, 0] += 0.040  # berry 1 moved 4 cm
        priv = reward_module._compute_privileged_info(env)
        assert priv["total_displacement"] == pytest.approx(0.050, abs=1e-12)
        if tol == 0.0:
            assert priv["excess_displacement"] == priv["total_displacement"]  # bitwise
        else:
            assert priv["excess_displacement"] == pytest.approx(0.015, abs=1e-12)


# ---------------------------------------------------------------------------
# compute_reward with a fixed privileged dict
# ---------------------------------------------------------------------------

def reward_env(**cfg):
    return SimpleNamespace(
        reward_cfg=RewardConfig(**cfg),
        # fruit 7: target, berry geoms 71/72; fruit 8: another ripe fruit; fruit 9: unripe
        fruit_instances={7: SimpleNamespace(stem_geom=70, fruit_geoms=[71, 72]),
                         8: SimpleNamespace(stem_geom=80, fruit_geoms=[81]),
                         9: SimpleNamespace(stem_geom=90, fruit_geoms=[91])},
        red_positions={},
        red_blocks=[7, 8],
        green_blocks=[9],
        gripper_vec=np.array([1.0, 0.0, 0.0, 0.0]),
        gripper_dict={
            "open": np.array([1.0, 0.0, 0.0, 0.0]),
            "closed": np.array([0.0, 1.0, 0.0, 0.0]),
            "opening": np.array([0.0, 0.0, 1.0, 0.0]),
            "closing": np.array([0.0, 0.0, 0.0, 1.0]),
        },
        gripper_state=0,
        prev_gripper_state=0,
        prev_action=np.zeros(5),
        _pending_removals={},
        _grasped_pending=set(),
        _ripe_fruits_picked=0,
        _unripe_fruits_picked=0,
    )


V3_CFG = dict(use_potential_rewards=True, potential_stem_rule="min_d_plus_rho", **V3_KEYS)
V2_CFG = dict(use_potential_rewards=True, potential_stem_rule="min_d_plus_rho")


def privileged(**over):
    priv = {
        "min_red_dist": 0.04, "radial_dist": 0.0, "pot_align": 0.0,
        "red_stems_in_box_count": 0, "green_stems_in_box_count": 0,
        "collision_detected": True, "touched_fruit_geoms": (71,), "held_fruit_ids": (),
        "closest_red_id": 7, "total_displacement": 0.0, "excess_displacement": 0.0,
        "good_grasp": False, "bad_grasp": False, "grasped_idx": None, "grasped_unripe_idx": None,
    }
    priv.update(over)
    return priv


def r_col(monkeypatch, cfg, **over):
    priv = privileged(**over)
    monkeypatch.setattr(reward_module, "_compute_privileged_info", lambda env: dict(priv))
    return compute_reward(reward_env(**cfg), np.zeros(5))[1]["r_col"]


def test_grace_exempts_only_the_target_berry_near_its_stem(monkeypatch):
    scale = POTENTIAL_SCALES["r_col"]
    assert r_col(monkeypatch, V3_CFG) == 0.0                                 # target berry, 4 cm
    assert r_col(monkeypatch, V3_CFG, touched_fruit_geoms=(71, 72)) == 0.0  # both target geoms
    assert r_col(monkeypatch, V2_CFG) == -scale                              # v2: still charged
    assert r_col(monkeypatch, V3_CFG, min_red_dist=0.05) == -scale          # not inside 5 cm
    assert r_col(monkeypatch, V3_CFG, touched_fruit_geoms=(71, 81)) == -scale  # another ripe berry too
    assert r_col(monkeypatch, V3_CFG, touched_fruit_geoms=(91,)) == -scale     # unripe berry
    assert r_col(monkeypatch, V3_CFG, touched_fruit_geoms=(81,)) == -scale     # only the other one
    # a held fruit's berry stays exempt, so target + held berry is not a collision
    assert r_col(monkeypatch, V3_CFG, touched_fruit_geoms=(71, 81), held_fruit_ids=(8,)) == 0.0
    # no ripe fruit left: no target, no crash, the collision is charged
    assert r_col(monkeypatch, V3_CFG, closest_red_id=None, min_red_dist=0.0) == -scale
    # no collision: nothing to exempt
    assert r_col(monkeypatch, V3_CFG, collision_detected=False, touched_fruit_geoms=()) == 0.0


def test_r_dist_uses_the_excess_displacement_only_under_v3(monkeypatch):
    priv = privileged(collision_detected=False, touched_fruit_geoms=(), total_displacement=0.10,
                      excess_displacement=0.04)
    monkeypatch.setattr(reward_module, "_compute_privileged_info", lambda env: dict(priv))
    n_fruit = 3
    _, info = compute_reward(reward_env(**V3_CFG), np.zeros(5))
    assert info["r_dist"] == pytest.approx(-np.tanh(20.0 * 0.04 / n_fruit))
    _, info = compute_reward(reward_env(**V2_CFG), np.zeros(5))
    assert info["r_dist"] == pytest.approx(-np.tanh(20.0 * 0.10 / n_fruit))


# ---------------------------------------------------------------------------
# real environment
# ---------------------------------------------------------------------------

def make_mode_env(mode, episode_limit=200):
    kwargs = TrainEnvConfig(reward_mode=mode, episode_limit=episode_limit).env_kwargs()
    kwargs["image_obs"] = False
    return gym.make(ENV_ID, **kwargs)


def scaled_potential(state):
    scales, priv = state.reward_cfg.scales(), reward_module.get_privileged_info(state)
    return (scales["r_red"] * _phi_red(priv) + scales["r_alignment"] * _phi_align(priv)
            + scales["r_in_box"] * _phi_inbox(priv))


def stored_potential(state):
    scales = state.reward_cfg.scales()
    return (scales["r_red"] * state._prev_phi_red + scales["r_alignment"] * state._prev_phi_align
            + scales["r_in_box"] * state._prev_phi_inbox)


def shaping(info):
    return info["r_red"] + info["r_alignment"] + info["r_in_box"]


def test_v3_differs_from_v2_by_the_proximity_cost_and_r_dist_tolerance_only():
    """Same actions in both modes: the physics is identical, and every reward term except the
    shaping and r_dist is bitwise equal (r_col too, unless a target-berry contact is excused)."""
    envs = {m: make_mode_env(m, episode_limit=400) for m in ("potential_v2", "potential_v3")}
    try:
        v2, v3 = envs["potential_v2"].unwrapped, envs["potential_v3"].unwrapped
        o2, _ = envs["potential_v2"].reset(seed=0)
        o3, _ = envs["potential_v3"].reset(seed=0)
        np.testing.assert_array_equal(o2["state"]["tcp_pose"], o3["state"]["tcp_pose"])
        assert stored_potential(v3) == stored_potential(v2)  # same Phi(s0): the reset is unchanged
        n_fruit = len(v3.red_blocks) + len(v3.green_blocks)
        rng = np.random.default_rng(1)
        for t in range(400):
            action = rng.uniform(-1.0, 1.0, size=HOLD.shape).astype(np.float32)
            action[-1] = -1.0 if t % 50 < 40 else 1.0
            (o2, r2, *_, i2), (o3, r3, *_, i3) = (envs[m].step(action) for m in envs)
            np.testing.assert_array_equal(o2["state"]["tcp_pose"], o3["state"]["tcp_pose"])
            priv = reward_module.get_privileged_info(v3)
            d_plus_rho = -(_phi_red(priv) + _phi_align(priv))
            assert i3["r_red"] + i3["r_alignment"] - i2["r_red"] - i2["r_alignment"] == pytest.approx(
                -0.2 * d_plus_rho, abs=1e-9)
            assert i3["r_in_box"] - i2["r_in_box"] == pytest.approx(0.002 * _phi_inbox(priv), abs=1e-12)
            assert i3["r_dist"] == pytest.approx(-np.tanh(20.0 * priv["excess_displacement"] / n_fruit),
                                                 rel=1e-12, abs=1e-15)
            assert i2["r_dist"] == pytest.approx(-np.tanh(20.0 * priv["total_displacement"] / n_fruit),
                                                 rel=1e-12, abs=1e-15)
            if i3["r_col"] != i2["r_col"]:  # only an excused target-berry contact may differ
                assert (i2["r_col"], i3["r_col"]) == (-1.0, 0.0) and priv["min_red_dist"] < 0.05
            for k in TERMS:
                if k not in ("r_red", "r_alignment", "r_in_box", "r_dist", "r_col"):
                    assert i3[k] == i2[k], k
            expected = (-0.2 * d_plus_rho + 0.002 * _phi_inbox(priv) + i3["r_dist"] - i2["r_dist"]
                        + i3["r_col"] - i2["r_col"])
            assert r3 - r2 == pytest.approx(expected, abs=1e-9)
    finally:
        for e in envs.values():
            e.close()


def test_v3_shaping_telescopes_with_its_own_discount():
    env = make_mode_env("potential_v3")
    try:
        env.reset(seed=0)
        state = env.unwrapped
        gamma = state.reward_cfg.shaping_gamma
        assert gamma == 0.992
        phi_0 = scaled_potential(state)
        assert stored_potential(state) == phi_0
        rng = np.random.default_rng(0)
        discounted = 0.0
        for t in range(200):
            action = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
            action[-1] = -1.0
            _, _, _, _, info = env.step(action)
            discounted += gamma**t * shaping(info)
            assert stored_potential(state) == pytest.approx(scaled_potential(state), rel=1e-12, abs=1e-12)
        assert discounted == pytest.approx(gamma**200 * scaled_potential(state) - phi_0, rel=1e-9, abs=1e-9)
    finally:
        env.close()


def test_v3_removing_the_last_ripe_fruit_ends_at_zero_without_error():
    env = make_mode_env("potential_v3")
    try:
        env.reset(seed=0)
        state = env.unwrapped
        last = state.red_blocks[0]
        state.red_blocks = [last]
        state._grasped_pending.add(last)
        state._pending_removals = {last: 1}
        reward_module.init_potentials(state)
        phi_0 = stored_potential(state)
        _, _, terminated, _, info = env.step(HOLD)
        assert terminated and info["success"]
        assert (state._prev_phi_red, state._prev_phi_align, state._prev_phi_inbox) == (0.0, 0.0, 0.0)
        assert shaping(info) == pytest.approx(-phi_0, rel=1e-9, abs=1e-9)
        priv = reward_module.get_privileged_info(state)
        assert priv["closest_red_id"] is None and priv["min_red_dist"] == 0.0
        _, info = compute_reward(state, HOLD)  # no ripe fruit left: the grace must not fail
        assert info["success"]
    finally:
        env.close()
