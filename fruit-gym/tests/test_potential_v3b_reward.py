"""The potential_v3b reward mode: potential_v3 with two of its scalars changed.

potential_v3b = potential_v3 + exactly two settings:
* shaping_gamma 0.992 -> 1.0: with the scaled potential Phi = -100 * min_i(d_i + rho_i) + Phi_inbox,
  F = Phi(s') - Phi(s) = [0.99 * Phi(s') - Phi(s)] + 0.01 * Phi(s'), i.e. the exact 0.99 shaping plus
  a cost of 1.0 * min_i(d_i + rho_i)(s') and a bonus of 0.01 * Phi_inbox(s') per step (5x v3's
  0.2 / 0.002); the undiscounted shaping sum telescopes to Phi_T - Phi_0;
* r_grasp 50 -> 100.
The change lives in student_rl/train_env.py only; every other mode, potential_v3 included, must
not change.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

import fruit_gym  # noqa: F401 - registers the environments
from fruit_gym.envs import reward as reward_module
from fruit_gym.envs.reward import RewardConfig, _phi_align, _phi_inbox, _phi_red, compute_reward
from student_rl.train_env import POTENTIAL_MODES, REWARD_MODES, TrainEnvConfig

ENV_ID = "PickMultiStrawbHardEnv-v1"
HOLD = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
POTENTIAL_SCALES = RewardConfig(use_potential_rewards=True).scales()
TERMS = tuple(POTENTIAL_SCALES)
SHAPING = ("r_red", "r_alignment", "r_in_box")
V3_RUN = Path(__file__).resolve().parents[1] / "student_rl" / "runs" / "20261204_022226_wrist1-wrist2_seed17"


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

def test_potential_v3b_is_potential_v3_with_two_scalars_changed():
    assert "potential_v3b" in REWARD_MODES and "potential_v3b" in POTENTIAL_MODES
    v3 = TrainEnvConfig(reward_mode="potential_v3", episode_limit=2500).env_kwargs()
    v3b = TrainEnvConfig(reward_mode="potential_v3b", episode_limit=2500).env_kwargs()
    assert list(v3b) == list(v3)  # same keys in the same order
    assert v3b["shaping_gamma"] == 1.0 and v3b["reward_scales"] == {"r_grasp": 100.0}
    assert {k: v for k, v in v3b.items() if k not in ("shaping_gamma", "reward_scales")} == {
        k: v for k, v in v3.items() if k not in ("shaping_gamma", "reward_scales")}
    # explicit reward_scales still win over the mode's r_grasp
    over = TrainEnvConfig(reward_mode="potential_v3b", reward_scales={"r_grasp": 75, "r_col": 2}).env_kwargs()
    assert over["reward_scales"] == {"r_grasp": 75.0, "r_col": 2.0}


def test_potential_v3_is_unchanged():
    v3 = TrainEnvConfig(reward_mode="potential_v3", episode_limit=2500).env_kwargs()
    assert (v3["shaping_gamma"], v3["disp_tol_m"], v3["target_berry_grace_m"]) == (0.992, 0.025, 0.05)
    assert v3["potential_stem_rule"] == "min_d_plus_rho" and v3["reward_scales"] == {"r_grasp": 50.0}
    for mode in ("dense", "potential", "staged", "hybrid", "potential_v2"):
        kwargs = TrainEnvConfig(reward_mode=mode).env_kwargs()
        assert "shaping_gamma" not in kwargs, mode
        assert kwargs.get("reward_scales", {}).get("r_grasp") in (None, 50.0), mode


# env_kwargs.json of the potential_v3 run (runs/20261204_022226_wrist1-wrist2_seed17)
RECORDED_V3_KWARGS = {
    "max_episode_steps": 2500, "image_obs": True, "cameras": ["wrist1", "wrist2"], "width": 84,
    "height": 84, "ee_dof": 4, "reward_type": "dense", "randomize_domain": False,
    "include_privileged_obs": False, "gripper_pause": False, "discrete_gripper": True,
    "render_mode": "rgb_array", "use_potential_rewards": True, "physics_dt": 0.001,
    "potential_stem_rule": "min_d_plus_rho", "shaping_gamma": 0.992, "disp_tol_m": 0.025,
    "target_berry_grace_m": 0.05, "reward_scales": {"r_grasp": 50.0},
}


def test_potential_v3_matches_the_recorded_v3_run():
    v3 = TrainEnvConfig(reward_mode="potential_v3", episode_limit=2500, cameras=("wrist1", "wrist2"),
                        resolution=84).env_kwargs()
    assert json.loads(json.dumps(v3)) == RECORDED_V3_KWARGS
    v3b = TrainEnvConfig(reward_mode="potential_v3b", episode_limit=2500, cameras=("wrist1", "wrist2"),
                         resolution=84).env_kwargs()
    assert json.loads(json.dumps(v3b)) == {**RECORDED_V3_KWARGS, "shaping_gamma": 1.0,
                                           "reward_scales": {"r_grasp": 100.0}}
    path = V3_RUN / "env_kwargs.json"  # the run folder is git-ignored; compare when it is present
    if path.is_file():
        assert json.loads(path.read_text()) == RECORDED_V3_KWARGS


def test_potential_v3b_env_config():
    env = make_mode_env("potential_v3b", episode_limit=50)
    try:
        cfg = env.unwrapped.reward_cfg
        assert cfg.use_potential_rewards and cfg.reward_type == "dense"
        assert cfg.potential_stem_rule == "min_d_plus_rho" and cfg.disappear_delay_steps == 20
        assert (cfg.shaping_gamma, cfg.disp_tol_m, cfg.target_berry_grace_m) == (1.0, 0.025, 0.05)
        assert cfg.scales() == {**POTENTIAL_SCALES, "r_grasp": 100.0}
    finally:
        env.close()


def test_trainer_accepts_potential_v3b_without_trainer_changes(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("dm_env")
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "DrM"))
    monkeypatch.syspath_prepend(str(root / "fruit-gym" / "student_rl"))
    import train_fruitgym

    assert train_fruitgym.parse_args(["--reward-mode", "potential_v3b"]).reward_mode == "potential_v3b"
    cfg = train_fruitgym.Config(reward_mode="potential_v3b")
    cfg.finalize()
    cfg.validate()
    kwargs = cfg.env_config().env_kwargs()
    assert kwargs["shaping_gamma"] == 1.0 and kwargs["reward_scales"] == {"r_grasp": 100.0}
    assert train_fruitgym.REWARD_TERMS == TERMS  # same train.csv columns as potential_v3


# ---------------------------------------------------------------------------
# compute_reward with a fixed privileged dict (no MuJoCo)
# ---------------------------------------------------------------------------

def mode_reward_cfg(mode):
    kwargs = TrainEnvConfig(reward_mode=mode).env_kwargs()
    keys = ("use_potential_rewards", "potential_stem_rule", "shaping_gamma", "disp_tol_m",
            "target_berry_grace_m", "reward_scales")
    return RewardConfig(**{k: kwargs[k] for k in keys if k in kwargs})


def credit_env(cfg, picked):
    return SimpleNamespace(
        reward_cfg=cfg,
        fruit_instances={7: SimpleNamespace(stem_geom=70, fruit_geoms=[71]),
                         9: SimpleNamespace(stem_geom=90, fruit_geoms=[91])},
        red_positions={7: np.array([0.3, 0.0, 0.8])},
        red_blocks=[7],
        green_blocks=[9],
        gripper_vec=np.array([0.0, 1.0, 0.0, 0.0]),
        gripper_dict={
            "open": np.array([1.0, 0.0, 0.0, 0.0]),
            "closed": np.array([0.0, 1.0, 0.0, 0.0]),
            "opening": np.array([0.0, 0.0, 1.0, 0.0]),
            "closing": np.array([0.0, 0.0, 0.0, 1.0]),
        },
        gripper_state=1,
        prev_gripper_state=1,
        prev_action=np.zeros(5),
        _pending_removals={},
        _grasped_pending=set(),
        _ripe_fruits_picked=picked,
        _unripe_fruits_picked=0,
        _prev_phi_red=-0.01,
        _prev_phi_align=0.0,
        _prev_phi_inbox=0.0,
    )


def credit_priv():
    return {
        "min_red_dist": 0.01, "radial_dist": 0.0, "pot_align": 0.0,
        "red_stems_in_box_count": 1, "green_stems_in_box_count": 0,
        "collision_detected": False, "touched_fruit_geoms": (), "held_fruit_ids": (7,),
        "closest_red_id": 7, "total_displacement": 0.0, "excess_displacement": 0.0,
        "good_grasp": True, "bad_grasp": False, "grasped_idx": 7, "grasped_unripe_idx": None,
    }


@pytest.mark.parametrize("picked", [0, 1, 2, 3])
def test_a_credited_pick_pays_100_under_v3b_and_50_under_v3(monkeypatch, picked):
    monkeypatch.setattr(reward_module, "_compute_privileged_info", lambda env: credit_priv())
    monkeypatch.setattr(reward_module, "_fruit_rep_pos", lambda env, gid: np.array([0.3, 0.0, 0.8]))
    infos = {}
    for mode in ("potential_v3", "potential_v3b"):
        env = credit_env(mode_reward_cfg(mode), picked)
        reward, info = compute_reward(env, np.zeros(5))
        assert reward == pytest.approx(sum(info[k] for k in TERMS), abs=1e-12)
        assert info["ripe_fruits_picked"] == picked + 1 and env._grasped_pending == {7}
        _, again = compute_reward(env, np.zeros(5))  # the same fruit is credited once only
        assert again["r_grasp"] == 0.0 and again["ripe_fruits_picked"] == picked + 1
        infos[mode] = info
    assert infos["potential_v3"]["r_grasp"] == 50.0 and infos["potential_v3b"]["r_grasp"] == 100.0
    for k in TERMS:
        if k not in ("r_grasp",) + SHAPING:
            assert infos["potential_v3b"][k] == infos["potential_v3"][k], k


def test_v3b_bad_grasp_is_charged_as_in_v3(monkeypatch):
    priv = dict(credit_priv(), good_grasp=False, bad_grasp=True, grasped_idx=None, grasped_unripe_idx=9)
    monkeypatch.setattr(reward_module, "_compute_privileged_info", lambda env: dict(priv))
    infos = {m: compute_reward(credit_env(mode_reward_cfg(m), 2), np.zeros(5))[1]
             for m in ("potential_v3", "potential_v3b")}
    for info in infos.values():
        assert info["r_grasp"] == 0.0 and info["ripe_fruits_picked"] == 2 and info["unripe_fruits_picked"] == 1
    assert infos["potential_v3b"]["r_bad_grasp"] == infos["potential_v3"]["r_bad_grasp"] < 0.0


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


def test_v3b_differs_from_v3_by_the_proximity_cost_and_r_grasp_only():
    """Same actions in both modes: the physics is identical, every reward term except the shaping
    and r_grasp is bitwise equal and the shaping differs by 0.008 * Phi(s').  (These random actions
    never credit a pick; the credit and the removal are covered by the tests below.)"""
    envs = {m: make_mode_env(m, episode_limit=400) for m in ("potential_v3", "potential_v3b")}
    try:
        v3, v3b = envs["potential_v3"].unwrapped, envs["potential_v3b"].unwrapped
        o3, _ = envs["potential_v3"].reset(seed=0)
        ob, _ = envs["potential_v3b"].reset(seed=0)
        np.testing.assert_array_equal(o3["state"]["tcp_pose"], ob["state"]["tcp_pose"])
        assert stored_potential(v3b) == stored_potential(v3)  # same Phi(s0): the reset is unchanged
        rng = np.random.default_rng(1)
        for t in range(400):
            action = rng.uniform(-1.0, 1.0, size=HOLD.shape).astype(np.float32)
            action[-1] = -1.0 if t % 50 < 40 else 1.0
            (o3, r3, *_, i3), (ob, rb, *_, ib) = (envs[m].step(action) for m in envs)
            np.testing.assert_array_equal(o3["state"]["tcp_pose"], ob["state"]["tcp_pose"])
            priv = reward_module.get_privileged_info(v3b)
            d_plus_rho = -(_phi_red(priv) + _phi_align(priv))
            assert ib["r_red"] + ib["r_alignment"] - i3["r_red"] - i3["r_alignment"] == pytest.approx(
                -0.8 * d_plus_rho, abs=1e-9)
            assert ib["r_in_box"] - i3["r_in_box"] == pytest.approx(0.008 * _phi_inbox(priv), abs=1e-12)
            assert ib["r_grasp"] == 2.0 * i3["r_grasp"]
            for k in TERMS:
                if k not in SHAPING + ("r_grasp",):
                    assert ib[k] == i3[k], k
            for k in ("ripe_fruits_picked", "unripe_fruits_picked", "success"):
                assert ib[k] == i3[k], k
            expected = -0.8 * d_plus_rho + 0.008 * _phi_inbox(priv) + ib["r_grasp"] - i3["r_grasp"]
            assert rb - r3 == pytest.approx(expected, abs=1e-9)
    finally:
        for e in envs.values():
            e.close()


def test_v3b_has_no_standing_drip_on_a_frozen_state():
    """Two reward evaluations of the same physics state: under v3b the second shaping is zero,
    under v3 it is (0.992 - 1) * Phi.  (A zero action is not a hold in this env: the arm creeps.)"""
    for mode, gamma in (("potential_v3b", 1.0), ("potential_v3", 0.992)):
        env = make_mode_env(mode)
        try:
            env.reset(seed=0)
            state = env.unwrapped
            compute_reward(state, HOLD)
            phi = stored_potential(state)
            _, info = compute_reward(state, HOLD)
            assert shaping(info) == pytest.approx((gamma - 1.0) * phi, rel=1e-12, abs=1e-12)
            if mode == "potential_v3b":
                assert abs(shaping(info)) < 1e-12
        finally:
            env.close()


def test_v3b_shaping_telescopes_undiscounted():
    env = make_mode_env("potential_v3b")
    try:
        env.reset(seed=0)
        state = env.unwrapped
        assert state.reward_cfg.shaping_gamma == 1.0
        phi_0 = scaled_potential(state)
        assert stored_potential(state) == phi_0
        rng = np.random.default_rng(0)
        total = 0.0
        for _ in range(200):
            action = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
            action[-1] = -1.0
            _, _, _, _, info = env.step(action)
            total += shaping(info)
            assert stored_potential(state) == pytest.approx(scaled_potential(state), rel=1e-12, abs=1e-12)
        assert total == pytest.approx(scaled_potential(state) - phi_0, rel=1e-9, abs=1e-9)
    finally:
        env.close()


def test_v3b_rebase_after_removing_a_fruit_that_is_not_the_last():
    """A pick's removal with ripe fruit left: the rebase re-evaluates Phi on the new fruit set, the
    v3b shaping of that step is exactly Phi_after - Phi_before, and v3b - v3 is still 0.008 * Phi."""
    envs = {m: make_mode_env(m) for m in ("potential_v3", "potential_v3b")}
    try:
        states = {}
        for mode, env in envs.items():
            env.reset(seed=0)
            state = env.unwrapped
            fid = reward_module.get_privileged_info(state)["closest_red_id"]
            state._grasped_pending.add(fid)
            state._pending_removals = {fid: 1}
            states[mode] = (state, fid, len(state.red_blocks), stored_potential(state))
        v3, fid3, n3, _ = states["potential_v3"]
        v3b, fidb, nb, phi_before = states["potential_v3b"]
        assert fid3 == fidb and n3 == nb >= 2
        (_, _, t3, _, i3), (_, _, tb, _, ib) = (envs[m].step(HOLD) for m in envs)
        assert not t3 and not tb
        assert fidb not in v3b.red_blocks and len(v3b.red_blocks) == nb - 1 == len(v3.red_blocks)
        phi_after = stored_potential(v3b)
        assert phi_after == stored_potential(v3)
        assert phi_after == pytest.approx(scaled_potential(v3b), rel=1e-12, abs=1e-12)
        assert shaping(ib) == pytest.approx(phi_after - phi_before, rel=1e-9, abs=1e-9)
        assert shaping(ib) - shaping(i3) == pytest.approx(0.008 * phi_after, rel=1e-9, abs=1e-9)
    finally:
        for e in envs.values():
            e.close()


def test_v3b_removing_the_last_ripe_fruit_ends_at_zero_without_error():
    env = make_mode_env("potential_v3b")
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
    finally:
        env.close()
