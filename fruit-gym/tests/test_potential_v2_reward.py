"""The potential_v2 reward mode: potential with r_grasp 50 and a continuous shaping potential.

potential_v2 = potential + exactly two changes:
* r_grasp 10 -> 50 (an override in the mode's reward_scales);
* the alignment potential is measured on the ripe stem k with the smallest d + rho instead of the
  nearest one, written as Phi_align = -(rho_k + d_k - min_red_dist).  Phi_red = -min_red_dist is
  unchanged, so Phi_red + Phi_align = -min_i(d_i + rho_i) does not jump when the nearest stem changes.
Potential mode itself must not change.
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
from fruit_gym.envs.reward import RewardConfig, _phi_align, _phi_red
from student_rl.train_env import REWARD_MODES, TrainEnvConfig

ENV_ID = "PickMultiStrawbHardEnv-v1"
HOLD = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
POTENTIAL_SCALES = RewardConfig(use_potential_rewards=True).scales()

# env_kwargs.json of the potential run 20261111_213021 (episode_limit 2500): must not change.
P1_ENV_KWARGS = {
    "max_episode_steps": 2500, "image_obs": True, "cameras": ["wrist1", "wrist2"], "width": 84, "height": 84,
    "ee_dof": 4, "reward_type": "dense", "randomize_domain": False, "include_privileged_obs": False,
    "gripper_pause": False, "discrete_gripper": True, "render_mode": "rgb_array",
    "use_potential_rewards": True, "physics_dt": 0.001,
}


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

def test_potential_mode_kwargs_and_scales_are_unchanged():
    kwargs = TrainEnvConfig(reward_mode="potential", episode_limit=2500).env_kwargs()
    assert kwargs == P1_ENV_KWARGS
    assert list(kwargs) == list(P1_ENV_KWARGS)  # same key order: env_kwargs.json is byte-identical
    assert POTENTIAL_SCALES["r_grasp"] == 10.0 and POTENTIAL_SCALES["r_red"] == 100.0
    assert RewardConfig().potential_stem_rule == "nearest"
    assert inspect.signature(PickMultiStrawbHardEnv).parameters["potential_stem_rule"].default == "nearest"


def test_potential_v2_is_potential_plus_two_kwargs():
    assert "potential_v2" in REWARD_MODES
    v2 = TrainEnvConfig(reward_mode="potential_v2", episode_limit=2500).env_kwargs()
    assert v2.pop("potential_stem_rule") == "min_d_plus_rho"
    assert v2.pop("reward_scales") == {"r_grasp": 50.0}
    assert v2 == P1_ENV_KWARGS
    # explicit reward_scales still win over the mode's r_grasp
    over = TrainEnvConfig(reward_mode="potential_v2", reward_scales={"r_grasp": 75, "r_col": 2}).env_kwargs()
    assert over["reward_scales"] == {"r_grasp": 75.0, "r_col": 2.0}
    # the other modes never get the new keys
    for mode in ("dense", "potential", "staged", "hybrid"):
        kwargs = TrainEnvConfig(reward_mode=mode).env_kwargs()
        assert "potential_stem_rule" not in kwargs and "reward_scales" not in kwargs


def test_potential_v2_scales_differ_from_potential_only_in_r_grasp():
    kwargs = TrainEnvConfig(reward_mode="potential_v2", episode_limit=50).env_kwargs()
    kwargs["image_obs"] = False
    env = gym.make(ENV_ID, **kwargs)
    try:
        cfg = env.unwrapped.reward_cfg
        assert cfg.use_potential_rewards and cfg.reward_type == "dense"
        assert cfg.potential_stem_rule == "min_d_plus_rho"
        assert cfg.shaping_gamma == 0.99 and cfg.disappear_delay_steps == 20
        assert cfg.scales() == {**POTENTIAL_SCALES, "r_grasp": 50.0}
    finally:
        env.close()


def test_trainer_accepts_potential_v2_without_trainer_changes(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("dm_env")
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "DrM"))
    monkeypatch.syspath_prepend(str(root / "fruit-gym" / "student_rl"))
    import train_fruitgym

    assert train_fruitgym.parse_args(["--reward-mode", "potential_v2"]).reward_mode == "potential_v2"
    cfg = train_fruitgym.Config(reward_mode="potential_v2")
    cfg.finalize()
    cfg.validate()
    kwargs = cfg.env_config().env_kwargs()
    assert kwargs["potential_stem_rule"] == "min_d_plus_rho" and kwargs["reward_scales"] == {"r_grasp": 50.0}
    assert train_fruitgym.REWARD_TERMS == tuple(POTENTIAL_SCALES)  # same train.csv columns as potential


def test_stem_rule_is_validated():
    with pytest.raises(ValueError):
        RewardConfig(use_potential_rewards=True, potential_stem_rule="softmin")
    with pytest.raises(ValueError):  # no potential shaping: the rule would silently do nothing
        RewardConfig(potential_stem_rule="min_d_plus_rho")
    with pytest.raises(ValueError):
        gym.make(ENV_ID, image_obs=False, ee_dof=4, reward_type="staged", potential_stem_rule="min_d_plus_rho")


# ---------------------------------------------------------------------------
# geometry on a fake env (no MuJoCo)
# ---------------------------------------------------------------------------

def fake_env(tcp, stems, rule):
    """Just enough state for _compute_privileged_info: no contacts, identity gripper frame
    (gripper_y = +y), fruit ids are the indices of `stems`."""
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
        reward_cfg=RewardConfig(use_potential_rewards=True, potential_stem_rule=rule),
        _grasped_pending=set(),
        _pending_removals={},
    )


# Stem A is straight ahead (rho 0); stem B is 0.1 m to the side.  Along this line the nearest
# stem changes from B to A at x = 0.30, where rho of the nearest stem jumps from 0.1 to 0.
STEMS = [[0.40, 0.00, 0.80], [0.30, 0.10, 0.80]]


def sweep(rule, xs):
    env = fake_env([xs[0], 0.0, 0.80], STEMS, rule)
    rows = []
    for x in xs:
        env.data.site_xpos[:, 0] = x
        priv = reward_module._compute_privileged_info(env)
        rows.append((_phi_red(priv), _phi_align(priv), priv["min_red_dist"], priv["radial_dist"]))
    return np.array(rows)


def test_shaping_potential_is_continuous_where_the_nearest_stem_changes():
    xs = np.linspace(0.25, 0.35, 1001)  # 0.1 mm steps
    step = xs[1] - xs[0]
    nearest, v2 = sweep("nearest", xs), sweep("min_d_plus_rho", xs)
    # nearest stem: a 0.1 m jump of Phi (10 reward units at scale 100)
    assert np.max(np.abs(np.diff(nearest[:, 0] + nearest[:, 1]))) > 0.05
    # min(d + rho): |grad(d + rho)| <= 2, so a 0.1 mm step moves Phi by at most 0.2 mm;
    # each term is continuous on its own (Phi_red: 1-Lipschitz, Phi_align: 3-Lipschitz)
    assert np.max(np.abs(np.diff(v2[:, 0] + v2[:, 1]))) <= 2.0 * step + 1e-12
    assert np.max(np.abs(np.diff(v2[:, 0]))) <= step + 1e-12
    assert np.max(np.abs(np.diff(v2[:, 1]))) <= 3.0 * step + 1e-12
    np.testing.assert_allclose(v2[:, 0] + v2[:, 1],
                               -np.minimum(0.40 - xs, np.hypot(0.30 - xs, 0.10) + 0.10), atol=1e-12)
    # Phi_red, min_red_dist and radial_dist (close bonus, privileged obs) are exactly as before
    np.testing.assert_array_equal(v2[:, [0, 2, 3]], nearest[:, [0, 2, 3]])


def test_pot_align_exists_only_under_the_new_rule_and_vanishes_with_the_last_stem():
    nearest = reward_module._compute_privileged_info(fake_env([0.25, 0.0, 0.8], STEMS, "nearest"))
    assert "pot_align" not in nearest
    v2 = reward_module._compute_privileged_info(fake_env([0.25, 0.0, 0.8], STEMS, "min_d_plus_rho"))
    # nearest is B (d 0.1118, rho 0.1); the shaping stem is A (d 0.15, rho 0)
    assert v2["min_red_dist"] == pytest.approx(np.hypot(0.05, 0.10)) and v2["radial_dist"] == pytest.approx(0.10)
    assert v2["pot_align"] == pytest.approx(0.15 - np.hypot(0.05, 0.10))
    assert _phi_red(v2) + _phi_align(v2) == pytest.approx(-0.15)
    env = fake_env([0.25, 0.0, 0.8], STEMS, "min_d_plus_rho")
    env.red_blocks = []
    empty = reward_module._compute_privileged_info(env)
    assert empty["pot_align"] == 0.0
    assert _phi_red(empty) == 0.0 and _phi_align(empty) == 0.0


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
            + scales["r_in_box"] * reward_module._phi_inbox(priv))


def stored_potential(state):
    scales = state.reward_cfg.scales()
    return (scales["r_red"] * state._prev_phi_red + scales["r_alignment"] * state._prev_phi_align
            + scales["r_in_box"] * state._prev_phi_inbox)


def shaping(info):
    return info["r_red"] + info["r_alignment"] + info["r_in_box"]


def test_idle_rollout_pays_exactly_what_potential_pays():
    envs = {m: make_mode_env(m, episode_limit=100) for m in ("potential", "potential_v2")}
    try:
        states = {m: e.unwrapped for m, e in envs.items()}
        for e in envs.values():
            e.reset(seed=0)
        assert stored_potential(states["potential_v2"]) == stored_potential(states["potential"])
        for _ in range(100):
            out = {m: e.step(HOLD) for m, e in envs.items()}
            (_, r_p, *_, i_p), (_, r_v, *_, i_v) = out["potential"], out["potential_v2"]
            assert r_v == r_p  # r_grasp is 0 on this path, so the scale change cannot show
            for k in POTENTIAL_SCALES:
                assert i_v[k] == i_p[k], k
    finally:
        for e in envs.values():
            e.close()


def test_potential_v2_reset_shaping_telescopes_and_r_red_matches_potential():
    env, ref = make_mode_env("potential_v2"), make_mode_env("potential")
    try:
        env.reset(seed=0)
        ref.reset(seed=0)
        state = env.unwrapped
        gamma = state.reward_cfg.shaping_gamma
        priv = reward_module.get_privileged_info(state)
        assert (state._prev_phi_red, state._prev_phi_align) == (-priv["min_red_dist"], -priv["pot_align"])
        phi_0 = scaled_potential(state)
        assert stored_potential(state) == phi_0
        rng = np.random.default_rng(0)
        discounted, other_stem = 0.0, 0
        for t in range(200):
            action = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
            action[-1] = -1.0
            _, _, terminated, truncated, info = env.step(action)
            _, _, _, _, info_ref = ref.step(action)
            assert info["r_red"] == info_ref["r_red"]  # Phi_red is the nearest-stem distance in both
            discounted += gamma**t * shaping(info)
            assert stored_potential(state) == pytest.approx(scaled_potential(state), rel=1e-12, abs=1e-12)
            priv = reward_module.get_privileged_info(state)
            other_stem += priv["pot_align"] != priv["radial_dist"]
        assert other_stem > 0  # the rollout did use a stem other than the nearest one
        assert discounted == pytest.approx(gamma**200 * scaled_potential(state) - phi_0, rel=1e-9, abs=1e-9)
    finally:
        env.close()
        ref.close()


def test_potential_v2_rebases_on_the_post_removal_fruit_set_and_ends_at_zero():
    env = make_mode_env("potential_v2")
    try:
        env.reset(seed=0)
        state = env.unwrapped
        gamma = state.reward_cfg.shaping_gamma
        tcp = state.data.site("long_pinch").xpos
        gy = state.data.site("pinch").xmat.reshape(3, 3)[:, 1]

        def d_plus_rho(fid):
            vec = state.data.geom_xpos[int(state.fruit_instances[fid].stem_geom)] - tcp
            return np.linalg.norm(vec) + abs(vec @ gy)

        # remove the shaping stem itself, so the potential has to move to the next one
        fid = min(state.red_blocks, key=d_plus_rho)
        state._grasped_pending.add(fid)
        state._pending_removals = {fid: 1}
        phi_prev = stored_potential(state)
        _, _, terminated, _, info = env.step(HOLD)
        assert not terminated and fid not in state.red_blocks
        phi_now = scaled_potential(state)
        assert stored_potential(state) == pytest.approx(phi_now, rel=1e-12, abs=1e-12)
        assert shaping(info) == pytest.approx(gamma * phi_now - phi_prev, rel=1e-9, abs=1e-9)

        # last ripe fruit removed: Phi = 0, so the episode's shaping telescopes to -Phi(s_0)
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
