"""The episode reward that is logged and shown: sums of student_rl.returns.task_reward.

The environment reports the potential-based shaping inside each step's reward as info["shaping"]
(and the weighted potentials before and after the step); task_reward = reward - shaping. The
environment's reward, physics and random state must be exactly as before.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import fruit_gym  # noqa: F401 - registers the environments
from fruit_gym.envs import pick_multi_strawb_hard as hard_env_module
from fruit_gym.envs import reward as reward_module
from fruit_gym.envs.reward import _phi_align, _phi_inbox, _phi_red
from student_rl.returns import task_reward
from student_rl.train_env import TrainEnvConfig

ENV_ID = "PickMultiStrawbHardEnv-v1"
HOLD = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
POTENTIAL_KEYS = ("r_red", "r_alignment", "r_in_box")
ROOT = Path(__file__).resolve().parents[2]


def make_mode_env(mode, episode_limit=300, **extra):
    kwargs = TrainEnvConfig(reward_mode=mode, episode_limit=episode_limit).env_kwargs()
    kwargs.update(image_obs=False, **extra)
    return gym.make(ENV_ID, **kwargs)


def physics_potential(state):
    """Phi of the current state, recomputed from the simulation (not from the stored values)."""
    scales, priv = state.reward_cfg.scales(), reward_module.get_privileged_info(state)
    return (scales["r_red"] * _phi_red(priv) + scales["r_alignment"] * _phi_align(priv)
            + scales["r_in_box"] * _phi_inbox(priv))


def rest_of_reward(info, shaping_keys):
    return sum(v for k, v in info.items() if k.startswith("r_") and k not in shaping_keys)


def random_actions(n, seed):
    rng = np.random.default_rng(seed)
    for t in range(n):
        action = rng.uniform(-1.0, 1.0, size=HOLD.shape).astype(np.float32)
        action[-1] = -1.0 if t % 50 < 40 else 1.0
        yield action


def force_removal(state, fid, delay=1):
    """Credit ripe fruit `fid` as picked so the env removes it after `delay` steps."""
    state._grasped_pending.add(fid)
    state._pending_removals[fid] = delay


def test_task_reward_is_the_reward_without_its_shaping():
    assert task_reward(-2.5, {}) == -2.5  # nothing reported: the reward as it is
    assert task_reward(1.0, {"shaping": -0.75}) == 1.75


@pytest.mark.parametrize("mode", ["potential", "potential_v2", "potential_v3", "potential_v3b", "potential_v3ve"])
def test_potential_modes_report_their_shaping_and_potentials_exactly(mode):
    env = make_mode_env(mode)
    try:
        env.reset(seed=0)
        state = env.unwrapped
        gamma_s = state.reward_cfg.shaping_gamma
        phi = physics_potential(state)
        assert reward_module.shaping_potential(state) == pytest.approx(phi, abs=1e-9)  # Phi(s0) of the reset
        for t, action in enumerate(random_actions(160, seed=1)):
            if t == 80:  # a removal in the middle of the episode (another ripe fruit stays)
                force_removal(state, state.red_blocks[0])
            _, reward, terminated, truncated, info = env.step(action)
            assert info["shaping_phi_prev"] == pytest.approx(phi, abs=1e-9)
            phi = physics_potential(state)  # after any removal: the remaining fruit only
            assert info["shaping_phi_next"] == pytest.approx(phi, abs=1e-9)
            assert info["shaping"] == pytest.approx(sum(info[k] for k in POTENTIAL_KEYS), abs=1e-12)
            assert info["shaping"] == pytest.approx(gamma_s * phi - info["shaping_phi_prev"], abs=1e-9)
            assert task_reward(reward, info) == pytest.approx(rest_of_reward(info, POTENTIAL_KEYS), abs=1e-9)
            assert not (terminated or truncated)
        assert len(state.red_blocks) >= 1  # the forced removal happened and fruit remain
    finally:
        env.close()


def test_last_removal_ends_at_zero_potential():
    env = make_mode_env("potential_v3ve")
    try:
        env.reset(seed=0)
        state = env.unwrapped
        last = state.red_blocks[0]
        state.red_blocks = [last]
        force_removal(state, last)
        reward_module.init_potentials(state)
        phi_0 = reward_module.shaping_potential(state)
        _, reward, terminated, _, info = env.step(HOLD)
        assert terminated and info["success"]
        assert info["shaping_phi_prev"] == phi_0 and info["shaping_phi_next"] == 0.0
        assert info["shaping"] == pytest.approx(-phi_0, abs=1e-9)
        assert task_reward(reward, info) == pytest.approx(rest_of_reward(info, POTENTIAL_KEYS), abs=1e-9)
    finally:
        env.close()


def test_hybrid_reports_r_shaping_including_the_jump_at_a_pick():
    env = make_mode_env("hybrid")
    try:
        env.reset(seed=0)
        state = env.unwrapped
        assert reward_module.shaping_potential(state) == 100.0 * state._hybrid_prev_phi
        for t, action in enumerate(random_actions(40, seed=3)):
            if t == 20:
                state._ripe_fruits_picked += 1  # the potential counts picks: +0.5 m x 100 at once
            _, reward, *_, info = env.step(action)
            assert info["shaping"] == info["r_shaping"]
            assert info["r_shaping"] == pytest.approx(info["shaping_phi_next"] - info["shaping_phi_prev"], abs=1e-9)
            if t == 20:
                assert info["r_shaping"] > 40.0
            # hybrid's terms are Python floats plus float32 action costs, so the env adds them in float32
            # (NumPy 2 promotion): its reward differs from a float64 re-sum of the terms by float32
            # rounding, ~4e-6 on the step with the +50 pick jump
            assert task_reward(reward, info) == pytest.approx(rest_of_reward(info, ("r_shaping",)), abs=1e-4)
    finally:
        env.close()


@pytest.mark.parametrize("mode", ["dense", "staged"])
def test_modes_without_potential_shaping_report_zero(mode):
    env = make_mode_env(mode)
    try:
        env.reset(seed=0)
        for action in random_actions(60, seed=2):
            _, reward, *_, info = env.step(action)
            assert info["shaping"] == info["shaping_phi_prev"] == info["shaping_phi_next"] == 0.0
            assert task_reward(reward, info) == reward
    finally:
        env.close()


def test_sparse_reward_reports_no_shaping():
    env = gym.make(ENV_ID, image_obs=False, ee_dof=4, reward_type="sparse", max_episode_steps=50)
    try:
        env.reset(seed=0)
        for action in random_actions(20, seed=5):
            _, reward, *_, info = env.step(action)
            assert info["shaping"] == 0.0 and task_reward(reward, info) == reward
    finally:
        env.close()


def _rollout(mode, monkeypatch=None):
    """Rewards, info terms, joint state and RNG state of a fixed action sequence with a removal."""
    env = make_mode_env(mode)
    out = []
    try:
        env.reset(seed=0)
        state = env.unwrapped
        for t, action in enumerate(random_actions(120, seed=4)):
            if t == 60 and state.red_blocks:
                force_removal(state, state.red_blocks[0])
            _, reward, terminated, truncated, info = env.step(action)
            terms = {k: v for k, v in info.items() if not k.startswith("shaping")}
            out.append((reward, terms, terminated, truncated, state.data.qpos.copy(), state.data.qvel.copy(),
                        state.np_random.bit_generator.state["state"]))
    finally:
        env.close()
    return out


@pytest.mark.parametrize("mode", ["potential_v3ve", "hybrid", "dense"])
def test_reporting_the_shaping_leaves_reward_physics_and_rng_unchanged(mode, monkeypatch):
    real = _rollout(mode)
    # the same rollout with the new reads replaced by constants: what the env did before this change
    monkeypatch.setattr(hard_env_module, "shaping_potential", lambda env: 0.0)
    monkeypatch.setattr(hard_env_module, "shaping_terms", lambda cfg: ())
    stub = _rollout(mode)
    assert len(real) == len(stub)
    for a, b in zip(real, stub):
        assert a[0] == b[0] and a[1] == b[1] and a[2:4] == b[2:4]
        np.testing.assert_array_equal(a[4], b[4])
        np.testing.assert_array_equal(a[5], b[5])
        assert a[6] == b[6]


# ---------------------------------------------------------------- trainer side (no MuJoCo)

@pytest.fixture()
def trainer(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("dm_env")
    monkeypatch.syspath_prepend(str(ROOT / "DrM"))
    monkeypatch.syspath_prepend(str(ROOT / "fruit-gym" / "student_rl"))
    import train_fruitgym

    return train_fruitgym


def _write_old_csv(path):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["episode", "episode_reward", "frame"])
        writer.writeheader()
        writer.writerows([{"episode": 1, "episode_reward": -450.5, "frame": 2500},
                          {"episode": 2, "episode_reward": -300.0, "frame": 5000}])


@pytest.mark.parametrize("mode, kept", [("potential_v3ve", False), ("hybrid", False), ("dense", True), ("staged", True)])
def test_resume_upgrade_moves_old_raw_sums_and_keeps_a_backup(tmp_path, trainer, mode, kept):
    path = tmp_path / "train.csv"
    _write_old_csv(path)
    original = path.read_text()
    trainer._upgrade_reward_columns(path, mode)
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["raw_episode_reward"] for r in rows] == ["-450.5", "-300.0"]
    assert [r["episode_reward"] for r in rows] == (["-450.5", "-300.0"] if kept else ["", ""])
    assert (tmp_path / "train.before_task_reward.csv").read_text() == original
    upgraded = path.read_text()
    trainer._upgrade_reward_columns(path, mode)  # already upgraded: untouched
    trainer._upgrade_reward_columns(tmp_path / "missing.csv", mode)
    assert path.read_text() == upgraded and not (tmp_path / "train.csv.tmp").exists()


def test_the_evaluation_protocol_names_the_episode_reward(trainer):
    stub = type("W", (), {"cfg": trainer.Config()})()
    assert trainer.Workspace.eval_protocol(stub)["episode_reward"] == "task_reward_sum_v1"


@pytest.mark.parametrize("mode, kept", [("dense", True), ("staged", True), ("potential_v3ve", False), ("hybrid", False)])
def test_old_best_scores_count_only_where_the_number_is_unchanged(tmp_path, trainer, mode, kept):
    cfg = trainer.Config(reward_mode=mode)
    stub = type("W", (), {"cfg": cfg, "run_dir": tmp_path, "global_step": 500})()
    stub.eval_protocol = lambda: trainer.Workspace.eval_protocol(stub)
    old_protocol = {k: v for k, v in stub.eval_protocol().items() if k != "episode_reward"}
    (tmp_path / "best.pt").write_bytes(b"x")
    (tmp_path / "best.json").write_text(json.dumps({"score": [0.0, 2.0, -40.0], "step": 400,
                                                    "protocol": old_protocol}))
    best = trainer.Workspace._load_best(stub, [0, 0, 0])
    if kept:
        assert best == [0.0, 2.0, -40.0] and (tmp_path / "best.pt").is_file()
    else:
        assert best == [-float("inf")] * 3 and (tmp_path / "best_before_step500.pt").is_file()
