"""The potential_v3pro reward mode: potential_v3 unchanged plus two task records (RewardConfig.task_records).

potential_v3pro = potential_v3 + two TASK terms (not shaping), each paid only for a new best-so-far:
* r_progress (scale 100 per m): best - S with S = min_i(d_i + rho_i) over the ripe stems not yet credited,
  measured to the stem centres exactly as v3's shaping.  0 while the jaws read "closed" and no credited
  fruit awaits removal, but the record still moves.  At a credit the record restarts at S of the
  remaining fruit and that step pays 0.
* r_ready (scale 10, at most 1 per ripe fruit per episode): with the jaws "open" and no unripe stem in the
  box, for each active ripe fruit whose berry is within the 5 cm credit gate and with no other active ripe
  stem in the box, (best - g) / 3 cm for a new low g of the gap between its stem centre and the gripper
  box of _in_box (start 3 cm; g = 0 inside the box).
Every v3 term, the shaping and the credit stay bitwise equal to potential_v3's; every other mode keeps
its reward and its info keys.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

import fruit_gym  # noqa: F401 - registers the environments
from fruit_gym.envs import reward as reward_module
from fruit_gym.envs.reward import RewardConfig, get_privileged_info
from student_rl.train_env import POTENTIAL_MODES, REWARD_MODES, TrainEnvConfig, make_train_env

ENV_ID = "PickMultiStrawbHardEnv-v1"
POTENTIAL_SCALES = RewardConfig(use_potential_rewards=True).scales()
TERMS = tuple(POTENTIAL_SCALES)
NEW_TERMS = ("r_progress", "r_ready")
OPEN, CLOSED = np.array([1, 0, 0, 0], np.float32), np.array([0, 1, 0, 0], np.float32)
GRIPPER_DICT = {"open": OPEN, "closed": CLOSED, "opening": np.array([0, 0, 1, 0], np.float32),
                "closing": np.array([0, 0, 0, 1], np.float32)}


def make_mode_env(mode, episode_limit=200, **config):
    kwargs = TrainEnvConfig(reward_mode=mode, episode_limit=episode_limit, **config).env_kwargs()
    kwargs["image_obs"] = False
    return gym.make(ENV_ID, **kwargs)


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

def test_potential_v3pro_is_potential_v3_plus_task_records():
    assert "potential_v3pro" in REWARD_MODES and "potential_v3pro" in POTENTIAL_MODES
    v3 = TrainEnvConfig(reward_mode="potential_v3", episode_limit=2000).env_kwargs()
    pro = TrainEnvConfig(reward_mode="potential_v3pro", episode_limit=2000).env_kwargs()
    assert pro.pop("task_records") is True
    assert pro == v3 and list(pro) == list(v3)
    assert pro["potential_stem_rule"] == "min_d_plus_rho" and pro["reward_scales"] == {"r_grasp": 50.0}
    assert (pro["shaping_gamma"], pro["disp_tol_m"], pro["target_berry_grace_m"]) == (0.992, 0.025, 0.05)
    for mode in REWARD_MODES:  # no other mode gets the records
        if mode != "potential_v3pro":
            assert "task_records" not in TrainEnvConfig(reward_mode=mode).env_kwargs(), mode


def test_task_records_config():
    on = RewardConfig(use_potential_rewards=True, task_records=True)
    assert on.scales() == {**POTENTIAL_SCALES, "r_progress": 100.0, "r_ready": 10.0}
    assert set(RewardConfig(use_potential_rewards=True).scales()) == set(TERMS)  # unchanged without
    assert RewardConfig(use_potential_rewards=True, task_records=True,
                        reward_scales={"r_ready": 5.0}).scales()["r_ready"] == 5.0
    with pytest.raises(ValueError):  # only defined for the potential reward
        RewardConfig(task_records=True)
    with pytest.raises(ValueError):
        RewardConfig(reward_type="staged", task_records=True)
    with pytest.raises(ValueError):
        RewardConfig(use_potential_rewards=True, task_records=1)


def test_potential_v3pro_env_config():
    env = make_mode_env("potential_v3pro", episode_limit=50)
    try:
        cfg = env.unwrapped.reward_cfg
        assert cfg.task_records and cfg.use_potential_rewards and cfg.potential_stem_rule == "min_d_plus_rho"
        assert cfg.scales() == {**POTENTIAL_SCALES, "r_grasp": 50.0, "r_progress": 100.0, "r_ready": 10.0}
        assert reward_module.shaping_terms(cfg) == ("r_red", "r_alignment", "r_in_box")  # records are task terms
    finally:
        env.close()
    env = make_train_env(TrainEnvConfig(reward_mode="potential_v3pro", episode_limit=50))
    try:
        assert env.unwrapped.reward_cfg.task_records
    finally:
        env.close()


def test_trainer_logs_the_records_only_in_potential_v3pro(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("dm_env")
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "DrM"))
    monkeypatch.syspath_prepend(str(root / "fruit-gym" / "student_rl"))
    import train_fruitgym

    assert train_fruitgym.parse_args(["--reward-mode", "potential_v3pro"]).reward_mode == "potential_v3pro"
    assert train_fruitgym.TASK_RECORD_TERMS == NEW_TERMS
    assert train_fruitgym.REWARD_TERMS == TERMS  # the other modes' train.csv columns are unchanged
    cfg = train_fruitgym.Config(reward_mode="potential_v3pro")
    cfg.finalize()
    cfg.validate()
    assert cfg.env_config().env_kwargs()["task_records"] is True
    assert train_fruitgym._has_potential_shaping("potential_v3pro")


# ---------------------------------------------------------------------------
# the record rules on a stub (no MuJoCo)
# ---------------------------------------------------------------------------

class Script:
    """Scripted S, box gaps and berry positions for _task_record_terms."""

    def __init__(self, monkeypatch, ripe=(1, 2)):
        self.s, self.gaps, self.berry = 0.2, {}, {f: np.zeros(3) for f in ripe}
        self.env = SimpleNamespace(gripper_vec=OPEN, gripper_dict=GRIPPER_DICT, _pending_removals={},
                                   _grasped_pending=set(), red_blocks=list(ripe), _progress_best=None,
                                   _ready_best={}, red_positions={f: np.zeros(3) for f in ripe})
        monkeypatch.setattr(reward_module, "_active_d_plus_rho", lambda env: self.s)
        monkeypatch.setattr(reward_module, "_box_gaps", lambda env, rids: {r: self.gaps[r] for r in rids if r in self.gaps})
        monkeypatch.setattr(reward_module, "_fruit_rep_pos", lambda env, fid: self.berry[fid].copy())

    def step(self, s=None, gaps=None, green=0, credited=False, jaws=None):
        if s is not None:
            self.s = s
        if gaps is not None:
            self.gaps = gaps
        if jaws is not None:
            self.env.gripper_vec = GRIPPER_DICT[jaws]
        return reward_module._task_record_terms(self.env, {"green_stems_in_box_count": green}, credited)


def test_progress_pays_each_new_record_once(monkeypatch):
    sc = Script(monkeypatch)
    sc.env._progress_best = 0.20
    paid = [sc.step(s=s)[0] for s in (0.18, 0.15, 0.17, 0.19, 0.16, 0.15, 0.14, 0.20, 0.10)]
    assert paid == pytest.approx([0.02, 0.03, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.04])
    assert sum(paid) == pytest.approx(0.20 - 0.10)  # approach/retreat cycles pay the progress once
    for _ in range(50):  # cycling back and forth pays nothing more
        assert sc.step(s=0.15)[0] == 0.0 and sc.step(s=0.10)[0] == 0.0


def test_progress_with_empty_closed_jaws_is_forfeited_but_the_record_moves(monkeypatch):
    sc = Script(monkeypatch)
    sc.env._progress_best = 0.20
    assert sc.step(s=0.12, jaws="closed")[0] == 0.0
    assert sc.env._progress_best == 0.12
    assert sc.step(s=0.12, jaws="open")[0] == 0.0  # opening there pays nothing for the closed travel
    assert sc.step(s=0.10)[0] == pytest.approx(0.02)
    for jaws in ("closing", "opening"):  # only "closed" forfeits
        assert sc.step(s=sc.s - 0.01, jaws=jaws)[0] == pytest.approx(0.01)
    sc.env._pending_removals = {1: 5}  # holding a credited fruit: closed travel pays
    assert sc.step(s=sc.s - 0.01, jaws="closed")[0] == pytest.approx(0.01)


def test_progress_restarts_at_a_credit_without_a_tax(monkeypatch):
    sc = Script(monkeypatch)
    sc.env._progress_best = 0.20
    assert sc.step(s=0.05)[0] == pytest.approx(0.15)
    assert sc.step(s=0.30, credited=True) == (0.0, 0.0)  # next fruit 30 cm away: no negative term
    assert sc.env._progress_best == 0.30
    assert sc.step(s=0.25)[0] == pytest.approx(0.05)
    sc.env._progress_best = None  # first step without a reset record: it starts, pays nothing
    assert sc.step(s=0.10)[0] == 0.0 and sc.env._progress_best == 0.10


def test_ready_record_budget_and_gates(monkeypatch):
    sc = Script(monkeypatch)
    sc.env._progress_best = 0.0
    assert sc.step(gaps={1: 0.05, 2: 0.2})[1] == 0.0  # outside 3 cm
    assert sc.step(gaps={1: 0.015, 2: 0.2})[1] == pytest.approx(0.5)
    assert sc.step(gaps={1: 0.02, 2: 0.2})[1] == 0.0  # retreat
    assert sc.step(gaps={1: 0.015, 2: 0.2})[1] == 0.0  # coming back
    assert sc.step(gaps={1: 0.0, 2: 0.2})[1] == pytest.approx(0.5)  # in the box: the rest of the budget
    for _ in range(20):  # in and out of the box: nothing more, <= 1 per fruit per episode
        assert sc.step(gaps={1: 0.01, 2: 0.2})[1] == 0.0 and sc.step(gaps={1: 0.0, 2: 0.2})[1] == 0.0
    # fruit 2: the gates
    assert sc.step(gaps={1: 0.2, 2: 0.0}, jaws="closing")[1] == 0.0      # jaws not fully open
    assert sc.step(gaps={1: 0.2, 2: 0.0}, jaws="closed")[1] == 0.0
    assert sc.step(gaps={1: 0.2, 2: 0.0}, jaws="open", green=1)[1] == 0.0  # an unripe stem in the box
    assert sc.step(gaps={1: 0.0, 2: 0.0})[1] == 0.0                       # another ripe stem in the box
    sc.berry[2] = np.array([0.0, 0.05, 0.0])                                # berry dragged to the gate
    assert sc.step(gaps={1: 0.2, 2: 0.0})[1] == 0.0
    sc.berry[2] = np.array([0.0, 0.0499, 0.0])
    assert sc.step(gaps={1: 0.2, 2: 0.0})[1] == pytest.approx(1.0)
    assert sc.env._ready_best == {1: 0.0, 2: 0.0}


def test_ready_ignores_a_credited_fruit(monkeypatch):
    sc = Script(monkeypatch)
    sc.env._progress_best = 0.0
    monkeypatch.setattr(reward_module, "_active_ripe_ids", lambda env: [2])  # fruit 1 credited
    assert sc.step(gaps={1: 0.0, 2: 0.0})[1] == pytest.approx(1.0)  # 1 is no longer an "other ripe stem"


# ---------------------------------------------------------------------------
# geometry on the real env
# ---------------------------------------------------------------------------

def test_record_geometry_matches_the_v3_shaping_and_in_box():
    env = make_mode_env("potential_v3pro", episode_limit=200)
    try:
        env.reset(seed=0)
        state = env.unwrapped
        rng = np.random.default_rng(5)
        inside = 0
        for t in range(120):
            priv = get_privileged_info(state)
            # S is exactly -(Phi_red + Phi_align) of potential_v3 while nothing is credited
            if not state._grasped_pending:
                assert reward_module._active_d_plus_rho(state) == pytest.approx(
                    priv["min_red_dist"] + priv["pot_align"], abs=1e-12)
            gaps = reward_module._box_gaps(state, state.red_blocks)
            for fid, g in gaps.items():
                in_box = reward_module._is_point_in_gripper_box(state, reward_module._stem_pos(state, fid))
                assert (g == 0.0) == in_box and g >= 0.0
                inside += in_box
            assert sum(g == 0.0 for g in gaps.values()) == priv["red_stems_in_box_count"]
            action = rng.uniform(-1.0, 1.0, size=5).astype(np.float32)
            env.step(action)
        assert reward_module._active_d_plus_rho(SimpleNamespace(
            red_blocks=[], _grasped_pending=set(), data=state.data)) == 0.0  # no ripe stem left: S = 0
    finally:
        env.close()


# ---------------------------------------------------------------------------
# the real env: exactness against potential_v3 and an independent recomputation
# ---------------------------------------------------------------------------

def shadow_s(state):
    tcp = state.data.site_xpos[state.model.site("long_pinch").id]
    gripper_y = state.data.site_xmat[state.model.site("pinch").id].reshape(3, 3)[:, 1]
    values = []
    for fid in state.red_blocks:
        if fid in state._grasped_pending:
            continue
        vec = state.data.geom_xpos[int(state.fruit_instances[fid].stem_geom)] - tcp
        values.append(np.linalg.norm(vec) + abs(vec @ gripper_y))
    return min(values) if values else 0.0


def shadow_gap(state, fid):
    left = state.data.site_xpos[state.model.site("left_pinch").id]
    right = state.data.site_xpos[state.model.site("right_pinch").id]
    R = state.data.site_xmat[state.model.site("long_pinch").id].reshape(3, 3)
    local = R.T @ (state.data.geom_xpos[int(state.fruit_instances[fid].stem_geom)] - (left + right) / 2)
    half = np.array([0.0205, np.linalg.norm(left - right) / 2, 0.019])
    return np.linalg.norm(np.maximum(np.abs(local) - half, 0.0))


def approach_action(state, target, grasp):
    """P-step of the TCP towards a world point (the env moves the pinch in its own frame)."""
    pos = state.data.sensor("pinch_pos").data
    quat_xyzw = np.roll(state.data.sensor("pinch_quat").data, -1)
    from scipy.spatial.transform import Rotation
    local = Rotation.from_quat(quat_xyzw).inv().apply(np.asarray(target) - pos) / state.pos_scale
    x, y, z = np.clip(local, -1.0, 1.0)
    return np.array([z, y, x, 0.0, grasp], dtype=np.float32)


def test_v3pro_is_v3_plus_the_records_and_matches_a_recomputation():
    """Same actions in potential_v3 and potential_v3pro on the x02_bush scene: identical physics, every v3
    term and the shaping bitwise equal, reward(v3pro) = reward(v3) + r_progress + r_ready, and the records
    equal an independent recomputation from the geometry.  The script approaches the nearest ripe stem
    with open jaws (r_ready), closes, travels with closed jaws (forfeited progress), opens and wanders;
    two forced removals cover the credit-pending rows."""
    envs = {m: make_mode_env(m, episode_limit=600, scene="x02_bush") for m in ("potential_v3", "potential_v3pro")}
    try:
        v3, pro = envs["potential_v3"].unwrapped, envs["potential_v3pro"].unwrapped
        o3, _ = envs["potential_v3"].reset(seed=0)
        op, _ = envs["potential_v3pro"].reset(seed=0)
        np.testing.assert_array_equal(o3["state"]["tcp_pose"], op["state"]["tcp_pose"])
        best = shadow_s(pro)
        assert pro._progress_best == best and pro._ready_best == {}
        ready_best = {}
        totals = {"r_progress": 0.0, "r_ready": 0.0}
        closed_rows = paid_ready_rows = 0
        rng = np.random.default_rng(2)
        target = min(pro.red_blocks, key=lambda f: shadow_gap(pro, f))
        for t in range(400):
            if t < 140:  # open approach to one ripe stem, aiming 1 cm beyond its centre
                stem = pro.data.geom_xpos[int(pro.fruit_instances[target].stem_geom)]
                action = approach_action(pro, stem + np.array([0.01, 0.0, 0.0]), -1.0)
            elif t < 150:
                action = np.array([0, 0, 0, 0, 1.0], np.float32)  # close
            elif t < 220:  # closed-jaw travel back towards the start
                action = approach_action(pro, [0.1, 0.0, 0.75], 1.0)
            else:
                action = rng.uniform(-1.0, 1.0, size=5).astype(np.float32)
                action[-1] = -1.0 if t % 60 < 45 else 1.0
            if t in (300, 350) and pro.red_blocks:
                fid = min((f for f in pro.red_blocks if f not in pro._grasped_pending), key=lambda f: shadow_gap(pro, f))
                for state in (v3, pro):
                    state._grasped_pending.add(fid)
                    state._pending_removals[fid] = 1
            pending_before = bool(pro._pending_removals)
            (o3, r3, t3, _, i3), (op, rp, tp, _, ip) = (envs[m].step(action) for m in envs)
            np.testing.assert_array_equal(o3["state"]["tcp_pose"], op["state"]["tcp_pose"])
            assert v3.red_blocks == pro.red_blocks and t3 == tp
            for k in TERMS + ("shaping", "ripe_fruits_picked", "unripe_fruits_picked", "success"):
                assert ip[k] == i3[k], (t, k)
            assert "r_progress" not in i3 and "r_ready" not in i3
            assert rp == pytest.approx(r3 + ip["r_progress"] + ip["r_ready"], abs=1e-9)
            # independent recomputation on the state compute_reward saw
            s = shadow_s(pro)
            credited = ip["r_grasp"] > 0
            closed = np.array_equal(pro.gripper_vec, CLOSED)
            if credited:
                exp_progress, best = 0.0, s
            else:
                gate = 0.0 if (closed and not (pending_before or pro._pending_removals)) else 1.0
                exp_progress, best = 100.0 * max(0.0, best - s) * gate, min(best, s)
                closed_rows += closed and not pending_before
            exp_ready = 0.0
            if np.array_equal(pro.gripper_vec, OPEN) and get_privileged_info(pro)["green_stems_in_box_count"] == 0:
                active = [f for f in pro.red_blocks if f not in pro._grasped_pending]
                gaps = {f: shadow_gap(pro, f) for f in active}
                for f, g in gaps.items():
                    if any(gaps[o] == 0.0 for o in gaps if o != f):
                        continue
                    berry = pro.data.geom_xpos[int(pro.fruit_instances[f].fruit_geoms[0])]
                    if np.linalg.norm(berry - pro.red_positions[f]) >= 0.05:
                        continue
                    if g < ready_best.get(f, 0.03):
                        exp_ready += 10.0 * (ready_best.get(f, 0.03) - g) / 0.03
                        ready_best[f] = g
            assert ip["r_progress"] == pytest.approx(exp_progress, abs=1e-9), t
            assert ip["r_ready"] == pytest.approx(exp_ready, abs=1e-9), t
            assert pro._progress_best == pytest.approx(best, abs=1e-12)
            paid_ready_rows += ip["r_ready"] > 0
            for k in totals:
                totals[k] += ip[k]
            if tp:
                break
        assert paid_ready_rows > 0 and totals["r_ready"] <= 10.0 * len(pro.ripe_ids) + 1e-9
        assert totals["r_progress"] > 0 and closed_rows > 0
        assert all(0.0 <= g < 0.03 for g in pro._ready_best.values())
    finally:
        for env in envs.values():
            env.close()


def test_records_restart_at_every_reset():
    env = make_mode_env("potential_v3pro", episode_limit=100)
    try:
        for seed in (0, 1):
            env.reset(seed=seed)
            state = env.unwrapped
            assert state._progress_best == pytest.approx(shadow_s(state), abs=1e-12) and state._ready_best == {}
            for _ in range(30):
                env.step(np.array([0.5, 0.0, 0.5, 0.0, -1.0], np.float32))
    finally:
        env.close()


def test_records_under_domain_randomisation():
    """No scene-specific numbers: randomised scenes reset and pay the same way."""
    env = make_mode_env("potential_v3pro", episode_limit=60, randomize_domain=True, scene="x02_bush")
    try:
        assert "fixed_scene" not in TrainEnvConfig(reward_mode="potential_v3pro", randomize_domain=True,
                                                   scene="x02_bush").env_kwargs()
        for seed in (0, 1):
            env.reset(seed=seed)
            state = env.unwrapped
            assert state.fixed_scene is None and state._progress_best == pytest.approx(shadow_s(state), abs=1e-12)
            rng = np.random.default_rng(seed)
            for _ in range(40):
                *_, info = env.step(rng.uniform(-1, 1, size=5).astype(np.float32))
                assert info["r_progress"] >= 0.0 and info["r_ready"] >= 0.0
                assert info["shaping"] == info["r_red"] + info["r_alignment"] + info["r_in_box"]
    finally:
        env.close()


def test_other_modes_keep_their_info_keys():
    for mode in ("potential_v3", "dense"):
        env = make_mode_env(mode, episode_limit=20)
        try:
            env.reset(seed=0)
            *_, info = env.step(np.zeros(5, np.float32))
            assert not set(NEW_TERMS) & set(info), mode
            assert not env.unwrapped.reward_cfg.task_records
        finally:
            env.close()


def test_recorded_v3_kwargs_are_unchanged():
    """The default TrainEnvConfig (scene "original") still gives v3's recorded gym.make arguments."""
    v3 = TrainEnvConfig(reward_mode="potential_v3", episode_limit=2500).env_kwargs()
    assert "fixed_scene" not in v3 and "task_records" not in v3
    assert json.loads(json.dumps(v3))["max_episode_steps"] == 2500
