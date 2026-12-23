"""The stage-1 fixed scene option (student_rl.train_env.SCENES, env kwarg fixed_scene) and the trainer's
scene / episode-limit defaults.

"x02_bush" = the seed-17 scene with the plants' per-body x spread 0.06 -> 0.02 m (the same random draws,
scaled) and the five leaf plants moved by fixed offsets before the reset settles.  "original" (the
TrainEnvConfig default, and what runs saved before the option resume with) is the scene as it was.
Domain-randomised scenes never use the overrides.
"""

import copy
import sys
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import pytest

import fruit_gym  # noqa: F401 - registers the environments
from fruit_gym.envs.pick_multi_strawb_hard import validate_fixed_scene
from student_rl.train_env import SCENES, TrainEnvConfig, environment_fingerprint

ENV_ID = "PickMultiStrawbHardEnv-v1"
X02 = SCENES["x02_bush"]


def make(fixed_scene=None, **kw):
    kwargs = TrainEnvConfig(reward_mode="potential_v3", episode_limit=50, **kw).env_kwargs()
    kwargs["image_obs"] = False
    if fixed_scene is not None:
        kwargs["fixed_scene"] = fixed_scene
    env = gym.make(ENV_ID, **kwargs)
    env.reset(seed=17)
    return env


def body_names(model):
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)]


def subtree(model, root):
    out = set()
    for b in range(model.nbody):
        x = b
        while x > 0:
            if x == root:
                out.add(b)
                break
            x = int(model.body_parentid[x])
    return out


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

def test_scene_kwargs():
    assert set(SCENES) == {"original", "x02_bush", "x02_bush_natural"} and SCENES["original"] is None
    assert TrainEnvConfig().scene == "original"
    base = TrainEnvConfig(reward_mode="potential_v3").env_kwargs()
    assert "fixed_scene" not in base
    x02 = TrainEnvConfig(reward_mode="potential_v3", scene="x02_bush").env_kwargs()
    fixed = x02.pop("fixed_scene")
    assert fixed == X02 and x02 == base
    fixed["leaf_offsets"]["0"][0] = 1.0  # a copy: the registry cannot be changed through the kwargs
    assert X02["leaf_offsets"]["0"][0] == -0.02
    # stage 2: random scenes never get these overrides (their own settings file: test_easy_start.py)
    assert "fixed_scene" not in TrainEnvConfig(scene="x02_bush", randomize_domain=True).env_kwargs()
    with pytest.raises(ValueError):
        TrainEnvConfig(scene="X02")

def test_x02_bush_is_pinned():
    """Runs resume and are evaluated by scene NAME (the registry is read again), so editing these numbers would
    silently move every existing x02_bush run to another scene: add a new scene name instead."""
    assert X02 == {
        "position_deviation_std": [0.02, 0.06, 0.06],
        "leaf_offsets": {
            "0": [-0.02, 0.0, 0.06],
            "1": [0.1089, -0.1553, 0.0472],
            "2": [0.0, -0.06000000000000008, 0.04],
            "3": [0.02, -0.03, -0.06],
            "4": [-0.02, -0.12000000000000005, 0.07],
        },
    }


def test_fixed_scene_validation():
    assert validate_fixed_scene({"leaf_offsets": {1: (0, 0, 0.01)}}) == {"leaf_offsets": {"1": [0.0, 0.0, 0.01]}}
    for bad in ({}, [], {"pos": [0, 0, 0]}, {"position_deviation_std": [0.02, 0.06]},
                {"position_deviation_std": [-0.01, 0.06, 0.06]}, {"position_deviation_std": [np.nan, 0, 0]},
                {"leaf_offsets": [[0, 0, 0]]}, {"leaf_offsets": {"a": [0, 0, 0]}}, {"leaf_offsets": {-1: [0, 0, 0]}},
                {"leaf_offsets": {True: [0, 0, 0]}}, {"leaf_offsets": {"1": [0, 0]}}, {"leaf_offsets": {"1": [0, 0, np.inf]}}):
        with pytest.raises(ValueError):
            validate_fixed_scene(bad)
    kwargs = TrainEnvConfig(reward_mode="potential_v3", randomize_domain=True).env_kwargs()
    with pytest.raises(ValueError):  # the overrides belong to the fixed scene only
        gym.make(ENV_ID, **{**kwargs, "image_obs": False, "fixed_scene": X02})


def test_unknown_leaf_plant_is_refused_at_reset():
    kwargs = TrainEnvConfig(reward_mode="potential_v3", episode_limit=50).env_kwargs()
    env = gym.make(ENV_ID, **{**kwargs, "image_obs": False, "fixed_scene": {"leaf_offsets": {"99": [0, 0, 0.01]}}})
    try:
        with pytest.raises(ValueError, match="vine_root_leaves_99"):
            env.reset(seed=17)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# the scene itself
# ---------------------------------------------------------------------------

def test_x02_bush_moves_exactly_the_planned_bodies():
    """x02_bush = the std override (same draws, scaled) + the leaf offsets on the five leaf roots, nothing else."""
    envs = {name: make(fs) for name, fs in (
        ("original", None),
        ("std", {"position_deviation_std": X02["position_deviation_std"]}),
        ("x02_bush", copy.deepcopy(X02)),
    )}
    try:
        models = {k: e.unwrapped.model for k, e in envs.items()}
        names = body_names(models["original"])
        assert body_names(models["std"]) == names == body_names(models["x02_bush"])
        cfgs = {k: e.unwrapped.cfg["domain_randomization"]["object_positions"]["position_deviation_std"] for k, e in envs.items()}
        assert cfgs == {"original": [0.06, 0.06, 0.06], "std": [0.02, 0.06, 0.06], "x02_bush": [0.02, 0.06, 0.06]}
        leaf_roots = {n: i for i, n in enumerate(names) if n.startswith("vine_root_leaves_")}
        assert sorted(leaf_roots) == [f"vine_root_leaves_{i}" for i in range(5)]
        o, s, x = (models[k].body_pos for k in ("original", "std", "x02_bush"))
        for n, b in leaf_roots.items():
            np.testing.assert_allclose(x[b] - s[b], X02["leaf_offsets"][n.rsplit("_", 1)[1]], atol=1e-12)
        others = [b for b in range(len(names)) if names[b] not in leaf_roots]
        np.testing.assert_array_equal(x[others], s[others])
        # the std only scales the same per-body draws: vine bodies move, the rest of the world does not
        vine = [b for b in range(len(names)) if names[b].startswith("vine")]
        assert np.abs(s[vine] - o[vine]).max() > 0.01
        rest = [b for b in others if not names[b].startswith("vine")]
        np.testing.assert_array_equal(s[rest], o[rest])
        # same fruit, same ripeness
        assert envs["x02_bush"].unwrapped.red_blocks == envs["original"].unwrapped.red_blocks == [18, 26, 29, 45]
        # recorded with the run
        fp = {k: environment_fingerprint(e)["randomisation_config_sha256"] for k, e in envs.items()}
        assert fp["original"] != fp["std"] == fp["x02_bush"]
    finally:
        for e in envs.values():
            e.close()


def test_x02_bush_leaves_touch_no_plant():
    """After the reset settle and 100 more idle steps, no leaf plant touches anything but itself, and every
    leaf-plant geom is >= 1.5 cm from every fruit-plant geom (berries, stems and vines)."""
    env = make(scene="x02_bush")
    try:
        state = env.unwrapped
        m, d = state.model, state.data
        names = body_names(m)
        leaf_bodies, plant_bodies = {}, set()
        for b, n in enumerate(names):
            if n.startswith("vine_root_leaves_"):
                for x in subtree(m, b):
                    leaf_bodies[x] = n
            elif n.startswith("vine_root_"):
                plant_bodies |= subtree(m, b)
        leaf_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in leaf_bodies]
        plant_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in plant_bodies]
        assert len(leaf_geoms) >= 15 and len(plant_geoms) >= 16
        fromto = np.zeros(6)
        for step in range(2):
            mujoco.mj_forward(m, d)
            for k in range(d.ncon):
                c = d.contact[k]
                a, b = leaf_bodies.get(int(m.geom_bodyid[c.geom1])), leaf_bodies.get(int(m.geom_bodyid[c.geom2]))
                assert (a is None and b is None) or a == b, (step, c.geom1, c.geom2)
            gap = min(mujoco.mj_geomDistance(m, d, a, b, 0.05, fromto) for a in leaf_geoms for b in plant_geoms)
            assert gap >= 0.015, (step, gap)
            for _ in range(100):
                env.step(np.array([0, 0, 0, 0, -1.0], np.float32))
    finally:
        env.close()


# ---------------------------------------------------------------------------
# trainer defaults
# ---------------------------------------------------------------------------

@pytest.fixture()
def trainer(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("dm_env")
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "DrM"))
    monkeypatch.syspath_prepend(str(root / "fruit-gym" / "student_rl"))
    import train_fruitgym

    return train_fruitgym


def test_trainer_defaults_for_new_runs(trainer):
    cfg = trainer.Config()
    assert cfg.scene == "x02_bush" and cfg.episode_limit == 2000
    assert cfg.reward_mode == TrainEnvConfig().reward_mode == "potential_v3pro"
    cfg.finalize()
    cfg.validate()
    assert cfg.replay_buffer_size // cfg.episode_limit >= 100  # replay holds 100 episodes
    assert cfg.eval_every_frames % cfg.episode_limit == 0 and cfg.save_every_frames % cfg.episode_limit == 0
    env_cfg = cfg.env_config()
    assert env_cfg.scene == "x02_bush" and env_cfg.to_dict()["scene"] == "x02_bush"
    kwargs = env_cfg.env_kwargs()
    assert kwargs["max_episode_steps"] == 2000 and kwargs["fixed_scene"] == X02
    assert trainer.parse_args(["--scene", "original"]).scene == "original"
    assert trainer.parse_args([]).scene is None
    with pytest.raises(SystemExit):
        trainer.parse_args(["--scene", "x02"])
    bad = trainer.Config(scene="x02")
    with pytest.raises(AssertionError):
        bad.validate()


def test_runs_saved_before_the_scene_option_resume_on_the_original_scene(trainer):
    old = trainer.Config(reward_mode="potential_v3", episode_limit=2500).to_dict()
    old.pop("scene")
    cfg = trainer.Config.from_dict(old)
    assert cfg.scene == "original" and cfg.episode_limit == 2500
    assert "fixed_scene" not in cfg.env_config().env_kwargs()
    assert trainer.Config.from_dict(trainer.Config().to_dict()).scene == "x02_bush"
    assert trainer.Config.from_dict({**old, "scene": "x02_bush"}).scene == "x02_bush"


def test_scene_cannot_change_on_resume(trainer, tmp_path):
    (tmp_path / "checkpoint.pt").write_bytes(b"")
    with pytest.raises(SystemExit, match="--scene cannot change on --resume"):
        trainer.main(["--resume", str(tmp_path), "--scene", "original"])
