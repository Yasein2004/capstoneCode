"""evaluate_record --ripe-fruits / --green-fruits (student_rl/ripe_fruits.py): exact numbers of ripe
and green fruits, in other random places in every episode."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402,F401  - loaded before MuJoCo renders, as in training

from fruit_gym.envs.reward import shaping_potential  # noqa: E402
from student_rl import ripe_fruits  # noqa: E402
from student_rl.ripe_fruits import RandomFruits  # noqa: E402
from student_rl.train_env import TrainEnvConfig, make_train_env  # noqa: E402

BERRIES = 20  # in the stage-1 scenes


def _env(ripe=None, green=None, *, wrap=True, reward_mode="potential_v3pro", scene="x02_bush", **kwargs):
    env = make_train_env(TrainEnvConfig(seed=17, episode_limit=20, reward_mode=reward_mode,
                                        scene=scene, **kwargs))
    return RandomFruits(env, ripe, green) if wrap else env


def _stems(u, ids):
    return np.array([u.data.geom_xpos[u.fruit_instances[i].stem_geom] for i in ids])


def _material(u, i):
    return u.model.material(int(u.model.geom_matid[u.fruit_instances[i].fruit_geoms[0]])).name


def _check_scene(env, ripe, green):
    """The numbers are exact everywhere the environment counts, and what is not there is really gone."""
    u = env.unwrapped
    assert (len(u.red_blocks), len(u.green_blocks)) == (ripe, green)
    assert sorted(u.red_blocks) == sorted(u.ripe_ids) and sorted(u.green_blocks) == sorted(u.unripe_ids)
    assert set(u.fruit_instances) == set(u.red_blocks) | set(u.green_blocks) == set(u.stem_to_fruit.values())
    assert set(u.green_positions) == set(u.green_blocks)
    assert all(_material(u, i) in ("r1", "r2", "r3") for i in u.red_blocks)
    low, high = u._CARTESIAN_BOUNDS
    stems = _stems(u, u.red_blocks)
    assert np.all((stems >= low) & (stems <= high))
    # visible berries and stems are exactly those of the fruits that count
    model, m = u.model, {"fruit": set(), "stem": set(), "calyx": set()}
    kept = {int(model.body_rootid[f.fruit_body]) for f in u.fruit_instances.values()}
    for g in range(model.ngeom):
        root = int(model.body_rootid[model.geom_bodyid[g]])
        name = model.body(root).name
        if name.startswith("vine") and "leaves" not in name and root not in kept:  # a plant without fruit
            assert model.geom_group[g] == 3 and model.geom_contype[g] == model.geom_conaffinity[g] == 0
        kind = model.geom(g).name.split("_")[0]
        if kind in m and model.geom_group[g] != 3:
            m[kind].add(g)
        if kind in m and model.geom_group[g] == 3:
            assert model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0
    assert m["fruit"] == {g for f in u.fruit_instances.values() for g in f.fruit_geoms}
    assert m["stem"] == {f.stem_geom for f in u.fruit_instances.values()}
    assert m["calyx"] == {g for f in u.fruit_instances.values() for g in f.calyx_geoms}


@pytest.mark.parametrize("ripe, green", [(1, 0), (2, 5), (5, 15)])
def test_the_numbers_are_exact_and_the_green_ones_are_plain_green(ripe, green):
    env = _env(ripe, green)
    try:
        for seed in (1, 2):
            env.reset(seed=seed)
            _check_scene(env, ripe, green)
            u = env.unwrapped
            assert all(_material(u, i) in ("g2", "g3") for i in u.green_blocks)
            plants = {int(u.model.body_rootid[u.fruit_instances[i].fruit_body]) for i in u.red_blocks}
            assert len(plants) == ripe  # each on its own plant: these scenes have enough of them
            # the reward's potential was set for this scene, without the berries that are not there
            before = shaping_potential(u)
            _, _, terminated, _, info = env.step(np.array([0, 0, 0, 0, -1], np.float32))
            assert info["shaping_phi_prev"] == pytest.approx(before) and not terminated
            assert info["ripe_fruits_picked"] == info["unripe_fruits_picked"] == 0
    finally:
        env.close()


@pytest.mark.parametrize("ripe, green, expected", [(None, 3, (4, 3)), (2, None, (2, BERRIES - 2))])
def test_a_number_that_is_not_given_is_the_scenes_own(ripe, green, expected):
    env = _env(ripe, green)
    try:
        env.reset(seed=5)
        _check_scene(env, *expected)
    finally:
        env.close()


def test_the_places_change_with_the_seed_repeat_with_it_and_the_rest_is_the_trained_scene():
    trained, env = _env(wrap=False), _env(2, 5)
    try:
        trained.reset(seed=17)
        scenes = []
        for seed in (17, 18, 19, 17):
            observation, _ = env.reset(seed=seed)
            u = env.unwrapped
            scenes.append((sorted(u.red_blocks), _stems(u, sorted(u.red_blocks)), u.data.qpos.copy(),
                           observation["images"]["wrist1"].astype(int)))
        first, second, third, again = scenes
        assert first[0] == again[0] and np.array_equal(first[2], again[2])
        assert np.abs(first[3] - again[3]).max() <= 1  # the environment's own rendering noise
        for a, b in ((first, second), (second, third), (first, third)):
            nearest = np.linalg.norm(a[1][:, None] - b[1][None], axis=-1).min(axis=1)
            assert nearest.max() > 0.01  # a red fruit hangs where none hung before
        a, b = trained.unwrapped, env.unwrapped
        plants = [i for i in range(a.model.nbody) if a.model.body(i).name.startswith("vine")
                  and "leaves" not in a.model.body(i).name and a.model.body_parentid[i] == 0]
        others = np.setdiff1d(np.arange(a.model.nbody), plants)
        for name in ("body_pos", "body_quat"):  # table, light, leaves, arm
            assert np.array_equal(getattr(a.model, name)[others], getattr(b.model, name)[others])
        for name in ("cam_pos", "cam_quat", "light_diffuse", "light_ambient", "geom_size", "tex_data"):
            assert np.array_equal(getattr(a.model, name), getattr(b.model, name))
        assert np.abs(a.model.body_pos[plants] - b.model.body_pos[plants]).max() > 0.01
    finally:
        trained.close()
        env.close()


def test_a_scene_with_a_ripe_fruit_out_of_reach_after_settling_is_drawn_again(monkeypatch):
    env = _env(2, 3)
    try:
        real, settled = ripe_fruits._in_reach, []

        def refuse_first(u, stems):
            if len(stems) == 2:  # the check of the settled scene (apply() asks for all 20 berries)
                settled.append(stems)
                if len(settled) == 1:
                    return np.array([True, False])
            return real(u, stems)

        monkeypatch.setattr(ripe_fruits, "_in_reach", refuse_first)
        env.reset(seed=3)
        assert env.layout.redraw == 1 and not np.allclose(settled[0], settled[1])
        _check_scene(env, 2, 3)
        env.reset(seed=4)
        assert env.layout.redraw == 0  # counted for each reset
    finally:
        env.close()


@pytest.mark.parametrize("ripe, green", [(5, 12), (1, 0), (2, 5)])
def test_randomised_scenes_get_enough_plants(ripe, green):
    env = _env(ripe, green, randomize_domain=True, scene="x02_bush_natural")
    try:
        for seed in (3, 4):
            env.reset(seed=seed)
            _check_scene(env, ripe, green)
    finally:
        env.close()


@pytest.mark.parametrize("ripe, green", [(0, None), (6, None), (True, None), (None, -1), (None, 16), (2, True)])
def test_other_numbers_are_refused(ripe, green):
    with pytest.raises(ValueError, match="fruits must be"):
        RandomFruits(None, ripe, green)


def _evaluate(tmp_path, name, *args):
    from student_rl.evaluate_record import main

    out = tmp_path / name
    assert main(["--episodes", "2", "--episode-limit", "2", "--video-episodes", "0", "--no-show",
                 "--out-dir", str(out), *args]) == 0
    with (out / "episodes.csv").open() as f:
        return list(csv.DictReader(f)), json.loads((out / "summary.json").read_text())


def test_evaluate_record_draws_a_new_seed_and_reports_it(tmp_path, capsys):
    rows, summary = _evaluate(tmp_path, "a", "--ripe-fruits", "2", "--green-fruits", "3")
    seed = summary["seed"]
    assert [int(r["seed"]) for r in rows] == [seed, seed + 1]
    assert all((r["ripe_fruits_at_start"], r["unripe_fruits_at_start"]) == ("2", "3") for r in rows)
    assert all(len(r["ripe_fruit_ids"].split()) == 2 for r in rows)
    assert {r["background"] for r in rows} == {"campus.png"}  # the light, the sky and the table of the stage-1 scene
    assert (summary["ripe_fruits"], summary["green_fruits"]) == (2, 3)
    assert (summary["ripe_fruits_at_start"], summary["ripe_fruits_picked_percent"]) == (4, 0.0)  # of both episodes
    printed = capsys.readouterr().out
    assert f"add --seed {seed} for the same scenes" in printed
    assert "ripe fruits picked: 0 of 4 (0.0%) | every ripe fruit picked: 0 of 2 episodes | unripe picks: 0" in printed
    assert summary["command"][-2:] == ["--seed", str(seed)]

    again, summary = _evaluate(tmp_path, "b", "--ripe-fruits", "2", "--green-fruits", "3", "--seed", str(seed))
    assert [r["ripe_fruit_ids"] for r in again] == [r["ripe_fruit_ids"] for r in rows]
    assert summary["seed"] == seed and summary["command"].count("--seed") == 1

    _, other = _evaluate(tmp_path, "c", "--ripe-fruits", "2", "--episodes", "1")
    assert other["seed"] != seed  # without --seed: a new one, so other places, in every run


def test_evaluate_record_refuses_numbers_out_of_range(tmp_path):
    from student_rl.evaluate_record import build_record_parser

    parser = build_record_parser()
    for args in (["--ripe-fruits", "0"], ["--ripe-fruits", "6"], ["--green-fruits", "16"], ["--green-fruits", "-1"]):
        with pytest.raises(SystemExit):
            parser.parse_args(args)
    from student_rl.evaluate_record import main

    with pytest.raises(SystemExit):  # random scenes have a varying number of ripe fruits
        main(["--randomize-domain", "--green-fruits", "3", "--out-dir", str(tmp_path / "no")])
    assert "(default: None)" not in parser.format_help()
    assert parser.parse_args([]).seed is None  # main() uses 17 then: the scene of the other evaluators
