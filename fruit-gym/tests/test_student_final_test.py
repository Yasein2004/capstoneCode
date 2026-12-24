"""student_rl.final_test: trials, result files, resume, window, and the scenes of configs/final_test.yaml.

The trials and the command line run on a small fake environment; the scenes are checked in the
real one (one environment, few resets)."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402,F401  - loaded before MuJoCo renders, as in training

from student_rl import final_test  # noqa: E402
from student_rl.final_test import (  # noqa: E402
    TRIAL_FIELDS, build_final_test_parser, make_test_env, read_trials, run_trial, set_fruit, summarise, trial_seed,
    wilson, write_csv,
)
from student_rl.train_env import CAMERAS  # noqa: E402


# ------------------------------------------------------------------------------- fake environment
class _Env:
    """script(seed, ripe) gives the steps at which ripe fruit are picked and the step of an unripe
    grasp (or None). The first `far_scenes` scenes of a seed have a ripe stem out of reach."""

    action_space = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
    observation_space = None
    _CARTESIAN_BOUNDS = np.array([[0.0] * 3, [1.0] * 3])
    unwrapped = property(lambda self: self)

    def __init__(self, script, *, ripe=1, unripe=0, far_scenes=0):
        self.script, self.far_scenes = script, far_scenes
        self.resets, self.closed = [], False
        self.set_fruit(ripe, unripe)

    def set_fruit(self, ripe, unripe):
        self.red_blocks, self.green_blocks = list(range(ripe)), list(range(ripe, ripe + unripe))
        self.fruit_instances = {i: SimpleNamespace(stem_geom=i) for i in range(ripe + unripe)}

    def reset(self, *, seed=None):
        self.resets.append(seed)
        if seed is not None:
            self.picks, self.unripe_at = self.script(seed, len(self.red_blocks))
            self.far = self.far_scenes
        else:
            self.far -= 1
        stems = np.full((len(self.fruit_instances), 3), 9.0)  # unripe stems may be out of reach
        stems[self.red_blocks] = 0.5
        if self.far > 0:
            stems[self.red_blocks[-1]] = 9.0
        self.data = SimpleNamespace(geom_xpos=stems)
        self.t = 0
        return "observation", {}

    def step(self, action):
        self.t += 1
        return "observation", 0.0, False, False, {
            "ripe_fruits_picked": sum(t <= self.t for t in self.picks),
            "unripe_fruits_picked": int(self.unripe_at is not None and self.t >= self.unripe_at)}

    def close(self):
        self.closed = True


class _Agent:
    """Does nothing; Ctrl+C arrives in the middle of trial number `stop_in_trial` (from 1)."""

    def __init__(self, stop_in_trial=None):
        self.stop_in_trial, self.trials, self.acts = stop_in_trial, 0, 0

    def reset(self):
        self.trials, self.acts = self.trials + 1, 0

    def act(self, observation, deterministic):
        assert deterministic is True
        self.acts += 1
        if self.trials == self.stop_in_trial and self.acts == 2:
            raise KeyboardInterrupt
        return np.zeros(5, np.float32)


def _trial(picks, unripe_at=None, *, ripe, unripe=1, limit=10, far_scenes=0, watch=None):
    env = _Env(lambda seed, n: (picks, unripe_at), ripe=ripe, unripe=unripe, far_scenes=far_scenes)
    row = run_trial(_Agent(), env, ripe=ripe, unripe=unripe, trial=4, seed=77, limit=limit, watch=watch)
    assert tuple(row) == TRIAL_FIELDS and env.t == row["steps"]  # no step after the end of the trial
    return row, env


# ------------------------------------------------------------------------------------------ trials
def test_the_defaults_are_the_papers_test_repeated_for_1_to_4_ripe_fruit():
    args = build_final_test_parser().parse_args(["--run", "run"])
    assert args.trials == 30 and args.unripe == [0, 1, 2, 3, 4, 5]  # the paper
    assert args.ripe == [1, 2, 3, 4] and args.steps_per_ripe == 500
    assert args.show is True


def test_a_trial_ends_with_success_at_the_pick_that_completes_the_scene():
    watched = []
    row, env = _trial((3, 5), ripe=2, watch=lambda step, picked: watched.append((step, picked)))
    assert row == dict(ripe=2, unripe=1, trial=4, seed=77, success=1, success_clean=1, ripe_picked=2,
                       unripe_grasped=0, steps=5, limit=10, pick_steps="3;5", first_unripe_step="",
                       stems_reached="0.00", background="", redraws=0)
    assert env.resets == [77]
    assert watched == [(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (5, 2)]


@pytest.mark.parametrize("picks, unripe_at, ripe, expected", [
    # two fruit picked in one step
    ((4, 4, 7), None, 3, dict(success=1, success_clean=1, steps=7, pick_steps="4;4;7")),
    # a pick at the last step counts, one step later does not
    ((3, 10), None, 2, dict(success=1, success_clean=1, steps=10, ripe_picked=2)),
    ((3, 11), None, 2, dict(success=0, success_clean=0, steps=10, ripe_picked=1, pick_steps="3")),
    ((), None, 1, dict(success=0, success_clean=0, steps=10, ripe_picked=0, pick_steps="", first_unripe_step="")),
    # an unripe fruit first: a success of the simulation rule, not of the real-robot rule
    ((6,), 2, 1, dict(success=1, success_clean=0, steps=6, unripe_grasped=1, pick_steps="6", first_unripe_step=2)),
])
def test_how_a_trial_is_scored(picks, unripe_at, ripe, expected):
    row, _ = _trial(picks, unripe_at, ripe=ripe)
    assert {key: row[key] for key in expected} == expected


def test_a_scene_with_a_ripe_stem_out_of_reach_is_drawn_again_from_the_same_seed():
    row, env = _trial((1,), ripe=1, far_scenes=2)
    assert row["redraws"] == 2 and row["success"] == 1
    assert env.resets == [77, None, None]
    with pytest.raises(RuntimeError, match="in reach"):
        _trial((1,), ripe=1, far_scenes=final_test.MAX_REDRAWS + 1)


def test_a_scene_with_other_numbers_of_fruit_is_an_error():
    env = _Env(lambda seed, n: ((1,), None), ripe=2, unripe=3)
    with pytest.raises(RuntimeError, match="instead of"):
        run_trial(_Agent(), env, ripe=1, unripe=4, trial=0, seed=0, limit=10)


def test_every_trial_of_every_combination_has_its_own_seed():
    seeds = {trial_seed(final_test.BASE_SEED, ripe, unripe, trial)
             for ripe in range(1, 5) for unripe in range(8) for trial in range(1000)}  # the most the options allow
    assert len(seeds) == 4 * 8 * 1000


# ----------------------------------------------------------------------------------------- results
def test_wilson_interval():
    assert wilson(15, 30) == pytest.approx((0.332, 0.668), abs=5e-4)
    assert wilson(0, 30) == pytest.approx((0.0, 0.1135), abs=5e-4)
    assert wilson(30, 30) == pytest.approx((0.8865, 1.0), abs=5e-4)


def _row(ripe, unripe, trial, steps, picks, unripe_step=""):
    done = len(picks) == ripe
    return dict(ripe=ripe, unripe=unripe, trial=trial, seed=trial_seed(0, ripe, unripe, trial), success=int(done),
                success_clean=int(done and unripe_step == ""), ripe_picked=len(picks),
                unripe_grasped=int(unripe_step != ""), steps=steps, limit=100 * ripe,
                pick_steps=";".join(map(str, picks)), first_unripe_step=str(unripe_step), stems_reached="0.50",
                background="park.png", redraws=0)


def test_summary_has_one_row_per_combination():
    rows = [_row(2, 0, 0, 200, [50]), _row(1, 5, 0, 40, [40]), _row(1, 5, 1, 100, [], 7),
            _row(1, 5, 2, 60, [60], 9), _row(1, 5, 3, 50, [50])]
    one, two = summarise(rows)
    low, high = wilson(3, 4)
    assert one == dict(ripe=1, unripe=5, trials=4, successes=3, success_rate=0.75, rate_low=round(low, 4),
                       rate_high=round(high, 4), successes_clean=2, mean_ripe_picked=0.75,
                       ripe_fruits_picked_percent=75.0, trials_unripe_grasped=2, median_steps_success=50.0, limit=100)
    assert (two["ripe"], two["unripe"], two["trials"], two["successes"]) == (2, 0, 1, 0)
    assert two["mean_ripe_picked"] == 1.0 and two["median_steps_success"] == "" and two["limit"] == 200
    assert two["ripe_fruits_picked_percent"] == 50.0  # 1 of 2 fruit, although no trial succeeded


def test_a_last_row_cut_off_anywhere_is_dropped(tmp_path):
    path = tmp_path / "trials.csv"
    rows = [_row(2, 3, 0, 170, [94, 170]), _row(2, 3, 1, 200, [94], 12)]
    write_csv(path, TRIAL_FIELDS, rows)
    whole = path.read_bytes()
    assert read_trials(path) == rows
    path.write_bytes(whole + whole[whole.index(b"\n") + 1:].replace(b",170,", b",180,"))  # two programs played them at the same time
    assert read_trials(path) == rows
    last_row = whole.rstrip().rfind(b"\n") + 1
    for end in range(last_row, len(whole.rstrip())):
        path.write_bytes(whole[:end])
        assert read_trials(path) == rows[:1], whole[last_row:end]


# ------------------------------------------------------------------------------------ command line
class _Live:
    """In place of third_person.LiveView; `broken` names the method that fails."""

    broken, opened, captions = None, 0, []

    def __init__(self, *args, **kwargs):
        type(self).opened, type(self).captions = 0, []

    def _call(self, name):
        if self.broken == name:
            raise RuntimeError("no display")

    def open(self):
        type(self).opened += 1
        self._call("open")

    def poll(self):
        self._call("poll")
        return True

    def update(self, env, caption):
        self._call("update")
        self.captions.append(caption)

    def close(self, announce=True):
        self._call("close")


def _random_script(seed, ripe):
    rng = np.random.default_rng(seed)
    return sorted(rng.integers(1, 14 * ripe, ripe)), (int(rng.integers(1, 20)) if rng.random() < 0.5 else None)


@pytest.fixture()
def play(monkeypatch):
    """Runs the program on the fake environment; returns its exit code and the seeds it played."""
    def run(argv, stop_in_trial=None):
        envs = []

        def make(**kwargs):
            envs.append(_Env(_random_script))
            return envs[-1]

        monkeypatch.setattr(final_test, "make_test_env", make)
        monkeypatch.setattr(final_test, "load_agent", lambda *args, **kwargs: _Agent(stop_in_trial))
        code = final_test.main([str(a) for a in argv])
        assert all(env.closed for env in envs)
        return code, [seed for env in envs for seed in env.resets]

    monkeypatch.setattr(final_test, "set_fruit", lambda env, ripe, unripe: env.set_fruit(ripe, unripe))
    monkeypatch.setattr(final_test, "environment_fingerprint", lambda env: {})
    monkeypatch.setattr(final_test, "LiveView", _Live)
    monkeypatch.setattr(_Live, "broken", None)
    return run


@pytest.fixture()
def run_dir(tmp_path):
    (tmp_path / "run").mkdir()
    torch.save({"step": 1234, "meta": {"cameras": ["wrist1", "wrist2"]}}, tmp_path / "run" / "checkpoint.pt")
    return tmp_path / "run"


SMALL = ["--ripe", 1, 2, "--unripe", 0, 3, "--trials", 3, "--steps-per-ripe", 10, "--no-show"]  # 12 trials
SMALL_SEEDS = [trial_seed(final_test.BASE_SEED, ripe, unripe, trial)
               for ripe in (1, 2) for unripe in (0, 3) for trial in range(3)]


def test_resume_runs_exactly_the_missing_trials(play, run_dir, tmp_path):
    whole, stopped = tmp_path / "whole", tmp_path / "stopped"
    assert play(["--run", run_dir, *SMALL, "--out-dir", whole]) == (0, SMALL_SEEDS)
    rows = read_trials(whole / "trials.csv")
    assert {r["success"] for r in rows} == {0, 1}  # the comparison below is not trivial
    assert [r["limit"] for r in rows] == [10] * 6 + [20] * 6
    settings = json.loads((whole / "settings.json").read_text())
    assert settings["scene_settings"]["final_test"]["mount"] == [0.37, 0.0, 0.95]

    # Ctrl+C in the 6th trial, and half a row as after a crash
    assert play(["--run", run_dir, *SMALL, "--out-dir", stopped], stop_in_trial=6) == (130, SMALL_SEEDS[:6])
    finished = (stopped / "trials.csv").read_text()
    assert len(read_trials(stopped / "trials.csv")) == 5
    (stopped / "trials.csv").write_text(finished + "1,3,2,2130")

    assert play(["--resume", stopped, "--no-show"]) == (0, SMALL_SEEDS[5:])
    assert _Live.opened == 0
    assert (stopped / "trials.csv").read_text().startswith(finished)
    for name in ("trials.csv", "summary.csv"):
        assert (stopped / name).read_bytes() == (whole / name).read_bytes()

    assert play(["--resume", stopped]) == (0, [])  # complete: nothing runs
    with pytest.raises(SystemExit):
        play(["--run", run_dir, *SMALL, "--out-dir", stopped])  # never overwrites results


def test_the_line_ends_of_the_scene_file_do_not_count(tmp_path, monkeypatch):
    before, other = final_test._sha256(final_test.SCENE_CONFIG), tmp_path / "final_test.yaml"
    other.write_bytes(final_test.SCENE_CONFIG.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    monkeypatch.setattr(final_test, "SCENE_CONFIG", other)
    assert final_test._sha256(other) == before


@pytest.mark.parametrize("changed", ["checkpoint", "scenes"])
def test_resume_refuses_a_changed_checkpoint_or_scene_file(play, run_dir, tmp_path, monkeypatch, capsys, changed):
    out = tmp_path / "out"
    assert play(["--run", run_dir, *SMALL, "--out-dir", out], stop_in_trial=2)[0] == 130
    before = (out / "trials.csv").read_bytes()
    if changed == "checkpoint":  # training went on
        torch.save({"step": 1235, "meta": {}}, run_dir / "checkpoint.pt")
    else:
        other = tmp_path / "final_test.yaml"
        other.write_bytes(final_test.SCENE_CONFIG.read_bytes() + b"\n")
        monkeypatch.setattr(final_test, "SCENE_CONFIG", other)
    with pytest.raises(SystemExit):
        play(["--resume", out, "--no-show"])
    assert "is not the file this test started with" in capsys.readouterr().err
    assert (out / "trials.csv").read_bytes() == before


def test_resume_refuses_new_options_and_other_library_versions(play, run_dir, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    assert play(["--run", run_dir, *SMALL, "--out-dir", out], stop_in_trial=2)[0] == 130
    before = (out / "trials.csv").read_bytes()
    with pytest.raises(SystemExit):
        play(["--resume", out, "--trials", 5])
    assert "leave out --trials" in capsys.readouterr().err
    monkeypatch.setattr(final_test, "environment_fingerprint", lambda env: {"versions": {"mujoco": "0"}})
    with pytest.raises(SystemExit):
        play(["--resume", out, "--no-show"])
    assert "other library versions" in capsys.readouterr().err
    assert (out / "trials.csv").read_bytes() == before


def test_a_summary_open_in_excel_does_not_stop_the_test(play, run_dir, tmp_path, monkeypatch, capsys):
    out, write = tmp_path / "out", final_test.write_csv

    def locked(path, fields, rows):
        if path.name == "summary.csv":
            raise PermissionError(13, "Permission denied")
        write(path, fields, rows)

    monkeypatch.setattr(final_test, "write_csv", locked)
    assert play(["--run", run_dir, *SMALL, "--out-dir", out]) == (0, SMALL_SEEDS)
    assert "summary.csv is open in another program" in capsys.readouterr().out
    assert len(read_trials(out / "trials.csv")) == 12 and not (out / "summary.csv").exists()
    monkeypatch.setattr(final_test, "write_csv", write)
    assert play(["--resume", out]) == (0, [])  # complete: only the summary is written
    with (out / "summary.csv").open(newline="") as f:
        assert [(row["ripe"], row["unripe"], row["trials"]) for row in csv.DictReader(f)] == [
            ("1", "0", "3"), ("1", "3", "3"), ("2", "0", "3"), ("2", "3", "3")]


def test_a_stop_before_the_first_trial_saves_nothing(play, run_dir, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        play(["--checkpoint", __file__, "--out-dir", out])
    assert "is not a checkpoint" in capsys.readouterr().err

    def stop(env):
        raise KeyboardInterrupt

    monkeypatch.setattr(final_test, "environment_fingerprint", stop)
    assert play(["--run", run_dir, "--out-dir", out]) == (130, [])
    printed = capsys.readouterr().out
    assert "nothing was saved" in printed and "--resume" not in printed


def test_the_percentage_of_the_fruit_is_printed_and_saved(play, run_dir, tmp_path, capsys):
    out = tmp_path / "out"
    assert play(["--run", run_dir, *SMALL, "--out-dir", out])[0] == 0
    printed, rows = capsys.readouterr().out, read_trials(out / "trials.csv")
    with (out / "summary.csv").open(newline="") as f:
        summary = {(int(r["ripe"]), int(r["unripe"])): r for r in csv.DictReader(f)}
    table = printed.split("ripe fruit picked, in % of all ripe fruit\n")[1].splitlines()
    assert table[0].split() == ["unripe", "fruit:", "0", "3"]
    for ripe in (1, 2):
        cells = []
        for unripe in (0, 3):
            cell = [r for r in rows if (r["ripe"], r["unripe"]) == (ripe, unripe)]
            percent = 100 * sum(r["ripe_picked"] for r in cell) / (ripe * 3)
            assert float(summary[ripe, unripe]["ripe_fruits_picked_percent"]) == round(percent, 1)
            assert f" steps | {sum(r['success'] for r in cell)}/3, fruit {percent:.0f}%" in printed  # after the last trial
            cells.append(f"{round(percent, 1):.0f}%")
        assert table[ripe].split() == [str(ripe), "ripe", *cells]


def test_a_test_that_is_not_the_full_one_says_so(play, run_dir, tmp_path, monkeypatch, capsys):
    def note(i, *options):
        play(["--run", run_dir, "--no-show", *options, "--out-dir", tmp_path / str(i)])
        return "this is not the full final test. The plots and tables need all " in capsys.readouterr().out

    play(["--run", run_dir, *SMALL, "--out-dir", tmp_path / "small"])
    assert "The plots and tables need all 720 trials with the usual settings" in capsys.readouterr().out
    monkeypatch.setattr(final_test, "TRIALS", 2)  # a short full test, 48 trials
    monkeypatch.setattr(final_test, "STEPS_PER_RIPE", 3)
    for i, options in enumerate((["--ripe", 1], ["--ripe", 2, 3, 4], ["--unripe", 0, 5], ["--trials", 1],
                                 ["--steps-per-ripe", 2], ["--seed", 5])):
        assert note(i, *options), options
    assert not note("all") and not note("more", "--unripe", *range(8), "--trials", 3)


@pytest.mark.parametrize("broken", [None, "open", "poll", "update", "close"])
def test_a_failing_window_does_not_stop_the_test(play, run_dir, monkeypatch, capsys, broken):
    monkeypatch.setattr(_Live, "broken", broken)
    args = ["--run", run_dir, "--ripe", 1, "--unripe", 0, "--trials", 2, "--steps-per-ripe", 5]
    code, seeds = play(args)
    assert code == 0 and seeds == SMALL_SEEDS[:2]
    results, = (run_dir / "evaluations").glob("*_final_test_checkpoint")  # the default folder
    with (results / "trials.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and _Live.opened == 1
    assert capsys.readouterr().out.count("the live window was closed (RuntimeError: no display)") == (broken is not None)
    if broken is None:  # every reset and every step is shown
        assert len(_Live.captions) == sum(int(row["steps"]) + 1 for row in rows)
        assert _Live.captions[0] == "1 ripe + 0 unripe | trial 1/2 | step 0/5 | picked 0/1 | successes so far 0/0"


# ------------------------------------------------------------------------------ the real environment
@pytest.fixture(scope="module")
def env():
    env = make_test_env(max_steps=50, cameras=CAMERAS, physics_dt=0.001)
    yield env
    env.close()


class _MovingAgent(_Agent):
    def act(self, observation, deterministic):
        return np.array([0.5, -0.5, 1.0, 0.2, -1.0], np.float32)


def _play_scene(env, ripe, unripe, seed):
    """A trial of two steps; returns what the scene was at its start."""
    set_fruit(env, ripe, unripe)
    scene = {}

    def watch(step, picked):
        if step == 0:
            u = env.unwrapped
            model, headlight = u.model, u.model.vis.headlight
            scene.update(
                model=model, ripe=list(u.red_blocks), unripe=list(u.green_blocks), instances=u.fruit_instances,
                stems=np.array([u.data.geom_xpos[u.fruit_instances[i].stem_geom] for i in u.red_blocks]),
                hanging={i: u.data.geom_xpos[f.stem_geom].copy() for i, f in u.fruit_instances.items()},
                bounds=u._CARTESIAN_BOUNDS, arm_speed=u.pos_scale,
                state={name: np.array(value) for name, value in dict(
                    qpos=u.data.qpos, target=u.data.mocap_pos, body_pos=model.body_pos, body_quat=model.body_quat,
                    materials=model.geom_matid, meshes=model.geom_dataid, sizes=model.mesh_vert,
                    colours=model.geom_rgba, textures=model.tex_data, light=headlight.diffuse,
                    ambient=headlight.ambient).items()})

    row = run_trial(_MovingAgent(), env, ripe=ripe, unripe=unripe, trial=0, seed=seed, limit=2, watch=watch)
    assert row["steps"] == 2 and row["background"] in ("field_2.png", "field_3.png", "field_5.png", "forest.png", "park.png")
    return SimpleNamespace(**scene, background=row["background"])


@pytest.mark.parametrize("ripe, unripe", [(1, 0), (1, 5), (4, 5)])
def test_the_scenes_are_the_papers_with_exact_numbers_of_fruit(env, ripe, unripe):
    scene = _play_scene(env, ripe, unripe, trial_seed(final_test.BASE_SEED, ripe, unripe, 0))
    model = scene.model
    geoms = [model.geom(i) for i in range(model.ngeom)]
    berries = [g for g in geoms if g.name.startswith("fruit_")]
    material = {g.id: model.material(int(g.matid[0])).name for g in berries}
    assert len(scene.ripe) == ripe and len(scene.unripe) == unripe and len(berries) == ripe + unripe
    assert sum(m in ("r1", "r2", "r3") for m in material.values()) == ripe
    assert sum(m in ("g1", "g2", "g3") for m in material.values()) == unripe  # green, never the pale u1-u3
    assert not [g.name for g in geoms if g.name.startswith("leaf")]
    assert np.all(scene.stems >= scene.bounds[0]) and np.all(scene.stems <= scene.bounds[1])

    # one berry per plant; the mounts, which do not move when the scene settles
    plants = sorted({int(model.body_rootid[int(g.bodyid[0])]) for g in berries})
    assert len(plants) == ripe + unripe
    mounts = np.array([model.body_pos[b] for b in plants])
    ripe_plants = {int(model.body_rootid[scene.instances[i].fruit_body]) for i in scene.ripe}
    assert plants[0] in ripe_plants
    # every plant hangs straight down from its mount
    for i, stem in scene.hanging.items():
        x, y, z = stem - model.body_pos[int(model.body_rootid[scene.instances[i].fruit_body])]
        assert np.hypot(x, y) < 0.01 and -0.15 < z < -0.11
    tol = 1e-9
    target = mounts[0] - [0.37, 0.0, 0.95]
    assert np.all(target >= np.array([-0.02, -0.10, -0.10]) - tol) and np.all(target <= np.array([0.08, 0.10, 0.08]) + tol)
    around = mounts[1:] - mounts[0]
    assert np.all(around >= np.array([-0.06, -0.03, -0.05]) - tol) and np.all(around <= np.array([0.03, 0.03, 0.05]) + tol)


def test_a_seed_always_gives_the_same_scene_and_other_seeds_other_positions(env):
    first = _play_scene(env, 4, 5, 200_000)
    other = _play_scene(env, 4, 5, 200_001)
    _play_scene(env, 1, 0, 200_000)
    again = _play_scene(env, 4, 5, 200_000)
    for name, value in first.state.items():
        assert np.array_equal(value, again.state[name]), name
    assert first.arm_speed == again.arm_speed and first.background == again.background
    moved = np.linalg.norm(first.stems - other.stems, axis=1)
    assert np.all(moved > 1e-3) and first.arm_speed != other.arm_speed
