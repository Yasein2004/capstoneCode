"""student_rl/plotting: reading runs, giving them their parts, the numbers of the figures, and the program from start to end.

Everything runs on simulated runs (plotting/example_data.py) in a temporary folder: no simulator, no GPU and no real run."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
pytest.importorskip("yaml")

from student_rl import easy_start  # noqa: E402
from student_rl.plotting import (dormancy, easy_start_plan, learning, make_plots, roles, runs, signals, strips,  # noqa: E402
                                 style, tables, trials)
from student_rl.plotting.example_data import write_examples  # noqa: E402
from student_rl.plotting.roles import Found, Roles  # noqa: E402
from student_rl.plotting.runs import OWN, SAME, NotDrawable, Run, Seeds, Series, grouped, over_seeds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]  # fruit-gym
STEPS = 300_000


def arguments(folder, **more) -> SimpleNamespace:
    """The options of make_plots.py that roles.Found reads."""
    return SimpleNamespace(**{"runs": folder, "shared": None, "separate": None, "repeat": None, "variants": None,
                              "scenes": "auto", "allow": None, **more})


def names(found_runs) -> list[str]:
    return [r.name.split("_seed")[1] for r in found_runs]


def files_of(folder: Path) -> dict:
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


def change_json(path: Path, **values) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, **values}), encoding="utf-8")


@pytest.fixture(scope="session")
def random_runs(tmp_path_factory):
    """Random scenes: seeds 17 and 18, a repeated run and experiment 2."""
    folder = tmp_path_factory.mktemp("random")
    write_examples(folder, scenes="random", seeds=(17, 18), steps=STEPS, repeated=True)
    return folder


@pytest.fixture(scope="session")
def fixed_runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("fixed")
    write_examples(folder, scenes="fixed", seeds=(17,), steps=STEPS, repeated=True)
    return folder


@pytest.fixture()
def one_run(random_runs, tmp_path):
    """A copy of one run that a test may change."""
    source = sorted(random_runs.iterdir())[0]
    return Path(shutil.copytree(source, tmp_path / "runs" / source.name))


# ---------------------------------------------------------------------------
# Blocks and seeds
# ---------------------------------------------------------------------------

def test_a_row_at_a_perturbation_belongs_to_the_block_that_ends_there():
    step = np.array([1, 100, 101, 200])
    value, count = grouped(step, np.array([1.0, 3.0, 5.0, 9.0]), 100, 3)
    np.testing.assert_allclose(value, [2.0, 7.0, math.nan])
    assert count.tolist() == [2, 2, 0]
    pooled, _ = grouped(step, np.array([1.0, 1.0, 0.0, 2.0]), 100, 3, weight=np.array([1.0, 3.0, 2.0, 2.0]))
    np.testing.assert_allclose(pooled, [0.5, 0.5, math.nan])  # the sums are divided, not the ratios averaged


def test_the_mean_over_seeds_uses_only_blocks_that_every_seed_has_finished():
    a = Series(np.array([10.0, 20.0, 30.0]), np.array([1, 1, 1]), np.array([True, True, True]))
    b = Series(np.array([14.0, 20.0, 99.0]), np.array([1, 1, 1]), np.array([True, True, False]))
    s = over_seeds([a, b])
    np.testing.assert_allclose(s.value, [12.0, 20.0, math.nan])
    np.testing.assert_allclose(s.sd, [math.sqrt(8.0), 0.0, math.nan])  # n - 1
    assert s.finished.tolist() == [True, True, False]


def test_training_rows_of_the_dormancy_log_count_with_their_number_of_measurements(one_run):
    header = "step,source,phase,since_perturb,n,network,part,layer,tau,dormant_ratio,n_units\n"
    rows = [(2_000, 4, 0.0175), (4_000, 1, 0.10), (102_000, 4, 0.5)]  # 7 of 400 units, 10 of 100, then the next block
    (one_run / "dormancy.csv").write_text(header + "".join(
        f"{step},train,regular,,{n},actor,all,all,0.025,{ratio},100\n" for step, n, ratio in rows))
    run = Run(one_run).load()
    s = run.dormancy("actor", "all", 0.025)
    np.testing.assert_allclose(s.value[:2], [100 * 17 / 500, 50.0])
    assert s.count.tolist()[:2] == [5, 4] and run.dormancy("actor", "all", 0.025, source=SAME) is None
    assert run.pooled("actor", "all", 0.025, [0], OWN) == pytest.approx((3.4, 3.4))


def test_an_error_of_one_measurement_hides_only_what_comes_after_it(one_run, tmp_path, monkeypatch):
    monkeypatch.setattr(style, "DPI", 40)
    events = (one_run / "events.csv").read_text()
    (one_run / "events.csv").write_text(events + "100000,diag_error,,,perturb_hook: RuntimeError: x\n")
    run = Run(one_run).load()  # the regular measurement at step 100,000 came before the perturbation
    assert run.measured(SAME).tolist() == [True, False, False] and run.finished_blocks()["dormancy, own training data"] == 3
    (one_run / "events.csv").write_text(events + "2000,diag_error,,,diag_fn: RuntimeError: x\n")
    found = Found(arguments(one_run.parent))
    run = found.shared[0].load()
    assert run.dormancy("actor", "all", 0.025, source=OWN) is None and run.dormancy("actor", "all", 0.025, source=SAME)
    folder = make_plots.Folder(make_plots.Context(tmp_path / "plots", found.views()[0]))
    folder.draw({"Plot 3": make_plots.plot03, "Plot 6": make_plots.plot06})
    assert not folder.failed and any("no dormancy measured on own training data" in note for note in run.notes)


def test_the_reward_of_the_evaluations_comes_from_one_file_for_the_whole_run(one_run):
    run = Run(one_run).load()
    assert len(run.eval_rows) == 5 * len(run.eval)
    values = run.eval_rows.reward[run.eval_rows.step == run.eval.step.iloc[0]]
    assert run.evaluation("reward").value[0] == pytest.approx(values.median())
    rows = pd.read_csv(one_run / "eval_episodes.csv")
    rows[rows.frame > rows.frame.min()].to_csv(one_run / "eval_episodes.csv", index=False)  # resumed with a newer trainer
    run = Run(one_run).load()
    assert run.eval_rows is None and run.evaluation("reward").value[0] == pytest.approx(run.eval.reward.iloc[0])


def test_when_the_scenes_are_fully_random_and_when_a_run_has_learned_to_pick(one_run):
    run = Run(one_run).load()
    assert run.full_difficulty == 1_520_000  # the easy start of the example runs: 760 episodes of 2,000 steps
    n = len(run.train)
    run.train["ripe"] = np.where(np.arange(n) < n // 3, 0, 1)  # one ripe pick in every episode after the first block
    assert run.learned_to_pick and run.half_from(1) == 1 and run.half_from(2) is None
    run.train.loc[run.train.index[-30:], "ripe"] = 0  # 30 of the 50 episodes of the last block
    assert not run.learned_to_pick and run.half_from(1) is None


def test_a_reward_with_its_shaping_is_named(one_run):
    run = Run(one_run).load()
    assert not run.with_shaping and "but with it" not in learning.reward_text([SimpleNamespace(run=run)], "median")
    pd.read_csv(one_run / "train.csv").drop(columns="raw_episode_reward").to_csv(one_run / "train.csv", index=False)
    run = Run(one_run).load()  # as the trainer wrote it before 17 December 2026
    assert run.with_shaping and run.name in learning.reward_text([SimpleNamespace(run=run)], "median")


@pytest.mark.parametrize("picks, chosen", [
    ({1: 0, 2: 0, 3: 0, 4: 0, 5: 0}, [1, 3, 5]),  # no ripe pick: the first, the middle and the last evaluation
    ({1: 0, 2: 1, 3: 0, 4: 3, 5: 2}, [1, 2, 5]),
    ({1: 2, 2: 0, 3: 1, 4: 0, 5: 0}, [1, 3, 5]),
    ({1: 0, 2: 0, 3: 0, 4: 0, 5: 1}, [1, 3, 5]),
    ({1: 0}, [1]),
])
def test_the_filmed_evaluations_are_chosen_by_a_rule(picks, chosen):
    assert [step for step, _ in strips.choose(picks)] == chosen


@pytest.mark.parametrize("scene, words", [("x02_bush", True), ("x02_bush_natural", False), ("original", False)])
def test_only_the_stopped_run_is_filmed_with_plants_at_the_gripper(one_run, scene, words):
    change_json(one_run / "config.json", scene=scene)
    run = Run(one_run).load()
    assert run.cfg["eval_seed"] == 100_000 and ("two plants at the gripper" in strips.note(run, [0.1])) == words


# ---------------------------------------------------------------------------
# Which run plays which part
# ---------------------------------------------------------------------------

def test_the_parts_come_from_the_settings_of_the_runs(random_runs):
    found = Found(arguments(random_runs))
    assert found.kind == "random_x02_bush_natural" and not found.unused
    assert [r.seed for r in found.shared] == [r.seed for r in found.separate] == [17, 18]
    assert names(found.repeat) == ["17_shared_repeated"]
    assert [(v.threshold, v.target, v.seed) for v in found.variants] == [(0.1, 0.2, 17), (0.1, 0.3, 17)]
    views = found.views()
    assert [v.folder for v in views] == ["seed17", "seed18", "mean_of_seeds"]
    assert isinstance(views[2].shared, Seeds) and views[2].shared.seeds == [17, 18] and not views[2].variants
    assert views[1].repeat is None and not views[1].variants
    assert found.shared[0].scenes_text == "Random scenes (5 backgrounds)"


@pytest.mark.parametrize("config, kind", [
    ({"randomize_domain": False, "scene": None}, "fixed_original"),  # saved before the option `scene`
    ({"randomize_domain": False, "scene": "x02_bush"}, "fixed_x02_bush"),
    ({"randomize_domain": False, "scene": "x02_bush_natural"}, "fixed_x02_bush"),  # only their random scenes differ
    ({"randomize_domain": True, "scene": "x02_bush"}, "random_x02_bush"),  # 21 backgrounds
    ({"randomize_domain": True, "scene": "x02_bush_natural"}, "random_x02_bush_natural"),
])
def test_every_kind_of_scenes_has_its_own_name(one_run, config, kind):
    cfg = json.loads((one_run / "config.json").read_text(encoding="utf-8"))
    cfg.update(config)
    if cfg["scene"] is None:
        del cfg["scene"]
    (one_run / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert Run(one_run).kind == kind


def test_a_run_that_changed_its_scenes_on_the_way_plays_no_part(one_run):
    change_json(one_run / "config.json", randomize_domain=False)
    cfg = json.loads((one_run / "config.json").read_text(encoding="utf-8"))
    (one_run / "config_resume_20270105_000000.json").write_text(json.dumps({**cfg, "randomize_domain": True}))
    assert Run(one_run).kind == "switched"
    found = Found(arguments(one_run.parent))  # it does not stop the figures of the other runs ...
    assert not found.all() and "its scenes changed in the middle" in found.unused[0]
    with pytest.raises(SystemExit, match="scenes changed in the middle"):  # ... only if it is named
        Found(arguments(one_run.parent, shared=[one_run.name]))


def test_runs_with_other_settings_are_never_compared(random_runs, tmp_path):
    folder = Path(shutil.copytree(random_runs, tmp_path / "runs"))
    separate = next(p for p in folder.iterdir() if p.name.endswith("seed17_separate"))
    change_json(separate / "config.json", reward_mode="potential_v3")
    with pytest.raises(SystemExit) as error:
        Found(arguments(folder))
    assert "config: reward_mode" in str(error.value) and separate.name in str(error.value)
    found = Found(arguments(folder, allow=["reward_mode"]))
    assert any("--allow" in r for r in found.remarks)

    change_json(separate / "config.json", reward_mode="potential_v3pro", num_eval_episodes=7, tag="any", video_width=99)
    with pytest.raises(SystemExit, match="num_eval_episodes"):  # the tag and the video size do not matter
        Found(arguments(folder))

    change_json(separate / "config.json", num_eval_episodes=5, num_train_frames=STEPS + 100_000)
    with pytest.raises(SystemExit, match="different length"):  # their figures would not fit together
        Found(arguments(folder, allow=["num_train_frames"]))


def test_the_longest_run_plays_the_part_and_stopped_starts_are_left_out(random_runs, tmp_path):
    folder = Path(shutil.copytree(random_runs, tmp_path / "runs"))
    first = sorted(folder.iterdir())[0]
    path = first / "train.csv"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:80]))  # stopped after about 160,000 steps: the repeated run is longer now
    found = Found(arguments(folder))
    assert names(found.shared)[0] == "17_shared_repeated" and names(found.repeat) == ["17_shared"]
    path.write_text("".join(lines[:20]))  # less than one block
    found = Found(arguments(folder))
    assert not found.repeat and any("less than one block" in line and first.name in line for line in found.unused)


def test_a_run_named_with_repeat_is_not_the_shared_run_too(random_runs):
    found = Found(arguments(random_runs, repeat=["seed17_shared"]))  # without the name it would be the shared run
    assert names(found.shared) == ["17_shared_repeated", "18_shared"] and names(found.repeat) == ["17_shared"]
    assert not found.unused
    with pytest.raises(SystemExit, match="named for two parts"):
        Found(arguments(random_runs, shared=["seed17_shared"], repeat=["seed17_shared"]))


def test_copies_and_unreadable_folders_are_left_out(random_runs, tmp_path):
    folder = Path(shutil.copytree(random_runs, tmp_path / "runs"))
    run = next(p for p in folder.iterdir() if p.name.endswith("seed18_shared"))
    shutil.copytree(run, folder / f"{run.name} - Copy")
    (folder / "other program").mkdir()
    for name, text in (("config.json", "{}"), ("train.csv", "step\n1\n")):
        (folder / "other program" / name).write_text(text)
    found = Found(arguments(folder))
    assert names(found.repeat) == ["17_shared_repeated"] and len(found.shared) == 2
    assert sorted(line.split(" (")[1][:12] for line in found.unused) == ["a copy of 20", "its settings"]
    train = pd.read_csv(run / "train.csv", dtype=str, keep_default_na=False)  # the original was resumed with a newer version
    train.insert(3, "a_new_column", ["", *["1.0"] * (len(train) - 1)])
    train.to_csv(run / "train.csv", index=False)
    assert len([line for line in Found(arguments(folder)).unused if "a copy of" in line]) == 1


def test_a_seed_that_only_one_mode_has_is_not_part_of_the_mean(random_runs, tmp_path):
    folder = Path(shutil.copytree(random_runs, tmp_path / "runs"))
    shutil.rmtree(next(p for p in folder.iterdir() if p.name.endswith("seed18_separate")))
    found = Found(arguments(folder))
    assert [v.folder for v in found.views()] == ["seed17", "seed18"]
    assert any(line.startswith("seed 18: only one encoder mode") for line in found.remarks)


def test_other_scenes_and_named_runs(random_runs, fixed_runs, tmp_path):
    for source in (random_runs, fixed_runs):
        for run in source.iterdir():
            if run.name.split("_seed")[1] in ("17_shared", "17_separate"):
                shutil.copytree(run, tmp_path / "runs" / f"{run.name}_{source.name.rstrip('0')}")
    folder = tmp_path / "runs"
    fixed = Found(arguments(folder, scenes="fixed"))
    assert fixed.kind == "fixed_x02_bush" and len(fixed.shared) == len(fixed.separate) == 1
    assert sum("other scenes" in line for line in fixed.unused) == 2
    with pytest.raises(SystemExit, match="fits 0 kinds"):
        Found(arguments(folder, scenes="moon"))
    one, other = fixed.shared[0], Found(arguments(folder, scenes="random")).separate[0]
    with pytest.raises(SystemExit, match="different scenes cannot be compared"):
        Found(arguments(folder, shared=[one.name], separate=[other.name]))
    named = Found(arguments(folder, separate=[other.name]))
    assert not named.shared and names(named.separate) == names([other])
    a, b = Found(arguments(folder)).scenes_pair()  # Plot 15: only the scenes differ
    assert (a.kind, b.kind) == ("fixed_x02_bush", "random_x02_bush_natural")
    assert (a.seed, a.setting, a.separate, a.cfg["reward_mode"]) == (b.seed, b.setting, b.separate, b.cfg["reward_mode"])


def test_the_runs_of_experiment_2_need_a_baseline_measured_at_their_threshold(random_runs):
    found = Found(arguments(random_runs))
    view = found.views()[0]
    view.choose_baseline("auto", None)
    assert view.mode == "shared" and [c.key for c in view.exp2()][:3] == ["baseline", "variant_1", "variant_2"]
    assert [c.label for c in view.exp2()][3] == "equal runs (chance)"  # the repeated run and the other seed, in grey
    found.shared[0].cfg["dormancy_taus"] = [0.01, 0.025, 0.05]
    with pytest.raises(SystemExit, match="only measured at"):
        view.choose_baseline("shared", None)
    with pytest.raises(SystemExit, match="but the baseline is the separate run"):
        view.choose_baseline("separate", None)


def test_the_target_for_a_second_variant_comes_from_the_baseline(random_runs, tmp_path):
    found = Found(arguments(random_runs, shared=["seed17_shared"]))
    run, view = found.shared[0].load(), found.views()[0]
    view.choose_baseline("auto", None)
    ctx = make_plots.Context(tmp_path, view)
    text = tables.second_target(ctx)
    d = pd.read_csv(run.path / "dormancy.csv")
    d = d[(d.part == "drm_control") & (d.source == OWN) & (d.step > STEPS - 200_000)]  # the last two blocks
    own, larger = (d.dormant_ratio[np.isclose(d.tau, tau)].mean() for tau in (0.025, 0.1))
    assert larger > own and f"{0.2 + larger - own:.2f} (beta" in text
    assert ctx.numbers["target_for_a_second_variant"]["target"] == pytest.approx(0.2 + larger - own)


# ---------------------------------------------------------------------------
# The test after the training and the decision of Table 1
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("changes, reason", [
    ({"checkpoint": "C:\\runs\\x\\best.pt"}, "not checkpoint.pt"),
    ({"ripe_fruits": 2}, "--ripe-fruits"),
    ({"randomize_domain": False}, "other scenes"),
    ({"episodes": 10}, "only 10 of 30"),
    ({"episode_limit": 1000}, "1000 steps instead of 2000"),
    ({"seed": 5}, "seed 5"),
    ({"deterministic": False}, "without noise"),
    ({"environment": {"versions": {"mujoco": "3.3.4"}}}, "other physics"),
])
def test_only_the_agreed_test_counts(one_run, changes, reason):
    summary = next(p for p in (one_run / "evaluations").glob("*/summary.json"))
    assert Run(one_run).load().test["trials"] == 30
    change_json(summary, **changes)
    run = Run(one_run).load()
    assert run.test is None and any(reason in note for note in run.notes)


def test_a_short_final_test_does_not_replace_the_full_one(one_run):
    full = next((one_run / "evaluations").glob("*_final_test_*"))
    later = Path(shutil.copytree(full, full.with_name("20991231_235959_final_test_checkpoint")))
    change_json(later / "settings.json", ripe=[1])
    rows = pd.read_csv(later / "trials.csv", dtype=str, keep_default_na=False)
    rows[rows.ripe == "1"].to_csv(later / "trials.csv", index=False)
    run = Run(one_run).load()
    assert run.final["folder"] == full.name and len(run.final["rows"]) == 720 and not run.final["state"]
    assert any(later.name in note for note in run.notes)
    change_json(later / "settings.json", trials=150)  # a part with more trials than the full test, and finished
    many = pd.concat([rows[rows.ripe == "1"].assign(trial=lambda t, i=i: t.trial.astype(int) + 30 * i) for i in range(5)])
    many.to_csv(later / "trials.csv", index=False)
    run = Run(one_run).load()
    assert len(many) == 900 and run.final["folder"] == full.name
    for folder, rows in ((full, 100), (later, 0)):  # both stopped: the one that is furthest is worth finishing
        lines = (folder / "trials.csv").read_text().splitlines(keepends=True)
        (folder / "trials.csv").write_text("".join(lines[:1 + rows]))
    run = Run(one_run).load()
    assert run.final["folder"] == full.name and run.final["state"] == "100 of 720 trials"
    many[:150].to_csv(later / "trials.csv", index=False)  # both stopped, and the part is further
    assert Run(one_run).load().final["folder"] == later.name


def test_a_trial_that_two_programs_played_counts_once(one_run):
    path = next((one_run / "evaluations").glob("*_final_test_*")) / "trials.csv"
    before, rows = Run(one_run).load().final["rows"], pd.read_csv(path)
    again = rows[500:].assign(success=1 - rows.success, ripe_picked=0)  # the graphics card is not exactly repeatable
    pd.concat([rows, again]).to_csv(path, index=False)
    run = Run(one_run).load()
    pd.testing.assert_frame_equal(run.final["rows"], before)
    assert run.final_tests[0]["played"] == 720 and make_plots.final_command(run) == ""


def keep_ripe(folder: Path, *numbers: int) -> Path:
    """Makes a final test out of a full one that was started with --ripe <numbers>, and finished."""
    change_json(folder / "settings.json", ripe=list(numbers))
    rows = pd.read_csv(folder / "trials.csv", dtype=str, keep_default_na=False)
    rows[rows.ripe.isin([str(n) for n in numbers])].to_csv(folder / "trials.csv", index=False)
    return folder


def test_the_full_final_test_is_that_of_the_program():
    final_test = pytest.importorskip("student_rl.final_test")
    assert (runs.FINAL_RIPE, runs.FINAL_UNRIPE, runs.FINAL_TRIALS, runs.FINAL_STEPS, runs.FINAL_SEED) == (
        final_test.RIPE_COUNTS, final_test.UNRIPE_COUNTS, final_test.TRIALS, final_test.STEPS_PER_RIPE, final_test.BASE_SEED)
    full = dict(ripe=[1, 2, 3, 4], unripe=[0, 1, 2, 3, 4, 5], trials=30, steps_per_ripe=500, seed=200_000)
    assert runs.full_test(full) and runs.full_test({**full, "unripe": list(range(8)), "trials": 50})
    for part in ({"ripe": [1]}, {"ripe": [2, 3, 4]}, {"unripe": [0, 5]}, {"trials": 10}, {"steps_per_ripe": 300}, {"seed": 5}):
        assert not runs.full_test({**full, **part})


def test_with_one_ripe_fruit_the_percentage_is_the_success_rate():
    one = pd.DataFrame({"ripe": [1] * 30, "ripe_picked": [1] * 30})
    assert trials.picked_share(one) == trials.share(30, 30) and trials.share(30, 30)[1] < 90  # not "100 to 100"
    more = pd.DataFrame({"ripe": [2] * 10 + [4] * 10, "ripe_picked": [1] * 20})
    assert trials.picked_share(more)[0] == pytest.approx(100 * 20 / 60)  # all fruits together, not the mean of 50 and 25


@pytest.mark.parametrize("picked, value", [
    ([2] * 30, 100.0), ([1] + [2] * 29, 100 * 59 / 60), ([1, 1] + [0] * 28, 100 * 2 / 60)])
def test_without_enough_different_trials_there_is_no_interval(picked, value):
    found = trials.fruit_share(picked, [2] * 30)  # "100 to 100" would claim that it never misses
    assert found[0] == pytest.approx(value) and np.isnan(found[1:]).all()
    assert np.isfinite(trials.fruit_share([1] * 3 + [2] * 27, [2] * 30)).all()


def test_a_part_of_the_final_test_is_not_put_beside_a_full_one(one_run):
    run = Run(one_run).load()
    percent, solved = "ripe fruits picked (%), all numbers of fruits", "1 ripe fruit: trials solved"
    full = tables.final_test_rows([run])
    assert full[percent].numbers == pytest.approx([100 * run.final["rows"].ripe_picked.sum() / 1800])  # 180 x (1 + 2 + 3 + 4)
    of = lambda rows, **plan: tables.final_test_rows([SimpleNamespace(final=dict(  # noqa: E731
        settings={**run.final["settings"], **plan}, rows=rows))])[percent].text
    rows = run.final["rows"]
    assert of(rows[:700]) == tables.NOT_FINISHED  # stopped in the last combination
    assert of(rows.assign(ripe_picked=[1, 1] + [0] * 718)) == "0.1 (2 of 1800 fruits)"
    more = pd.concat([rows, rows[rows.unripe == 5].assign(unripe=6, ripe_picked=0)])
    assert of(more, unripe=[0, 1, 2, 3, 4, 5, 6]) == full[percent].text  # only 0 to 5, like every other run
    keep_ripe(one_run / "evaluations" / run.final["folder"], 1)
    part = tables.final_test_rows([Run(one_run).load()])
    assert part[solved] == full[solved] and part["2 ripe fruits: trials solved"].text == tables.NO_TEST
    assert {part[row].text for row in part if "all numbers" in row or row == "trials with an unripe pick"} == {tables.NOT_FULL}


@pytest.mark.parametrize("ripe, panels", [((1,), 0), ((4,), 1), ((1, 2), 1), ((1, 2, 3, 4), 2)])
def test_the_right_column_of_the_final_test(one_run, tmp_path, monkeypatch, ripe, panels):
    monkeypatch.setattr(style, "DPI", 40)
    (one_run / runs.SIM_MARKER).unlink()  # only real runs get a captions.txt
    test = keep_ripe(next((one_run / "evaluations").glob("*_final_test_*")), *ripe)
    assert len(trials.right_titles(list(ripe), [0, 1, 2, 3, 4, 5])) == panels and len(trials.right_titles([1, 2, 3], [0])) == 1
    axes, real = [], trials.final_axes
    monkeypatch.setattr(trials, "final_axes", lambda *a: axes.append(real(*a)) or axes[-1])
    assert make_plots.main(["--runs", str(one_run.parent), "--out", str(tmp_path), "--final-test", one_run.name]) == 0
    assert [(ax.get_title(loc="left"), ax.get_ylim()) for ax in axes[0][1]] == [
        ("Ripe fruits picked (%)", (0, 103)), ("Trials with an unripe pick (%)", (0, 103))][:panels]
    drawn = json.loads((tmp_path / "final_test" / "numbers.json").read_text(encoding="utf-8"))["plot13_compared"]
    rows, name = pd.read_csv(test / "trials.csv"), "ripe_fruits_picked_percent"
    assert [k in drawn for k in (name, "trials_with_an_unripe_pick_percent")] == [panels > 0, panels > 1]
    if panels:
        for n, g in rows.groupby("ripe"):
            assert drawn[name]["run_1"][f"{n} ripe"] == pytest.approx(trials.picked_share(g), abs=1e-4)  # value and interval
    note = notes_of(tmp_path / "final_test").replace("\n", " ")
    assert ("in % of all ripe fruits" in note, "below in % of the trials with unripe fruits" in note) == (panels > 0, panels > 1)


def test_the_note_names_a_run_that_played_only_a_part_of_the_final_test(one_run):
    full = Run(one_run).load()
    keep_ripe(one_run / "evaluations" / full.final["folder"], 1)
    part = Run(one_run).load()
    note = lambda *two: trials.final_note(  # noqa: E731
        [style.Curve(name, run, "", "", name) for name, run in zip("AB", two)], True, 2).replace("\n", " ")
    assert "Only a part of this test was played: B." in note(full, part)
    assert not any("Only a part" in note(run, run) for run in (full, part))  # then the panels show what was played


@pytest.mark.parametrize("ripe, picked, said", [(1, 0, False), (3, 0, True), (3, 3, True)])
def test_the_note_of_a_percentage_without_an_interval(one_run, tmp_path, monkeypatch, ripe, picked, said):
    monkeypatch.setattr(style, "DPI", 40)
    (one_run / runs.SIM_MARKER).unlink()
    path = next((one_run / "evaluations").glob("*_final_test_*")) / "trials.csv"
    rows = pd.read_csv(path)
    rows.loc[rows.ripe == ripe, ["success", "success_clean"]] = int(picked == ripe)  # 1 ripe fruit: Wilson interval
    rows.loc[rows.ripe == ripe, "ripe_picked"] = picked
    rows[:630].to_csv(path, index=False)  # stopped with 4 ripe fruits: no point for them in the right column
    assert make_plots.main(["--runs", str(one_run.parent), "--out", str(tmp_path), "--final-test", one_run.name]) == 0
    assert ("no interval with fewer than 3 trials" in notes_of(tmp_path / "final_test").replace("\n", " ")) == said
    drawn = json.loads((tmp_path / "final_test" / "numbers.json").read_text(encoding="utf-8"))["plot13_compared"]
    assert list(drawn["ripe_fruits_picked_percent"]["run_1"]) == ["1 ripe", "2 ripe", "3 ripe"]
    run = Run(one_run).load()  # Plots 5 and 12
    for few in ([1, 1] + [0] * 28, run.test["present"]):  # hardly a pick, and every fruit picked
        run.test["picked"] = few
        assert "No interval with fewer than 3 trials" in trials.bar_note([style.Curve("shared", run, "", "", "shared")], False)


def test_the_gap_between_two_runs_is_taken_scene_by_scene():
    a = dict(seed=110_000, present=[5] * 30, picked=[3, 1] * 15)
    assert trials.paired_difference(a, {**a, "picked": [2, 0] * 15}) == pytest.approx((1.0, 1.0, 1.0))  # no spread
    with pytest.raises(NotDrawable, match="same scenes"):
        trials.paired_difference(a, {**a, "seed": 17})


def stub(seed: int, ripe: float, unripe: float = 0.0, done: bool = True, test: bool = True) -> SimpleNamespace:
    """A run with a test of 30 trials; `ripe` and `unripe` are the means per trial."""
    picked = np.zeros(30, int)
    picked[:round(30 * ripe) % 30] = 1
    picked += round(30 * ripe) // 30
    unripe_picked = [1] * round(30 * unripe) + [0] * (30 - round(30 * unripe))
    facts = dict(picked=picked.tolist(), unripe=unripe_picked, checkpoint_step=1_000_000)
    return SimpleNamespace(seed=seed, done=done, test=facts if test else None, last_step=500_000, steps=1_000_000,
                           end=1_000_000, name=f"run{seed}")


@pytest.mark.parametrize("shared, separate, repeat, encoder", [
    ([stub(17, 2.0)], [stub(17, 2.5)], [], "separate"),                       # exactly 15 fruits more in 30 trials
    ([stub(17, 2.0)], [stub(17, 2.4)], [], "shared"),
    ([stub(17, 2.0)], [stub(17, 2.6, unripe=0.2)], [], "shared"),              # the unripe picks count against it
    ([stub(17, 2.0)], [stub(17, 2.6)], [stub(17, 3.0)], "shared"),             # the repeated run counts as one more shared run
    ([stub(17, 1.0), stub(18, 1.0)], [stub(17, 3.0), stub(18, 0.5)], [], "separate"),  # the mean of the seeds
    ([stub(17, 1.0), stub(18, 9.0)], [stub(17, 2.0)], [], "separate"),         # only the seeds that both modes have
    ([stub(17, 0.1)], [stub(17, 0.3)], [], "shared"),                          # neither learned to pick
    ([stub(17, 2.0)], [stub(17, 3.0, test=False)], [], None),
    ([stub(17, 2.0)], [stub(17, 3.0, done=False)], [], None),
    ([stub(17, 2.0)], [], [], None),
    ([stub(17, 2.0)], [stub(18, 3.0)], [], None),
])
def test_the_rule_that_chooses_the_encoder(shared, separate, repeat, encoder):
    decision = tables.decide(SimpleNamespace(shared=shared, separate=separate, repeat=repeat))
    assert decision["encoder"] == encoder
    assert ("Not decided yet" in decision["text"]) == (encoder is None)


def test_the_intervals_are_those_of_the_final_test():
    final_test = pytest.importorskip("student_rl.final_test")
    for n in (1, 7, 30):
        for k in range(n + 1):
            assert trials.wilson(k, n) == pytest.approx(final_test.wilson(k, n))


# ---------------------------------------------------------------------------
# From start to end
# ---------------------------------------------------------------------------

FORBIDDEN = ("probe", "ruler", "ladder", "significant", " better", "causes", "fixed pictures", "nan")


def notes_of(folder: Path) -> str:
    return (folder / "captions.txt").read_text(encoding="utf-8")


def test_all_figures_of_random_scenes(random_runs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(style, "DPI", 40)
    before, folder = files_of(random_runs), tmp_path / "random_x02_bush_natural"
    for seed, mine in (("seed98", {}), ("seed99", {"mine.txt": "keep"})):  # an earlier call had two more seeds
        (folder / seed / "thesis").mkdir(parents=True)
        files = {"numbers.json": '{"files": ["old.png", "thesis/old.pdf", "numbers.json"]}', "old.png": "", "thesis/old.pdf": ""}
        for name, text in {**files, **mine}.items():
            (folder / seed / name).write_text(text)
    assert make_plots.main(["--runs", str(random_runs), "--out", str(tmp_path)]) == 0
    assert files_of(random_runs) == before  # the runs are only read
    assert [p.name for p in (folder / "seed99").iterdir()] == ["mine.txt"] and not (folder / "seed98").exists()
    drawn = {p.name.split("_")[0] for p in (folder / "seed17").glob("*.png")}
    assert drawn >= {f"plot{n:02d}" for n in (*range(1, 15), *range(18, 22))}
    assert {p.name.split("_")[0] for p in (folder / "mean_of_seeds").glob("*.png")} == {
        f"plot{n:02d}" for n in (1, 2, 3, 4, 5, 13, 20)}
    other = {p.name.split("_")[0] for p in (folder / "seed18").glob("*.png")}  # experiment 2 has one seed, but Plot 6 ...
    assert "plot06" in other and not {f"plot{n:02d}" for n in (7, 8, 9, 10, 11, 12, 19)} & other  # ... needs no variant
    for name in ("table1", "table2"):
        assert list((folder / "seed17").glob(f"{name}*.csv"))
    numbers = json.loads((folder / "seed17" / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["note"] == style.SIM_TEXT and set(numbers["files"]) >= {p.name for p in (folder / "seed17").glob("*.png")}
    assert not (folder / "seed17" / "thesis").exists()  # nothing simulated can slip into the thesis
    run = next(p for p in random_runs.iterdir() if p.name.endswith("seed17_shared"))  # drawn numbers against the log files
    scenes = pd.read_csv(run / "scenes.csv").query("split == 'train'")
    sums = scenes.groupby((scenes.frame - 1) // 100_000)[["ripe_picked", "ripe"]].sum()
    np.testing.assert_allclose(numbers["plot01"]["ripe_fruits_picked_percent_train"]["shared"],
                               100 * sums.ripe_picked / sums.ripe, atol=1e-4)
    test = pd.read_csv(next(run.glob("evaluations/*/episodes.csv")))
    cell = numbers["table1"]["rows"]["Test in training scenes"]["ripe picks per trial"]["shared"]
    assert cell["values"] == pytest.approx([test.ripe_fruits_picked.mean()], abs=1e-4)
    training = next(v for k, v in numbers["table1"]["rows"].items() if k.startswith("Training, last block"))
    assert training["ripe fruits picked (%)"]["shared"]["values"] == pytest.approx(  # the last point of Plot 1
        [100 * sums.ripe_picked.iloc[-1] / sums.ripe.iloc[-1]], abs=1e-4)
    assert numbers["plot21"]["easy_start_ends_at_step"] == 1_520_000  # the plan of these runs, which end before it does
    out = capsys.readouterr().out
    assert "Open first" in out and "FAILED" not in out

    # a second call replaces the files of the first one and leaves everything else alone
    (folder / "seed17" / "my own file.txt").write_text("keep")
    old = folder / "seed17" / "plot99_old.png"
    old.write_bytes(b"")
    path = folder / "seed17" / "numbers.json"
    path.write_text(json.dumps({**numbers, "files": [*numbers["files"], old.name, "../outside.txt"]}), encoding="utf-8")
    (folder / "outside.txt").write_text("keep")
    make_plots.clear(folder / "seed17")
    assert sorted(p.name for p in (folder / "seed17").iterdir() if p.is_file()) == ["my own file.txt"]
    assert (folder / "outside.txt").exists()


def test_all_figures_of_the_fixed_scene_from_runs_that_count_as_real(fixed_runs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(style, "DPI", 40)
    real = Path(shutil.copytree(fixed_runs, tmp_path / "runs"))
    for marker in real.glob(f"*/{runs.SIM_MARKER}"):
        marker.unlink()
    assert make_plots.main(["--runs", str(real), "--out", str(tmp_path / "plots")]) == 0
    folder = tmp_path / "plots" / "fixed_x02_bush" / "seed17"
    figures = {p.stem for p in folder.glob("*.png")}
    assert {f.split("_")[0] for f in figures} >= {f"plot{n:02d}" for n in (*range(1, 15), 19, 20)}
    assert {p.stem for p in (folder / "thesis").glob("*.pdf")} == figures
    text = notes_of(folder)
    entries = [e.split("\n", 1) for e in text.strip().split("\n\n") if not e.startswith("table")]
    assert {name.rsplit(".", 1)[0] for name, _ in entries} == figures
    for name, note in entries:
        assert note.startswith("Fixed scene, seed 17."), name
        assert not [w for w in FORBIDDEN if w in note.lower().replace("\n", " ")], (name, note)
    table2 = json.loads((folder / "numbers.json").read_text(encoding="utf-8"))["table2"]["rows"]
    larger = next(rows for group, rows in table2.items() if group.startswith("Factor of the larger"))["value function"]
    assert larger["variant_1"]["text"].endswith("steady") and " to " in larger["equal"]["text"]  # the repeated run too
    assert {"cumulative reward (median)", "ripe picks per episode"} <= set(table2["Training, last block (200K-300K)"])
    assert "ripe fruits picked (%)" not in table2["Training, last block (200K-300K)"]  # fixed scene: picks of 4
    assert "Factor" not in (folder / "thesis" / "table2.tex").read_text(encoding="utf-8")
    assert "Factor" in (folder / "thesis" / "table2_factors.tex").read_text(encoding="utf-8")
    tex = (folder / "thesis" / "table1.tex").read_text(encoding="utf-8")
    assert "tabular" in tex and all(run.name in tex for run in real.iterdir() if run.name.endswith("shared"))
    assert "% [x to y] = 95% interval" in tex  # here only the final test has intervals
    out = capsys.readouterr().out
    assert "Plot 18" in out and "Plot 21" in out  # they need random scenes


def test_the_notes_of_random_scenes(random_runs, tmp_path, monkeypatch):
    monkeypatch.setattr(style, "DPI", 40)
    found = Found(arguments(random_runs))
    for run in found.all():
        run.load()
    for view in found.views():
        view.choose_baseline("auto", None)
        folder = make_plots.Folder(make_plots.Context(tmp_path / view.folder, view))
        folder.draw({k: v for k, v in make_plots.EXPERIMENT_1.items() if k in make_plots.MEAN or not view.mean})
        if view.variants:
            folder.draw(make_plots.EXPERIMENT_2)
        assert not folder.failed
        start = "Random scenes (5 backgrounds), " + ("mean of seeds 17 and 18." if view.mean else f"seed {view.shared.seed}.")
        for name, note in folder.ctx.captions:
            assert note.startswith(start), (name, note)
            assert not [w for w in FORBIDDEN if w in note.lower().replace("\n", " ")], (name, note)


@pytest.mark.parametrize("steps, expected", [
    (300_000, "0 100K 200K 300K"), (1_000_000, "0 200K 400K 600K 800K 1M"), (2_000_000, "0 0.5M 1M 1.5M 2M"),
    (3_000_000, "0 0.5M 1M 1.5M 2M 2.5M 3M"), (5_000_000, "0 1M 2M 3M 4M 5M")])
def test_the_names_under_the_step_axis_do_not_touch(steps, expected):
    """A run of 5,000,000 steps had 11 names, which ran into each other in the small panels."""
    from student_rl.plotting.one_run import PANEL_W                       # the panels of the page for one run, in inches

    ticks, texts = style.step_ticks(steps)
    assert " ".join(texts) == expected
    space = np.diff(ticks) / steps * PANEL_W
    width = np.array([style.word_width(text) for text in texts])
    assert (space > (width[1:] + width[:-1]) / 2 + 0.03).all()


@pytest.mark.parametrize("steps, shift", [(1_000_000, 9_000), (2_000_000, 18_000), (5_000_000, 100_000 / 3)])
def test_every_marker_stands_beside_its_own_perturbation(steps, shift):
    """In a run of 5,000,000 steps the two variants were drawn beside the wrong perturbation (Plots 7 and 8)."""
    own = np.arange(100_000, steps, 100_000)
    run = SimpleNamespace(steps=steps, block_size=100_000, alpha=(own, np.full(len(own), 0.5)),
                          jumps={"actor": pd.DataFrame({0.0: np.ones(len(own))}, index=own)})
    ctx = SimpleNamespace(log=lambda *args: None, remarks=[])
    for key, sign in (("variant_1", -1), ("shared", 0), ("variant_2", 1)):
        c = style.Curve(key, run, "k", "o", key)
        assert style.side(c) == pytest.approx(sign * shift)
        fig, (above, below) = style.plt.subplots(2)
        signals.alpha_panel(ctx, above, [c])
        dormancy.right_after(ctx, below, c, 0, "actor", list(own[-2:]))
        for ax in (above, below):
            x = ax.lines[0].get_xdata()
            assert (np.sign(x - own) == sign).all() and (np.rint(x / 100_000) * 100_000 == own).all()
        assert [ax.lines[0].get_markersize() for ax in (above, below)] == [style.mark_size(c, 0, s) for s in (4.2, 3.8)]
        style.plt.close(fig)


@pytest.mark.parametrize("blocks, sizes", [(20, [5.2, 4.5, 3.3]), (30, [5.2, 4.5, 3.3]), (50, [5.0, 3.4, 2.0])])
def test_equal_lines_stay_visible_also_with_many_blocks(blocks, sizes):
    """The line on top gets the smallest markers. With 50 blocks it needs smaller ones, or it covers the lines below it."""
    fig, ax = style.plt.subplots()
    s = Series(np.zeros(blocks), np.ones(blocks), np.ones(blocks, bool))
    for rank in (2, 1, 0):
        style.draw_series(SimpleNamespace(hollow=False), ax, np.arange(blocks), s, "k", "o", rank)
    assert [line.get_markersize() for line in ax.lines] == sizes
    style.plt.close(fig)
    c = style.Curve("", SimpleNamespace(steps=blocks * 100_000, block_size=100_000), "", "", "")          # without a line
    assert [style.mark_size(c, rank, 4.2) for rank in (2, 1, 0)] == ([5.0, 3.4, 2.6] if blocks > 30 else [4.2] * 3)


@pytest.mark.parametrize("percent, steps, marks", [
    (80, 5_000_000, (500_000, 2_106_000, 4_000_000)), (60, 5_000_000, (376_000, 1_578_000, 3_000_000)),
    (80, 1_400_000, (140_000, 590_000, 1_120_000))])
def test_the_plan_of_the_easy_start_is_what_the_trainer_does(percent, steps, marks):
    """Plot 21 against the scenes that the trainer asks for, episode by episode."""
    cfg = easy_start_plan.planned(percent, steps)
    plan = easy_start_plan.Plan(cfg)
    assert (plan.still, plan.full, plan.end) == marks and (plan.places[0], plan.look[0], plan.look_at_full) == (0, 5, 50)
    growth = {k: cfg[k] for k in ("first_places", "still_episodes", "places_episodes", "first_looks", "more_looks")}
    scenes = [easy_start.scene_options(n, seed=17, backgrounds=(5, 0), **growth) for n in range(steps // 2_000)]
    np.testing.assert_allclose(plan.places[:-1], [100 * s["places"] for s in scenes])
    np.testing.assert_allclose(plan.look[:-1:20], 5 * np.reshape([s["random_look"] for s in scenes], (-1, 20)).sum(axis=1))
    random, last = [s["places"] == 1 and s["random_look"] for s in scenes], plan.end // 2_000
    assert all(random[last:]) and not all(random[last - 20:last])


def test_a_plan_without_a_run_has_the_settings_of_the_trainer():
    pytest.importorskip("torch")
    pytest.importorskip("dm_env")
    from student_rl.train_fruitgym import Config

    for percent, steps in ((80, 5_000_000), (35, 1_234_567), (100, 1_400_000)):
        config = Config(num_train_frames=steps)
        config.enter_stage_2(0)
        config.set_easy_start(percent, 0)
        plan = easy_start_plan.planned(percent, steps)
        assert plan == {k: v for k, v in config.to_dict().items() if k in plan} | {"randomize_domain": True}


def test_older_runs_have_a_plan_and_runs_without_an_easy_start_have_none():
    old = {**easy_start_plan.planned(80, 1_000_000), "first_places": 0.2, "places_episodes": 200, "more_looks": 1.0}
    del old["still_episodes"]                                       # the run of 23 December 2026
    plan = easy_start_plan.Plan(old)
    assert (plan.still, plan.full, plan.end, plan.places[0]) == (plan.begin, 400_000, 760_000, 20)
    for cfg in (easy_start_plan.planned(0, 1_000_000), {**old, "easy_start_episode": -1}):
        with pytest.raises(NotDrawable, match="no easy start"):
            easy_start_plan.Plan(cfg)


def test_the_picture_of_the_plan_shows_the_plan(tmp_path, monkeypatch):
    """The lines, the marked steps, the shaded parts, the words and the numbers of Plot 21, for the planned runs."""
    pages, cfg = [], easy_start_plan.planned(80, 5_000_000)
    monkeypatch.setattr(style.Page, "save", lambda page, name: pages.append(page))
    ctx, plan = make_plots.Context(tmp_path), easy_start_plan.Plan(cfg)
    easy_start_plan.draw_plan(ctx, cfg, "Random scenes.")
    fig = pages[0].fig
    ax = fig.axes[-1]
    colors = (easy_start_plan.PLACES, easy_start_plan.LOOK)
    for line, share, color in zip(ax.lines, (plan.places, plan.look), colors):
        np.testing.assert_array_equal(line.get_xydata(), np.column_stack([2_000 * np.arange(2_501), share]))
        assert line.get_color() == color
    marks = ((500_000, "the places begin to change"), (2_106_000, "places at their full range"),
             (4_000_000, "end of the easy start"))
    above = [t.get_text() for t in fig.texts]
    assert above[:6] == [text for step, words in marks for text in (f"step {step:,}", words)]
    assert "from step 4,000,000 on" in above[-1].replace("\n", " ")
    assert [line.get_xdata()[0] for line in ax.lines[2:5]] == [step for step, _ in marks]
    assert [(p.get_x(), p.get_x() + p.get_width()) for p in ax.patches] == [(0, 500_000), (4_000_000, 5_000_000)]
    inside = {t.get_text(): t.get_color() for t in ax.texts}
    assert {"1 of 20", "10 of 20", "still\nphase", "the last\n1,000,000 steps:\nonly fully\nrandom scenes"} <= set(inside)
    assert (inside["Places of the plants"], inside["Random look"]) == colors
    assert [t.get_text() for t in ax.get_yticklabels()] == ["0%", "20%", "40%", "60%", "80%", "100%"]
    numbers = ctx.numbers["plot21"]
    assert [numbers[f"{k}_at_step"] for k in ("places_begin_to_change", "places_at_full_range", "easy_start_ends")] == [
        step for step, _ in marks]
    for name, drawn in (("steps", plan.step), ("places_percent", plan.places), ("random_look_percent", plan.look)):
        np.testing.assert_array_equal(numbers["course"][name], drawn[::20])
    style.plt.close(fig)


def test_runs_with_different_easy_starts_share_no_plan():
    new = easy_start_plan.planned(80, 5_000_000)
    curves = [SimpleNamespace(run=SimpleNamespace(random=True, cfg=cfg)) for cfg in (new, {**new, "first_places": 0.2})]
    ctx = SimpleNamespace(roles=SimpleNamespace(mean=False), exp1=lambda plot: curves)
    with pytest.raises(NotDrawable, match="different easy starts"):
        easy_start_plan.plot21(ctx)


@pytest.mark.parametrize("steps, run", [(100_000, None), (300_000, None), (1_400_000, None), (5_000_000, None),
                                        (5_000_000, 2_000_000), (5_000_000, 400_000)])
def test_the_names_in_the_plan_do_not_touch(steps, run, tmp_path, monkeypatch):
    """Plot 21 for many percentages: no text on another one, on a line or over the edge of the page. `run`: the length of a
    run that was made shorter after its start and keeps its plan."""
    pages = []
    monkeypatch.setattr(style.Page, "save", lambda page, name: pages.append(page))
    for percent in (1, 5, 10, 20, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100):
        cfg = {**easy_start_plan.planned(percent, steps), "num_train_frames": run or steps}
        easy_start_plan.draw_plan(make_plots.Context(tmp_path), cfg, "Random scenes.")
        fig = pages.pop().fig
        ax = fig.axes[-1]
        fig.draw_without_rendering()                                # it gives the names at the axes their places
        draw = fig.canvas.get_renderer()
        boxes = [(t.get_text(), t.get_window_extent(draw)) for t in (*fig.texts, *ax.texts, *ax.get_xticklabels(),
                                                                     *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label)]
        for i, (text, a) in enumerate(boxes):
            assert a.x0 >= 0 and a.y0 >= 0 and a.x1 <= fig.bbox.x1 and a.y1 <= fig.bbox.y1, (percent, text)
            assert not [other for other, b in boxes[:i] if a.overlaps(b)], (percent, text)
        for line in ax.lines[:2]:                                   # the places and the look, also between their points
            x, y = ax.transData.transform(line.get_xydata() if line is ax.lines[0] else np.column_stack([
                np.repeat(line.get_xdata(), 2)[1:], np.repeat(line.get_ydata(), 2)[:-1]])).T
            way = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
            at = np.linspace(0, way[-1], 4000)
            x, y = np.interp(at, way, x), np.interp(at, way, y)
            for t in ax.texts:
                b = t.get_window_extent(draw)
                assert not ((x > b.x0) & (x < b.x1) & (y > b.y0) & (y < b.y1)).any(), (percent, t.get_text())
        style.plt.close(fig)


def test_the_plan_needs_no_run(tmp_path, capsys):
    out = ["--out", str(tmp_path), "--runs", str(tmp_path / "no runs")]
    assert make_plots.main(["--full-random-percent", "60", "--frames", "3000000", *out]) == 0
    folder = tmp_path / "easy_start" / "60_percent_of_3000000_steps"
    assert (folder / "plot21_easy_start.png").is_file() and (folder / "thesis" / "plot21_easy_start.pdf").is_file()
    numbers = json.loads((folder / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["note"] == "calculated from the settings, no run"
    assert numbers["plot21"]["easy_start_ends_at_step"] == 1_800_000
    assert "a run of 3,000,000 steps with --full-random-percent 60." in notes_of(folder).replace("\n", " ")
    assert make_plots.parse_args(["--full-random-percent", "80"]).frames == 5_000_000
    for typed in (["--full-random-percent", "0"], ["--full-random-percent", "101"], ["--frames", "3000000"],
                  ["--full-random-percent", "80", "--frames", "99999"], ["--full-random-percent", "80", "--frames", "0"]):
        with pytest.raises(SystemExit):
            make_plots.main([*typed, *out])
    assert "nothing to draw" in capsys.readouterr().err


def test_an_interrupted_call_leaves_a_list_of_its_files(tmp_path):
    ctx = SimpleNamespace(out=tmp_path / "seed17", written=[])

    def interrupted(ctx):
        ctx.written.append("plot01.png")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        make_plots.Folder(ctx).draw({"Plot 1": interrupted})
    assert json.loads((ctx.out / "numbers.json").read_text())["files"] == ["plot01.png", "numbers.json"]
    (ctx.out / "numbers.json").write_text('{"files": ["plo')  # cut off: it must not stop the next call
    make_plots.clear(ctx.out)


def test_which_tests_are_still_to_do(random_runs, tmp_path, monkeypatch, capsys):
    folder = Path(shutil.copytree(random_runs, tmp_path / "runs"))
    for marker in folder.glob(f"*/{runs.SIM_MARKER}"):
        marker.unlink()
    part = next(p for p in folder.iterdir() if p.name.endswith("seed18_shared"))
    trials_csv = next((part / "evaluations").glob("*_final_test_*")) / "trials.csv"
    trials_csv.write_text("".join(trials_csv.read_text().splitlines(keepends=True)[:400]))  # stopped after 399 trials
    none = next(p for p in folder.iterdir() if p.name.endswith("seed18_separate"))
    shutil.rmtree(none / "evaluations")
    young = next(p for p in folder.iterdir() if p.name.endswith("target0.3"))  # still training: nothing to test yet
    (young / "train.csv").write_text("".join((young / "train.csv").read_text().splitlines(keepends=True)[:101]))
    shutil.rmtree(young / "evaluations")
    found = Found(arguments(folder))
    for run in found.all():
        run.load()
    todo = make_plots.tests_to_do(found)
    short, final = todo.values()
    assert len(short) == 1 and none.name in short[0] and "--episodes 30 --seed 110000" in short[0]
    assert len(final) == 2 and any(f"--resume {part.as_posix()}/evaluations/" in c for c in final)
    assert any(f"--run {none.as_posix()} " in c for c in final)
    assert make_plots.one_line(todo, "--seed 17") == "; ".join(
        [*short, *final, "python fruit-gym/student_rl/plotting/make_plots.py --seed 17"])
    assert make_plots.one_line({"a": [], "b": []}) == ""
    assert make_plots.parse_args(["--shared", "a b", "c"]).typed == '--shared "a b" c'
    monkeypatch.setattr(make_plots, "experiments", lambda *a: [])  # only what the program prints
    monkeypatch.setattr(make_plots, "background", lambda *a: SimpleNamespace(ctx=SimpleNamespace(written=[]), failed=[]))
    monkeypatch.setattr(sys, "argv", ["make_plots.py", "--runs", str(folder), "--out", str(tmp_path / "plots")])
    assert make_plots.main() == 0
    assert capsys.readouterr().out.splitlines()[-1].strip() == make_plots.one_line(todo, " ".join(sys.argv[1:]))


def test_the_printed_commands_find_the_run_folder(one_run):
    """They are started in f_2. A tag with a space gives a folder with a space, and --runs another folder."""
    assert runs.START_FOLDER == ROOT.parent
    inside = ROOT / "student_rl" / "runs" / "20270104_seed17"
    assert runs.in_command(inside) == "fruit-gym/student_rl/runs/20270104_seed17"
    for name in ("tau 0.1", "tau(0.1)", "a&b", "a;b"):  # each of them would break a line of PowerShell
        assert runs.in_command(inside.with_name(name)) == f'"fruit-gym/student_rl/runs/{name}"'
    assert [runs.quoted(t) for t in ("--seed", "17", r"C:\runs\a-b_c.d")] == ["--seed", "17", r"C:\runs\a-b_c.d"]
    folder = one_run.rename(one_run.with_name("a run with tau 0.1")).as_posix()  # not in f_2: the whole path
    run = Run(Path(folder)).load()
    assert f'--run "{folder}" --checkpoint "{folder}/checkpoint.pt" ' in run.test_command
    run.final_tests[0]["played"] = 1
    assert f' --resume "{folder}/evaluations/{run.final["folder"]}" --no-show' in make_plots.final_command(run)
    run.final_tests = []
    assert make_plots.final_command(run) == f'python fruit-gym/student_rl/final_test.py --run "{folder}" --no-show'


def test_a_part_of_the_final_test_does_not_hide_the_rest(one_run):
    run_of = lambda: Run(one_run).load()  # noqa: E731
    folder, start = one_run.as_posix(), "python fruit-gym/student_rl/final_test.py"
    full = next((one_run / "evaluations").glob("*_final_test_*"))
    whole = shutil.copytree(full, one_run.parent.parent / "whole")
    assert make_plots.final_command(run_of()) == ""
    part = keep_ripe(Path(shutil.copytree(full, full.with_name("20991231_235959_final_test_checkpoint"))), 1)
    assert make_plots.final_command(run_of()) == ""  # both finished
    lines = (full / "trials.csv").read_text().splitlines(keepends=True)
    second = shutil.copytree(full, full.with_name("20991231_000000_final_test_checkpoint"))
    (second / "trials.csv").write_text("".join(lines[:201]))
    assert make_plots.final_command(run_of()) == ""  # a second full test that was stopped does not matter
    (full / "trials.csv").write_text("".join(lines[:501]))  # the full test was stopped after 500 trials: go on with it
    assert make_plots.final_command(run_of()) == f"{start} --resume {folder}/evaluations/{full.name} --no-show"
    assert run_of().final["folder"] == full.name and run_of().final["state"] == "500 of 720 trials"  # it has more than the part
    shutil.rmtree(second)
    best = shutil.copytree(whole, full.with_name("20991230_000000_final_test_best"))
    change_json(best / "settings.json", checkpoint="runs/x/best.pt")  # not the last checkpoint: it never counts
    shutil.rmtree(full)  # only the part with 1 ripe fruit
    assert run_of().final["folder"] == part.name and not run_of().final["state"]
    assert make_plots.final_command(run_of()) == f"{start} --run {folder} --no-show"
    shutil.copytree(whole, full)
    assert make_plots.final_command(run_of()) == ""
    change_json(one_run / "config.json", num_train_frames=2 * STEPS)  # the training went on: the test is of an old checkpoint
    assert make_plots.final_command(run_of()) == f"{start} --run {folder} --no-show"


@pytest.mark.parametrize("episodes", [1, 7, 90, 125])
def test_one_page_for_a_run_that_is_still_training(one_run, tmp_path, monkeypatch, capsys, episodes):
    monkeypatch.setattr(style, "DPI", 40)
    train = pd.read_csv(one_run / "train.csv").iloc[:episodes]
    last = train.step.max()
    train.to_csv(one_run / "train.csv", index=False)
    for name, column in (("eval.csv", "step"), ("eval_episodes.csv", "frame"), ("scenes.csv", "frame"),
                         ("dormancy.csv", "step"), ("events.csv", "step"), ("picks.csv", "step")):
        table = pd.read_csv(one_run / name)
        table = table[table[column] <= last]
        (table.to_csv(one_run / name, index=False) if len(table) else (one_run / name).unlink())
    shutil.rmtree(one_run / "evaluations")
    assert make_plots.main(["--runs", str(one_run.parent), "--out", str(tmp_path / "plots"), "--run", one_run.name]) == 0
    assert [p.name for p in (tmp_path / "plots" / "one_run").glob("*.png")] == [f"one_run_{one_run.name}.png"]
    printed = capsys.readouterr().out
    assert ("no network update yet" in printed) == (episodes == 1)
    scenes = pd.read_csv(one_run / "scenes.csv").query("split == 'eval'")
    if len(scenes):  # the last evaluation, in % of the ripe fruits of its scenes
        last = scenes[scenes.frame == scenes.frame.max()]
        percent = 100 * last.ripe_picked.sum() / last.ripe.sum()
        assert f"ripe picks per episode {last.ripe_picked.mean():g} ({percent:.1f}% of the ripe fruits)" in printed
        now = pd.read_csv(one_run / "scenes.csv").query("split == 'train'").tail(100)
        assert f" episodes ({100 * now.ripe_picked.sum() / now.ripe.sum():.1f}% of the ripe fruits); unripe" in printed
        run = Run(one_run).load()
        run.scenes = run.scenes[run.scenes.split == "train"]  # eval.csv is written a moment before scenes.csv
        assert "nan" not in " ".join(make_plots.progress(run))


def test_one_page_for_a_run_in_the_fixed_scene(fixed_runs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(style, "DPI", 40)
    assert make_plots.main(["--runs", str(fixed_runs), "--out", str(tmp_path), "--run", "seed17_separate"]) == 0
    printed = capsys.readouterr().out  # picks per episode (of 4), no %
    assert "ripe picks per episode " in printed and "of the ripe fruits" not in printed


def test_final_tests_of_runs_from_different_scenes_side_by_side(random_runs, fixed_runs, tmp_path, monkeypatch):
    monkeypatch.setattr(style, "DPI", 40)
    a, b = sorted(random_runs.iterdir())[0], sorted(fixed_runs.iterdir())[0]
    assert make_plots.main(["--runs", str(random_runs), "--out", str(tmp_path), "--final-test", str(a), str(b)]) == 0
    assert list((tmp_path / "final_test").glob("*.png"))


def test_without_a_usable_run_the_program_says_so(tmp_path, one_run, monkeypatch, capsys):
    with pytest.raises(SystemExit, match="no run folder"):
        make_plots.main(["--runs", str(tmp_path / "empty"), "--out", str(tmp_path / "plots")])
    change_json(one_run / "config.json", dormancy_diagnostics=False)
    assert make_plots.main(["--runs", str(one_run.parent), "--out", str(tmp_path / "plots")]) == 0
    assert "no run with a dormancy log and one full block" in capsys.readouterr().out
    (one_run / "train.csv").unlink()  # its first episode is not finished
    for option in ("--run", "--final-test"):
        with pytest.raises(SystemExit, match="no finished episode yet"):
            make_plots.main(["--runs", str(one_run.parent), "--out", str(tmp_path / "plots"), option, str(one_run)])
    with pytest.raises(SystemExit, match="no finished episode yet"):  # also by its name
        make_plots.main(["--runs", str(one_run.parent), "--out", str(tmp_path / "plots"), "--run", one_run.name])


def test_the_program_starts_from_any_folder_without_torch(tmp_path):
    script = ROOT / "student_rl" / "plotting" / "make_plots.py"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0 and "--final-test" in done.stdout, done.stderr
    code = "import sys, student_rl.plotting.make_plots; print('torch' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.stdout.strip() == "False", done.stderr


def test_every_setting_that_is_compared_exists_in_the_trainer(random_runs, fixed_runs):
    """The lists in roles.py and the example runs follow the trainer's configuration."""
    pytest.importorskip("torch")
    pytest.importorskip("dm_env")
    from student_rl.easy_start import growth
    from student_rl.train_fruitgym import Config

    for folder, random in ((random_runs, True), (fixed_runs, False)):
        config = Config()
        if random:
            config.enter_stage_2(0)
        known = set(config.to_dict())
        assert set(roles.ROLE_KEYS + roles.FREE_KEYS + roles.INPUT_KEYS + roles.LOG_KEYS) <= known
        cfg = json.loads((sorted(folder.iterdir())[0] / "config.json").read_text(encoding="utf-8"))
        assert set(cfg) <= known  # a new option of the trainer does not matter here, a renamed one does
        if random:  # the example's easy start is the trainer's, for 75 percent of 2,000,000 steps
            start = ("still_episodes", "places_episodes", "first_looks", "more_looks")
            assert cfg["first_places"] == config.first_places and tuple(cfg[k] for k in start) == growth(75, 1000)
