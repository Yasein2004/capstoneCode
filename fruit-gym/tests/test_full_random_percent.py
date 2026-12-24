"""--full-random-percent without a simulation: the easy start of the random scenes as a percentage of the run
(student_rl/easy_start.py, growth()), turned into steps once, when the random scenes begin.
"""

import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from student_rl import easy_start, scene_log


def settings(percent, frames, limit=2000):
    """What config.json of a new run says about its easy start."""
    still, places, looks, more = easy_start.growth(percent, frames / limit)
    return dict(randomize_domain=True, easy_start_episode=0, episode_limit=limit, first_places=0.0,
                still_episodes=still, places_episodes=places, first_looks=looks, more_looks=more)


# ---------------------------------------------------------------------------
# the calculation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("percent, frames, places, look", [
    (75, 2_000_000, 800_000, 1_520_000),  # the growth of new runs before this option existed
    (75, 1_000_000, 400_000, 760_000),    # the growth of the run started on 2026-12-23 at 06:33
    (75, 1_400_000, 568_000, 1_080_000),
    (75, 3_000_000, 1_200_000, 2_280_000),
    (80, 1_000_000, 422_000, 800_000),    # 80 is the default
    (80, 1_400_000, 590_000, 1_120_000),
    (80, 2_000_000, 842_000, 1_600_000),
    (80, 3_000_000, 1_264_000, 2_400_000),
    (25, 2_000_000, 274_000, 520_000),
    (50, 2_000_000, 526_000, 1_000_000),
    (50, 1_400_000, 378_000, 720_000),
    (100, 2_000_000, 1_052_000, 2_000_000),
    (35.2, 6_250_000, 1_158_000, 2_200_000),  # 55 blocks; without round() a rounding error makes it 56
])
def test_the_steps_of_a_percentage(percent, frames, places, look):
    assert easy_start.complete_from(settings(percent, frames)) == (places, look)


@pytest.mark.parametrize("percent", ["0.5", "10", "33.3", "50", "75", "76", "100"])
def test_the_look_is_complete_exactly_there_and_the_places_at_ten_nineteenths(percent):
    for frames in range(60_000, 12_000_001, 60_000):
        blocks = math.ceil(Fraction(percent) * frames / (100 * 2000 * easy_start.BLOCK))  # exact
        still, places, first, more = easy_start.growth(float(percent), frames / 2000)
        looks = [easy_start.random_looks(b, first, more) for b in range(blocks + 2)]
        assert looks[0] == 1 and looks == sorted(looks)
        assert looks[blocks - 1] < 20 == looks[blocks] == looks[blocks + 1], (percent, frames)
        assert easy_start.fully_random_from(0.0, places, first, more) == blocks * 20, (percent, frames)
        assert abs(places - blocks * 20 * 10 / 19) <= 0.5
        assert abs(still - blocks * 20 / 8) <= 0.5 and 0 < still < places


def test_the_plan_of_the_experiments():
    """5,000,000 steps, 80 percent: the plants stay at their places for 500,000 steps, then the places grow in a straight
    line and are complete at step 2,106,000, as they were with the start at 20 percent."""
    still, places, first, more = easy_start.growth(80, 2500)
    assert (still, places, first, more) == (250, 1053, 1, 0.19)
    share = [easy_start.places_share(n, 0.0, places, still) for n in range(2500)]
    assert set(share[:251]) == {0.0} and 0 < share[251] and share[1052] < 1 and set(share[1053:]) == {1.0}
    steps = np.diff(share[250:1054])
    assert np.allclose(steps, 1 / 803)  # a straight line
    assert [round(100 * share[n]) for n in (0, 500, 750)] == [0, 31, 62]
    assert all(new <= easy_start.places_share(n, 0.2, places) for n, new in enumerate(share))  # never harder than before


def test_0_percent_is_fully_random_from_the_first_episode():
    still, places, first, more = easy_start.growth(0, 1000)
    episodes = [easy_start.scene_options(n, seed=17, first_places=0.0, still_episodes=still, places_episodes=places,
                                         first_looks=first, more_looks=more, backgrounds=(5, 0)) for n in range(100)]
    assert all(e["places"] == 1.0 and e["random_look"] for e in episodes)
    shown = [e["background"] for e in episodes]
    assert all(sorted(shown[i:i + 5]) == list(range(5)) for i in range(0, 100, 5))
    assert easy_start.complete_from(settings(0, 2_000_000)) is None  # no easy start


def test_runs_without_an_easy_start_have_no_steps():
    assert easy_start.complete_from({}) is None
    assert easy_start.complete_from({**settings(75, 2_000_000), "randomize_domain": False}) is None
    assert easy_start.complete_from({**settings(75, 2_000_000), "easy_start_episode": -1}) is None
    assert easy_start.complete_from({**settings(75, 2_000_000), "more_looks": 0}) == (800_000, math.inf)


def test_the_steps_count_from_where_the_random_scenes_began():
    switched = {**settings(75, 2_000_000), "easy_start_episode": 800}
    assert easy_start.complete_from(switched, 1_000_000) == (1_800_000, 2_520_000)
    assert easy_start.complete_from(switched) == (2_400_000, 3_120_000)  # not known: 800 episodes of full length


# ---------------------------------------------------------------------------
# the trainer
# ---------------------------------------------------------------------------

GROWTH = ("easy_start_episode", "still_episodes", "places_episodes", "first_looks", "more_looks")


class Stop(Exception):
    """main() has reached the Workspace."""


@pytest.fixture()
def trainer(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("dm_env")
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "DrM"))
    monkeypatch.syspath_prepend(str(root / "fruit-gym" / "student_rl"))
    import train_fruitgym

    def workspace(cfg, run_dir, **kwargs):
        raise Stop(cfg)

    monkeypatch.setattr(train_fruitgym, "RealWorkspace", train_fruitgym.Workspace, raising=False)
    monkeypatch.setattr(train_fruitgym, "Workspace", workspace)
    monkeypatch.setattr(train_fruitgym, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(train_fruitgym, "HERE", tmp_path)  # no probe there: a new run only warns
    return train_fruitgym


def start(trainer, *argv):
    """The settings with which main() would train."""
    with pytest.raises(Stop) as stop:
        trainer.main([str(a) for a in argv])
    return stop.value.args[0]


def growth_of(cfg):
    return tuple(getattr(cfg, name) for name in GROWTH)


def save(trainer, folder, cfg, step, episode=None):
    """A checkpoint at `step`, as far as main() reads it."""
    import torch

    (folder / "buffer").mkdir(parents=True)
    np.savez(folder / "buffer" / "episode.npz", reward=np.zeros(3, np.float32))
    torch.save({"format": trainer.checkpointing.FORMAT, "step": step,
                "episode": step // cfg.episode_limit if episode is None else episode,
                "meta": {"cfg": json.loads(json.dumps(cfg.to_dict()))},
                "agent_kwargs": cfg.agent_kwargs((6, 84, 84), (5,))}, folder / "checkpoint.pt")
    return folder


@pytest.mark.parametrize("argv, growth, text", [
    (["--frames", 5_000_000], (0, 250, 1053, 1, 0.19), "500,000|2,106,000|4,000,000"),
    (["--frames", 2_000_000], (0, 100, 421, 1, 0.475), "200,000|842,000|1,600,000"),
    (["--frames", 2_000_000, "--full-random-percent", 80], (0, 100, 421, 1, 0.475), "200,000|842,000|1,600,000"),
    (["--frames", 2_000_000, "--full-random-percent", 75], (0, 95, 400, 1, 0.5), "190,000|800,000|1,520,000"),
    (["--full-random-percent", 50, "--frames", 2_000_000], (0, 62, 263, 1, 0.76), "124,000|526,000|1,000,000"),
    (["--frames", 1_000_000], (0, 50, 211, 1, 0.95), "100,000|422,000|800,000"),
    ([], (0, 70, 295, 1, 0.678571429), "140,000|590,000|1,120,000"),  # the default length, 1,400,000 steps
])
def test_a_new_run_gets_its_growth_from_its_own_length(trainer, capsys, argv, growth, text):
    cfg = start(trainer, "--randomize-domain", *argv)
    assert growth_of(cfg) == growth
    saved = json.loads(next(trainer.RUNS_DIR.glob("*/config.json")).read_text())
    assert tuple(saved[name] for name in GROWTH) == growth and trainer.Config.from_dict(saved) == cfg
    assert saved["first_places"] == 0
    still, places, look = text.split("|")
    out = capsys.readouterr().out
    assert (f"easy start: the plants' places change from about step {still} on, have their full range from about step "
            f"{places}; ") in out
    assert f"are random in every episode from about step {look}\n" in out and "easy start on" in out


def test_100_percent_says_that_the_scenes_get_harder_until_the_end(trainer, capsys):
    start(trainer, "--randomize-domain", "--frames", 2_000_000, "--full-random-percent", 100)
    assert "from about step 2,000,000; the scenes get harder until the end of this run" in capsys.readouterr().out


@pytest.mark.parametrize("argv, fully_random", [([], False), (["--randomize-domain", "--scene", "original"], True)])
def test_runs_without_an_easy_start_get_no_growth(trainer, capsys, argv, fully_random):
    cfg = start(trainer, "--frames", 1_000_000, *argv)
    assert growth_of(cfg) == (-1, 0, 400, 1, 0.5)  # untouched
    out = capsys.readouterr().out
    assert "easy start:" not in out and ("every training scene is fully random" in out) == fully_random


def test_0_percent_trains_on_fully_random_scenes_with_the_seeds_of_training(trainer, monkeypatch, capsys):
    """The evaluations (100000 ...) and the final test (200000 to 247999) keep their scenes for themselves."""
    cfg = start(trainer, "--randomize-domain", "--frames", 2_000_000, "--full-random-percent", 0)
    assert "easy start off" in (out := capsys.readouterr().out) and "every training scene is fully random" in out
    monkeypatch.setattr(easy_start, "backgrounds_of", lambda env: (5, 0))
    seen = []
    env = SimpleNamespace(env=None, reset=lambda seed, options=None: seen.append((seed, options)))
    lowest = SimpleNamespace(integers=lambda low, high=None: 0 if high is None else low)  # the smallest possible seed
    workspace = SimpleNamespace(cfg=cfg, env=env, seed_rng=lowest, scene_log=None, diag=None)
    for workspace.global_episode in range(300):
        trainer.RealWorkspace._reset_train(workspace)
    assert {seed for seed, _ in seen} == {1_000_000}
    assert all(options["places"] == 1.0 and options["random_look"] for _, options in seen)


@pytest.mark.parametrize("value", ["1520000", "100.5", "-0.5", "nan", "75%", "abc", ""])
def test_only_a_percentage_is_accepted(trainer, capsys, value):
    with pytest.raises(SystemExit) as stop:
        trainer.main(["--randomize-domain", f"--full-random-percent={value}"])
    assert stop.value.code == 2 and "is not a percentage from 0 to 100" in capsys.readouterr().err
    assert not trainer.RUNS_DIR.exists()


@pytest.mark.parametrize("argv, message", [
    ([], "needs --randomize-domain"),
    (["--randomize-domain", "--scene", "original"], "does not fit --scene original"),
])
def test_only_random_scenes_with_an_easy_start_take_the_option(trainer, argv, message):
    with pytest.raises(SystemExit, match=message):
        trainer.main([*argv, "--full-random-percent", "0"])
    assert not trainer.RUNS_DIR.exists()


@pytest.mark.parametrize("own, text", [
    ({}, "800,000; |1,520,000\n"),                                                                   # 75 percent
    ({"still_episodes": 62, "places_episodes": 263, "more_looks": 0.76}, "124,000 on|526,000; |1,000,000\n"),  # 50 percent
    ({"places_episodes": 0, "first_looks": 20, "more_looks": 0.0}, "easy start off|fully random\n"),  # 0 percent
    ({"scene": "x02_bush", "first_places": 0.2, "places_episodes": 200, "more_looks": 1},          # the run of 06:33
     "from about step 0 on|400,000; |760,000\n"),
])
def test_a_resumed_or_extended_run_keeps_its_growth(trainer, tmp_path, capsys, own, text):
    cfg = trainer.Config(num_train_frames=2_000_000)
    cfg.enter_stage_2(0)
    for name, value in own.items():
        setattr(cfg, name, value)
    run = save(trainer, tmp_path / "run", cfg, 1_500_000)
    assert growth_of(start(trainer, "--resume", run)) == growth_of(cfg)
    longer = start(trainer, "--resume", run, "--frames", 3_000_000)
    assert longer.num_train_frames == 3_000_000 and growth_of(longer) == growth_of(cfg)
    out = capsys.readouterr().out
    assert all(out.count(part) == 2 for part in text.split("|"))  # both start messages say it
    again = start(trainer, "--resume", run, "--randomize-domain", "--frames", 3_000_000)  # it is random already
    assert growth_of(again) == growth_of(cfg)
    for more in ([], ["--randomize-domain"]):
        with pytest.raises(SystemExit, match="--full-random-percent cannot change on --resume"):
            trainer.main(["--resume", str(run), "--full-random-percent", "0", *more])


@pytest.mark.parametrize("option, places, look", [([], 1_842_000, 2_600_000),
                                                  (["--full-random-percent", 50], 1_526_000, 2_000_000),
                                                  (["--full-random-percent", 0], None, None)])
def test_a_run_that_changes_to_random_scenes_counts_from_there(trainer, tmp_path, option, places, look):
    run = save(trainer, tmp_path / "run", trainer.Config(num_train_frames=1_400_000), 1_000_000)
    cfg = start(trainer, "--resume", run, "--randomize-domain", "--frames", 3_000_000, *option)
    assert cfg.easy_start_episode == 500
    assert easy_start.complete_from(cfg.to_dict()) == (None if places is None else (places, look))


def test_a_run_that_changes_to_random_scenes_after_episodes_that_ended_early(trainer, tmp_path, capsys):
    """800 episodes in 1,000,000 steps: the messages must not take them for 1,600,000 steps."""
    run = save(trainer, tmp_path / "run", trainer.Config(num_train_frames=1_400_000), 1_000_000, episode=800)
    cfg = start(trainer, "--resume", run, "--randomize-domain", "--frames", 3_000_000)
    assert growth_of(cfg) == (800, 100, 421, 1, 0.475)
    text = ("change from about step 1,200,000 on, ", "full range from about step 1,842,000; ",
            "in every episode from about step 2,600,000\n")
    out = capsys.readouterr().out
    assert all(part in out for part in text)
    # stopped and resumed: scenes.csv knows where the random scenes began
    (tmp_path / "later").mkdir()
    later = save(trainer, tmp_path / "later" / "run", cfg, 1_100_000, episode=850)
    scenes = scene_log.SceneLog(later)
    scenes.write([{"frame": 1_002_000, "split": "train", "episode": 801, "steps": 2000, "places": 0.0, "random_look": 0,
                   "ripe": 4, "ripe_picked": 0}])
    scenes.close()
    start(trainer, "--resume", later)
    out = capsys.readouterr().out
    assert all(part in out for part in text)
    (later / "config.json").write_text(json.dumps(cfg.to_dict()))
    assert "harder until about step 2,600,000; the places" in scene_log.report(later)


def test_the_change_to_random_scenes_needs_the_option_for_random_scenes(trainer, tmp_path):
    run = save(trainer, tmp_path / "run", trainer.Config(), 1_000_000)
    with pytest.raises(SystemExit, match="--full-random-percent needs --randomize-domain"):
        trainer.main(["--resume", str(run), "--full-random-percent", "50"])


def test_a_finished_run_needs_more_steps_first(trainer, tmp_path):
    run = save(trainer, tmp_path / "run", trainer.Config(), 1_400_000)
    (run / "eval.csv").write_text("frame\n1400000\n")
    with pytest.raises(SystemExit, match="pass --frames larger than that"):
        trainer.main(["--resume", str(run), "--randomize-domain"])


def test_a_smoke_run_works(trainer):
    cfg = start(trainer, "--smoke", "--randomize-domain")
    assert growth_of(cfg) == (0, 2, 11, 1, 19.0) and easy_start.complete_from(cfg.to_dict()) == (1100, 2000)
    longer = start(trainer, "--smoke", "--randomize-domain", "--frames", 12_000, "--tag", "longer")
    assert growth_of(longer) == (0, 12, 53, 1, 3.8)  # episodes of 100 steps


# ---------------------------------------------------------------------------
# the progress report and the plots
# ---------------------------------------------------------------------------

def test_the_report_names_the_steps_of_the_run(tmp_path):
    first_line = lambda: scene_log.report(tmp_path).splitlines()[0]  # noqa: E731
    (tmp_path / scene_log.FILE).write_text(",".join(scene_log.COLUMNS) + "\n")
    assert first_line() == "Training episodes with at least one ripe pick:"  # no settings there
    config = tmp_path / "config.json"
    config.write_text(json.dumps(settings(75, 2_000_000)))
    assert "harder until about step 1,520,000; the places" in first_line()
    assert "their full range from about step 800,000)" in first_line()
    # fully random from the start; just being written; without the values of an easy start
    for text in (json.dumps(settings(0, 2_000_000)), "{", '{"randomize_domain": true, "easy_start_episode": 0}'):
        config.write_text(text)
        assert first_line() == "Training episodes with at least one ripe pick:"
    # a run that changed from the fixed scene to random ones has them only in the file of that start
    config.write_text(json.dumps({"randomize_domain": False}))
    for stamp, percent in (("20270101_080000", 25), ("20270102_080000", 50)):
        (tmp_path / f"config_resume_{stamp}.json").write_text(json.dumps(settings(percent, 2_000_000)))
    assert "until about step 1,000,000; " in first_line() and "from about step 526,000)" in first_line()


def test_the_report_starts_as_a_script(tmp_path):
    (tmp_path / scene_log.FILE).write_text(",".join(scene_log.COLUMNS) + "\n")
    (tmp_path / "config.json").write_text(json.dumps(settings(75, 2_000_000)))
    done = subprocess.run([sys.executable, "-B", scene_log.__file__, str(tmp_path)], capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 0 and "about step 800,000" in done.stdout, done.stderr


@pytest.mark.parametrize("percent, step", [(75, 1_520_000), (0, 0)])
def test_the_plots_draw_no_line_for_a_run_without_an_easy_start(percent, step):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    from student_rl.plotting.runs import Run

    train = pd.DataFrame({"episode": range(1, 1001), "step": range(2000, 2_002_000, 2000)})
    run = SimpleNamespace(cfg=settings(percent, 2_000_000), random=True, train=train, limit=2000)
    assert Run.full_difficulty.fget(run) == step
