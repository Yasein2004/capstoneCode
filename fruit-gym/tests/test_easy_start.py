"""Stage 2 without a simulation: the easy start (student_rl/easy_start.py), the trainer's settings for
randomised runs, the times of the evaluations, the guard of --resume and scenes.csv.

The random scenes themselves are tested in test_stage2_scenes.py.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from student_rl import easy_start, scene_log
from student_rl.train_env import TrainEnvConfig, random_scenes_sha256


def options(episode, seed=17):
    """The options of training episode `episode` (from 0) with the trainer's own numbers."""
    return easy_start.scene_options(episode, seed=seed, first_places=0.2, places_episodes=200, first_looks=1,
                                    more_looks=1, backgrounds=(21, 4))


# ---------------------------------------------------------------------------
# the schedule
# ---------------------------------------------------------------------------

def test_random_looks_begin_with_one_of_twenty_episodes_and_grow_by_one():
    looks = np.array([options(n)["random_look"] for n in range(500)]).reshape(25, 20).sum(axis=1)
    assert looks.tolist() == [*range(1, 21), *[20] * 5]  # all from episode 381 on = step 760,000


def test_every_background_is_shown_once_before_any_comes_back():
    shown = [options(n)["background"] for n in range(500) if options(n)["random_look"]]
    assert len(shown) == 310
    for first in range(0, len(shown) - 20, 21):
        assert sorted(shown[first:first + 21]) == list(range(21))
        assert shown[first + 20] == 4  # the background of the normal look comes last
    # a normal look has no background of its own
    assert all(("background" in options(n)) == options(n)["random_look"] for n in range(100))


def test_places_grow_in_a_line():
    assert [round(options(n)["places"], 3) for n in (0, 50, 100, 199, 200, 499)] == [0.2, 0.4, 0.6, 0.996, 1.0, 1.0]
    assert easy_start.places_share(0, first=0.2, episodes=0) == 1.0


def test_schedule_depends_on_seed_and_episode_alone():
    assert [options(n) for n in range(60, 100)] == [options(n) for n in range(60, 100)]  # as after a resume
    assert [options(n) for n in range(100)] != [options(n, seed=18) for n in range(100)]


# ---------------------------------------------------------------------------
# the trainer's settings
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


def test_a_new_randomised_run(trainer):
    cfg = trainer.Config()
    cfg.enter_stage_2(0)
    cfg.finalize()
    cfg.validate()
    assert (cfg.easy_start_episode, cfg.num_eval_episodes) == (0, 5)
    assert (cfg.eval_every_frames, cfg.eval_offset_frames) == (100_000, 10_000)
    assert trainer.Config.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    kwargs = cfg.env_config().env_kwargs()
    json.dumps(kwargs)  # the trainer writes them to env_kwargs.json
    assert Path(kwargs["config_path"]).name == "x02_bush_random.yaml" and Path(kwargs["config_path"]).is_file()
    assert "fixed_scene" not in kwargs


def test_the_old_random_scenes_stay_as_they_were(trainer):
    cfg = trainer.Config(scene="original")
    every = cfg.eval_every_frames
    cfg.enter_stage_2(0)
    assert (cfg.easy_start_episode, cfg.eval_every_frames, cfg.eval_offset_frames) == (-1, every, 0)
    for scene in ("original", "x02_bush"):  # neither the old random scenes nor a fixed scene has a file of its own
        assert "config_path" not in TrainEnvConfig(scene=scene).env_kwargs()
    assert "config_path" not in TrainEnvConfig(scene="original", randomize_domain=True).env_kwargs()


def test_stage_1_runs_keep_their_config_file(trainer):
    """A new key would make two equal stage-1 runs look different (the plots compare config.json)."""
    saved = trainer.Config().to_dict()
    assert not set(trainer.STAGE_2_FIELDS) & set(saved)
    assert trainer.Config.from_dict(saved) == trainer.Config()
    old = trainer.Config.from_dict({**saved, "randomize_domain": True})  # a randomised run from before
    assert (old.easy_start_episode, old.eval_offset_frames) == (-1, 0)


def test_the_easy_start_of_a_switched_run_counts_from_the_switch(trainer):
    cfg = trainer.Config()
    cfg.enter_stage_2(100)
    assert cfg.easy_start_episode == 100 and cfg.eval_offset_frames == 10_000


@pytest.mark.parametrize("every, offset, steps", [
    (100_000, 10_000, {0: 90_000, 89_999: 90_000, 90_000: 190_000, 92_000: 190_000, 100_000: 190_000,
                       490_000: 590_000}),
    (20_000, 0, {0: 20_000, 19_999: 20_000, 20_000: 40_000, 21_000: 40_000}),  # stage 1
    (500, 0, {0: 500, 500: 1000}),                                             # --smoke
])
def test_times_of_the_evaluations(trainer, every, offset, steps):
    cfg = SimpleNamespace(eval_every_frames=every, eval_offset_frames=offset)
    for step, expected in steps.items():
        assert trainer.Workspace._next_eval(SimpleNamespace(cfg=cfg, global_step=step)) == expected


def test_resume_refuses_changed_random_scenes(trainer, tmp_path):
    import torch

    cfg = trainer.Config()
    cfg.enter_stage_2(0)
    meta = {"cfg": cfg.to_dict(), "env_fingerprint": {"randomisation_config_sha256": "0" * 64}}
    torch.save({"format": trainer.checkpointing.FORMAT, "meta": meta, "agent_kwargs": {}, "step": 10, "episode": 3},
               tmp_path / "checkpoint.pt")
    (tmp_path / "train.csv").write_text("frame\n10\n20\n")
    with pytest.raises(SystemExit, match="have changed since it was saved"):
        trainer.main(["--resume", str(tmp_path)])
    assert (tmp_path / "train.csv").read_text() == "frame\n10\n20\n"  # refused before anything is trimmed
    assert random_scenes_sha256("x02_bush") != random_scenes_sha256("original")


@pytest.mark.parametrize("cut", [b"6000,1", b"6000", b"\0\0\0\0", b""])
def test_resume_drops_a_row_that_a_power_cut_left_incomplete(trainer, tmp_path, cut):
    path = tmp_path / "train.csv"
    whole = b"frame,ripe,reward\r\n2000,1,0.5\r\n4000,0,-3.25\r\n"
    path.write_bytes(whole + cut)
    trainer._trim_csv(path, 10_000)
    assert path.read_bytes() == whole
    trainer._trim_csv(path, 2000)
    assert path.read_bytes() == b"frame,ripe,reward\r\n2000,1,0.5\r\n"


# ---------------------------------------------------------------------------
# scenes.csv
# ---------------------------------------------------------------------------

def row(frame, split="train", picked=0, look=0, **more):
    return {"frame": frame, "split": split, "episode": frame // 2000, "places": 0.5, "random_look": look, "ripe": 4,
            "ripe_picked": picked, **more}


def test_scene_log_and_its_report(tmp_path):
    log = scene_log.SceneLog(tmp_path)
    log.write([row(2000, picked=1)])
    log.write([row(4000, look=1), row(4000, "eval", picked=2, look=1)])
    text = scene_log.report(tmp_path)
    assert "1 of 1 (100%)" in text and "0 of 1 (0%)" in text
    assert "Last 2 training episodes with a ripe pick: 1 of 2 (50%), ripe fruit picked: 12%" in text
    assert "normal look: 1 of 1 (100%), random look: 0 of 1 (0%)" in text
    assert "step     4,000: episodes with a ripe pick 1 of 1 (100%), ripe fruit picked 50%" in text
    assert (tmp_path / scene_log.FILE).read_text().splitlines()[0] == ",".join(scene_log.COLUMNS)


def test_older_random_scenes_count_as_fully_random():
    env = SimpleNamespace(_last_reset_stats={"attempts": 1}, red_blocks=[], green_blocks=[], fruit_instances={})
    env.unwrapped = env
    facts = scene_log.scene_facts(env, 3)
    assert (facts["places"], facts["random_look"], facts["attempts"], facts["leaf_plants"]) == (1.0, 1, 1, "")


def test_a_locked_file_never_stops_the_training(tmp_path, capsys):
    log = scene_log.SceneLog(tmp_path)
    log.path.mkdir()  # cannot be opened, like a file that is open in Excel
    log.write([row(2000)])
    log.write([row(4000)])
    assert capsys.readouterr().out.count("cannot be written now") == 1
    log.path.rmdir()
    log.write([row(6000)])
    assert [line.split(",")[0] for line in log.path.read_text().split()] == ["frame", "2000", "4000", "6000"]
