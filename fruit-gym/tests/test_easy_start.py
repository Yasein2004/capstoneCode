"""Stage 2 without a simulation: the easy start (student_rl/easy_start.py), the trainer's settings for
randomised runs, the times of the evaluations, the guard of --resume and scenes.csv.

The random scenes themselves are tested in test_stage2_scenes.py.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from fruit_gym.randomisers.textures import SkyboxRandomiser
from student_rl import easy_start, scene_log
from student_rl.train_env import CONFIG_DIR, SCENES, TrainEnvConfig, random_scenes_sha256

SKYBOXES = CONFIG_DIR.parent / "envs" / "xmls" / "textures" / "skyboxes"


def options(episode, seed=17, backgrounds=(5, 0)):
    """The options of training episode `episode` (from 0) in a run of 2,000,000 steps with 75 percent."""
    return easy_start.scene_options(episode, seed=seed, first_places=0.0, still_episodes=95, places_episodes=400,
                                    first_looks=1, more_looks=0.5, backgrounds=backgrounds)


def settings(name):
    return yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))["domain_randomization"]


# ---------------------------------------------------------------------------
# the 5 backgrounds
# ---------------------------------------------------------------------------

def test_training_and_final_test_show_the_same_5_backgrounds():
    five = settings("x02_bush_natural.yaml")["skybox"]["images"]
    assert five == ["field_2.png", "field_3.png", "field_5.png", "forest.png", "park.png"]
    assert settings("final_test.yaml")["skybox"]["images"] == five
    assert [path.name for path in SkyboxRandomiser(SKYBOXES, five)._skyboxes] == five
    with pytest.raises(FileNotFoundError, match="no_such.png"):
        SkyboxRandomiser(SKYBOXES, ["park.png", "no_such.png"])


def test_the_five_evaluation_scenes_show_each_background_once(monkeypatch):
    """The training chooses its backgrounds itself; without the rule the evaluation scenes had park twice, never forest."""
    from fruit_gym.randomisers import look
    from student_rl.train_fruitgym import Config

    shown, others = [], []

    class Other:  # stands for light, table and plant colours
        def apply(self, *, rng, **_):
            others.append(rng.random())

    monkeypatch.setattr(look, "skybox_texture_id", lambda model: 0)
    monkeypatch.setattr(look, "upload_skybox_texture", lambda model, ctx, *, tex_id, path: shown.append(path.name))
    s = settings("x02_bush_natural.yaml")
    five, first = s["skybox"]["images"], Config().eval_seed

    def backgrounds(by_seed, *resets):
        shown.clear(), others.clear()
        r = look.LookRandomiser([SkyboxRandomiser(SKYBOXES, five), Other()], s["look"]["normal"], by_seed)
        for seed, options in resets:
            r.begin_episode(options, seed)
            r.apply(spec=None, model=None, data=None, rng=np.random.default_rng(7 if seed is None else seed))
        return shown[:], others[:]

    evaluation = [(first + i, {}) for i in range(5)]
    assert s["look"]["background_by_seed"] is True
    now, before = backgrounds(True, *evaluation), backgrounds(False, *evaluation)
    assert now[0] == five and before[0] != five and now[1] == before[1]  # only the backgrounds are others
    # a wish goes first, and a reset without a seed draws as before
    assert backgrounds(True, (first, {"background": 3}))[0] == ["forest.png"]
    assert backgrounds(True, (None, {}))[0] == backgrounds(False, (None, {}))[0]


def test_the_natural_scenes_differ_only_in_the_backgrounds_and_the_free_arm():
    new, before = settings("x02_bush_natural.yaml"), settings("x02_bush_random.yaml")
    assert new["look"]["normal"].pop("background") == "field_2.png" in new["skybox"].pop("images")
    assert before["look"]["normal"].pop("background") == "campus.png"
    assert new["look"].pop("background_by_seed") is True and "background_by_seed" not in before["look"]
    assert new["ripe_in_reach"].pop("arm_gap") == 0.03 and "arm_gap" not in before["ripe_in_reach"]
    assert new == before
    assert SCENES["x02_bush_natural"] is SCENES["x02_bush"]  # the fixed scene


@pytest.mark.parametrize("trained_on_random_scenes, scene", [(False, "x02_bush_natural"), (True, "x02_bush")])
def test_evaluators_show_the_5_backgrounds_or_the_runs_own(trained_on_random_scenes, scene, tmp_path, monkeypatch):
    """--randomize-domain with a stage-1 run gives the scenes of new runs; the run started on 2026-12-23 at
    06:33 is tested on its own scenes with 21 backgrounds."""
    import torch

    from student_rl import evaluate_multicam, evaluate_record

    class Built(Exception):
        pass

    def stop_here(config):
        raise Built(config.scene)

    meta = {"env_config": {"scene": "x02_bush", "randomize_domain": trained_on_random_scenes},
            "env_kwargs": {"randomize_domain": trained_on_random_scenes}, "cameras": ["wrist1", "wrist2"]}
    torch.save({"meta": meta, "step": 1}, tmp_path / "best.pt")
    for module, args in ((evaluate_record, ["--out-dir", str(tmp_path / "out")]),
                         (evaluate_multicam, ["--agent", "student_rl.algorithms.drm_agent"])):
        monkeypatch.setattr(module, "make_train_env", stop_here)
        with pytest.raises(Built, match=f"^{scene}$"):
            module.main(["--checkpoint", str(tmp_path / "best.pt"), "--randomize-domain", *args])


def test_finished_runs_keep_all_backgrounds():
    """The fixed scene draws its background (campus) from the whole folder: another number of files there
    would silently change the scene of stage 1."""
    assert len(SkyboxRandomiser(SKYBOXES)._skyboxes) == 21
    for name in ("multi_strawb.yaml", "x02_bush_random.yaml"):
        assert settings(name)["skybox"] == {"enabled": True}


# ---------------------------------------------------------------------------
# the schedule
# ---------------------------------------------------------------------------

def test_random_looks_begin_with_one_of_twenty_episodes_and_grow_by_one_every_40():
    looks = np.array([options(n)["random_look"] for n in range(880)]).reshape(44, 20).sum(axis=1)
    # 1, 1, 2, 2, ... 19, 19 and then all, from episode 761 on = step 1,520,000
    assert looks.tolist() == [*np.repeat(range(1, 20), 2), *[20] * 6]


def test_the_growth_takes_twice_as_long_as_in_the_first_run():
    """The run started on 2026-12-23 at 06:33: places full at step 400,000, looks at 760,000."""
    places, looks = easy_start.places_share, easy_start.random_looks
    assert all(places(2 * n, 0.2, 400) == places(n, 0.2, 200) for n in range(250))
    assert [looks(b, 1, 0.5) for b in range(50)] == [looks(b // 2, 1, 1) for b in range(50)]
    assert [looks(b, 1, 1) for b in range(25)] == [*range(1, 21), *[20] * 5]


@pytest.mark.parametrize("count, normal", [(5, 0), (21, 0)])  # new runs, and the run started on 2026-12-23 at 06:33
def test_every_background_is_shown_once_before_any_comes_back(count, normal):
    episodes = [options(n, backgrounds=(count, normal)) for n in range(880)]
    shown = [o["background"] for o in episodes if o["random_look"]]
    assert len(shown) == 500
    for first in range(0, len(shown) - count + 1, count):
        assert sorted(shown[first:first + count]) == list(range(count))
        assert shown[first + count - 1] == normal  # the background of the normal look comes last
    # a normal look has no background of its own
    assert all(("background" in o) == o["random_look"] for o in episodes)


def test_places_grow_in_a_line():
    """First the plants stay at their places; the runs before 2026-12-24, 17:00 began at 20 percent and grew at once."""
    assert [round(options(n)["places"], 3) for n in (0, 95, 156, 248, 399, 400, 999)] == [0, 0, 0.2, 0.502, 0.997, 1, 1]
    assert [round(easy_start.places_share(n, 0.2, 400), 3) for n in (0, 100, 200, 399, 400)] == [0.2, 0.4, 0.6, 0.998, 1]
    assert easy_start.places_share(0, first=0.0, episodes=0) == 1.0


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
    assert (cfg.first_places, cfg.still_episodes, cfg.places_episodes, cfg.first_looks, cfg.more_looks) == (0, 0, 400, 1, 0.5)
    assert (cfg.eval_every_frames, cfg.eval_offset_frames) == (100_000, 10_000)
    assert trainer.Config.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    kwargs = cfg.env_config().env_kwargs()
    json.dumps(kwargs)  # the trainer writes them to env_kwargs.json
    assert cfg.scene == "x02_bush_natural" and Path(kwargs["config_path"]) == CONFIG_DIR / "x02_bush_natural.yaml"
    assert "fixed_scene" not in kwargs


@pytest.mark.parametrize("own", [{"still_episodes": 95},  # a new run, and the run of 2026-12-23, 06:33
                                 {"first_places": 0.2, "places_episodes": 200, "more_looks": 1}])
def test_the_trainer_gives_every_episode_the_scene_of_its_settings(trainer, monkeypatch, own):
    monkeypatch.setattr(easy_start, "backgrounds_of", lambda env: (5, 0))
    cfg = trainer.Config(**own)
    cfg.enter_stage_2(100)  # the easy start counts from this episode
    seen, numbers = [], (0, 7, 41, 200, 399, 400, 500, 759, 760)
    env = SimpleNamespace(env=None, reset=lambda seed, options=None: seen.append(options))
    workspace = SimpleNamespace(cfg=cfg, env=env, seed_rng=np.random.default_rng(0), scene_log=None, diag=None)
    for n in numbers:
        workspace.global_episode = 100 + n
        trainer.Workspace._reset_train(workspace)
    growth = {"first_places": 0.0, "still_episodes": 0, "places_episodes": 400, "more_looks": 0.5, **own}
    assert seen == [easy_start.scene_options(n, seed=17, first_looks=1, backgrounds=(5, 0), **growth) for n in numbers]


def test_the_run_with_21_backgrounds_goes_on_with_them(trainer):
    """The run started on 2026-12-23 at 06:33 has the scene x02_bush in its checkpoint."""
    saved = trainer.Config(scene="x02_bush", randomize_domain=True, easy_start_episode=0, first_places=0.2,
                           places_episodes=200, more_looks=1).to_dict()
    del saved["still_episodes"]  # it is older than this setting
    cfg = trainer.Config.from_dict(json.loads(json.dumps(saved)))
    assert cfg.scene == "x02_bush"
    assert (cfg.first_places, cfg.still_episodes, cfg.places_episodes, cfg.more_looks) == (0.2, 0, 200, 1)  # its own growth
    assert Path(cfg.env_config().env_kwargs()["config_path"]) == CONFIG_DIR / "x02_bush_random.yaml"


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
    assert cfg.easy_start_episode == 100 and cfg.eval_offset_frames == 10_000 and cfg.scene == "x02_bush_natural"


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
    assert len({random_scenes_sha256(scene) for scene in SCENES}) == 3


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


def test_rows_that_wait_are_written_at_the_end(tmp_path, capsys):
    log = scene_log.SceneLog(tmp_path, scene_log.EVAL_FILE, scene_log.EVAL_COLUMNS)
    assert not log.path.exists()  # a new run gets no empty file
    log.path.mkdir()  # cannot be opened
    log.write([{"frame": 10}])
    log.path.rmdir()
    log.close()
    assert log.path.read_text().split() == [",".join(scene_log.EVAL_COLUMNS), "10,,,,,,,,"]
    resumed = scene_log.SceneLog(tmp_path, scene_log.EVAL_FILE, scene_log.EVAL_COLUMNS)
    assert resumed._file is not None  # held open from the start of a resumed run
    resumed.close()
    assert len(log.path.read_text().split()) == 2


@pytest.mark.parametrize("schedule, episode", [
    ((0.2, 400, 1, 0.5), 760), ((0.2, 200, 1, 1), 380), ((0.2, 400, 20, 0), 400), ((1.0, 400, 20, 0), 0),
    ((0.2, 400, 1, 0), None)])
def test_from_when_on_the_scenes_are_fully_random(schedule, episode):
    first_places, places_episodes, first_looks, more_looks = schedule
    assert easy_start.fully_random_from(*schedule) == episode
    random = lambda n: (easy_start.places_share(n, first_places, places_episodes) >= 1  # noqa: E731
                        and easy_start.random_looks(n // easy_start.BLOCK, first_looks, more_looks) >= easy_start.BLOCK)
    if episode is None:
        assert not random(100_000)
    else:
        assert random(episode) and (episode == 0 or not random(episode - 1))


def test_a_locked_file_never_stops_the_training(tmp_path, capsys):
    log = scene_log.SceneLog(tmp_path)
    log.path.mkdir()  # cannot be opened, like a file that is open in Excel
    log.write([row(2000)])
    log.write([row(4000)])
    assert capsys.readouterr().out.count("cannot be written now") == 1
    log.path.rmdir()
    log.write([row(6000)])
    assert [line.split(",")[0] for line in log.path.read_text().split()] == ["frame", "2000", "4000", "6000"]
