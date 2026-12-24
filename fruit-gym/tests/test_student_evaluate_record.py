"""student_rl.evaluate_record and the observer hook of student_rl.evaluate.evaluate."""

from __future__ import annotations

import csv
import json

import gymnasium as gym
import numpy as np
import pytest

from student_rl.evaluate import evaluate


class _Env:
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)

    def __init__(self, log):
        self.log = log
        self._t = 0

    def reset(self, *, seed=None):
        self._t = 0
        return {"state": np.zeros(18, np.float32)}, {"seed": seed}

    def step(self, action):
        self._t += 1
        return {"state": np.zeros(18, np.float32)}, 1.0, self._t == 2, False, {"ripe_fruits_picked": self._t}

    def close(self):
        self.log.append("env.close")


class _Agent:
    def reset(self):
        pass

    def act(self, observation, deterministic):
        return np.zeros(5, np.float32)


class _Observer:
    def __init__(self, log):
        self.log = log

    def on_reset(self, episode, seed, observation, info):
        self.log.append(("reset", episode, seed, info["seed"]))

    def on_step(self, episode, step, action, observation, reward, terminated, truncated, info):
        self.log.append(("step", episode, step, reward, terminated))

    def on_episode_end(self, record):
        self.log.append(("end", record["episode"], record["length"]))

    def close(self):
        self.log.append("observer.close")


def test_the_observer_sees_every_reset_step_and_episode_and_closes_before_the_env():
    log = []
    records, summary = evaluate(_Agent(), _Env(log), episodes=2, base_seed=5, deterministic=True,
                                observer=_Observer(log))
    assert log == [
        ("reset", 0, 5, 5), ("step", 0, 1, 1.0, False), ("step", 0, 2, 1.0, True), ("end", 0, 2),
        ("reset", 1, 6, 6), ("step", 1, 1, 1.0, False), ("step", 1, 2, 1.0, True), ("end", 1, 2),
        "observer.close", "env.close",
    ]
    assert summary["episodes"] == 2 and summary["mean_return"] == 2.0


def test_without_an_observer_nothing_changes():
    log = []
    records, _ = evaluate(_Agent(), _Env(log), episodes=1, base_seed=0, deterministic=True)
    assert log == ["env.close"] and records[0]["length"] == 2


def test_evaluate_record_writes_the_result_files_and_the_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from student_rl.evaluate_record import main

    out = tmp_path / "out"
    assert main(["--episodes", "2", "--episode-limit", "5", "--video-size", "160", "120",
                 "--video-episodes", "1", "--no-show", "--out-dir", str(out)]) == 0

    assert sorted(p.name for p in out.iterdir()) == [
        "ep000.mp4", "episodes.csv", "steps_ep000.csv", "steps_ep001.csv", "summary.json"]
    with (out / "episodes.csv").open() as f:
        episodes = list(csv.DictReader(f))
    assert [row["seed"] for row in episodes] == ["17", "18"]
    with (out / "steps_ep000.csv").open() as f:
        steps = list(csv.DictReader(f))
    assert [int(row["step"]) for row in steps] == [1, 2, 3, 4, 5]
    assert {"action_4", "reward", "raw_reward", "shaping", "shaping_phi_prev", "shaping_phi_next", "r_grasp",
            "ripe_fruits_picked", "gripper_x"} <= set(steps[0])
    assert float(steps[-1]["episode_return"]) == pytest.approx(float(episodes[0]["return"]))
    assert float(steps[-1]["raw_episode_return"]) == pytest.approx(float(episodes[0]["raw_return"]))
    # the default dense reward has no potential shaping: task_reward is the environment reward
    assert all(float(row["reward"]) == float(row["raw_reward"]) for row in steps)

    summary = json.loads((out / "summary.json").read_text())
    assert summary["evaluator"] == "student_rl.evaluate_record"
    assert summary["agent"] == "student_rl.algorithms.random_agent" and summary["checkpoint"] is None
    assert summary["episode_limit"] == 5 and summary["episodes"] == 2
    assert summary["episode_reward"] == "task_reward_sum_v1"
    assert summary["video"]["files"] == ["ep000.mp4"] and summary["video"]["size"] == [160, 120]

    video = cv2.VideoCapture(str(out / "ep000.mp4"))
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == 6  # the reset and five steps
    assert (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (160, 120)
    video.release()


def test_the_reward_is_the_runs_own_unless_another_is_requested():
    pytest.importorskip("torch")
    from student_rl.evaluate_record import _reward_settings

    meta = {"env_config": {"reward_mode": "potential_v3pro", "reward_scales": {"r_grasp": 60.0}}}
    assert _reward_settings(None, meta) == ("potential_v3pro", {"r_grasp": 60.0})
    assert _reward_settings("potential_v3pro", meta) == ("potential_v3pro", {"r_grasp": 60.0})
    assert _reward_settings("dense", meta) == ("dense", {})  # the run's overrides belong to its own reward
    assert _reward_settings(None, {}) == ("dense", {})  # no trainer checkpoint


def test_the_caption_names_a_reward_that_is_not_the_runs_own(tmp_path):
    pytest.importorskip("torch")
    from student_rl.evaluate_record import EpisodeFiles

    settings = dict(video_episodes=0, video_size=(4, 3), codec="mp4v", antialias=1, shadow_size=1)
    info = {"ripe_fruits_picked": 1}
    own = EpisodeFiles(None, tmp_path, **settings)._caption(7, info)
    other = EpisodeFiles(None, tmp_path, **settings, reward_label="reward (dense)")._caption(7, info)
    assert own == "episode 0 (seed 0) | t 7 | reward 0.0 | ripe 1/0 | unripe 0/0"
    assert other == own.replace("reward", "reward (dense)")


def test_the_last_line_counts_the_fruit_of_all_episodes_together():
    pytest.importorskip("torch")
    from student_rl.evaluate_record import picked_of_all

    rows = [dict(ripe_fruits_picked=picked, ripe_fruits_at_start=present, unripe_fruits_picked=unripe)
            for picked, present, unripe in ((3, 3, 0), (3, 11, 2), (0, 0, 0))]
    assert picked_of_all(rows) == (
        dict(ripe_fruits_at_start=14, ripe_fruits_picked_percent=42.9),  # not the mean of 100% and 27.3%
        "ripe fruits picked: 6 of 14 (42.9%) | every ripe fruit picked: 1 of 3 episodes | unripe picks: 2")
    assert picked_of_all(rows[2:]) == (
        dict(ripe_fruits_at_start=0, ripe_fruits_picked_percent=None),
        "ripe fruits picked: 0 of 0 | every ripe fruit picked: 0 of 1 episodes | unripe picks: 0")


def test_evaluate_record_refuses_a_missing_checkpoint(tmp_path):
    pytest.importorskip("torch")
    from student_rl.evaluate_record import main

    with pytest.raises(SystemExit):
        main(["--run", str(tmp_path), "--out-dir", str(tmp_path / "out")])  # no best.pt there


def test_evaluate_record_shows_a_screen_sized_live_window(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from student_rl import third_person
    from student_rl.evaluate_record import main
    from test_third_person import FakeGui

    gui = FakeGui()
    monkeypatch.setattr(third_person, "_cv2", lambda: gui)
    monkeypatch.setattr(third_person, "console_keys", lambda: [])
    window = third_person.screen_fit_size(aspect=(160, 120))

    # with a video: its frames are shown, scaled to the window (reset + 4 steps)
    assert main(["--episodes", "1", "--episode-limit", "4", "--video-size", "160", "120",
                 "--out-dir", str(tmp_path / "a")]) == 0
    assert gui.shown == [(window[1], window[0], 3)] * 5 and gui.windows == {}  # closed at the end

    # without a video: the window renders the view itself, at the window size
    gui.shown.clear()
    assert main(["--episodes", "1", "--episode-limit", "4", "--video-episodes", "0",
                 "--out-dir", str(tmp_path / "b")]) == 0
    assert gui.shown == [(window[1], window[0], 3)] * 5
