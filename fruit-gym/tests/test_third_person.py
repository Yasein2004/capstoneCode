"""Third-person camera (student_rl/third_person.py) and the trainer's evaluation videos.

The camera must only watch: the physics, the arm state and the rewards have to be identical
with and without it, the wrist images may differ only by the environment's own rendering
noise, and a video failure must never stop training."""

from __future__ import annotations

import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("torch")
import torch  # noqa: E402,F401  - loaded before MuJoCo renders, as in training

from student_rl.third_person import EpisodeVideo, SceneCamera  # noqa: E402
from student_rl.train_env import TrainEnvConfig, make_train_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def env():
    env = make_train_env(TrainEnvConfig(seed=17, episode_limit=12, reward_mode="dense"))
    yield env
    env.close()


def _rollout(env, actions, video_path=None):
    observation, _ = env.reset(seed=100_000)
    video = EpisodeVideo(env, video_path, (160, 120)) if video_path is not None else None
    trace = []

    def keep(obs, reward=None):
        trace.append({**{c: obs["images"][c].copy() for c in obs["images"]}, "state": obs["state"].copy(),
                      "qpos": env.unwrapped.data.qpos.copy(), "reward": reward})

    keep(observation)
    try:
        if video is not None:
            video.capture("t 0")
        for t, action in enumerate(actions, 1):
            observation, reward, terminated, truncated, _ = env.step(action)
            keep(observation, reward)
            if video is not None:
                video.capture(f"t {t}")
            if terminated or truncated:
                break
    finally:
        if video is not None:
            video.close()
    return trace


def _within_rendering_noise(a, b):
    """Replaying the same states, the environment's own wrist images differ by at most one
    brightness level in a few pixels (measured 2026-12-15: 0-14 of 82 x 84 x 84 pixels, with
    no third-person camera at all), so images are compared with that tolerance."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return int(d.max()) <= 1 and float((d > 0).any(axis=-1).mean()) < 0.01


def test_recording_leaves_physics_and_rewards_unchanged_and_images_within_rendering_noise(env, tmp_path):
    actions = np.random.default_rng(0).uniform(-1, 1, (12, 5)).astype(np.float32)
    plain = _rollout(env, actions)
    path = tmp_path / "ep.mp4"
    recorded = _rollout(env, actions, path)

    assert len(plain) == len(recorded) == 13
    for a, b in zip(plain, recorded):
        assert a.keys() == b.keys()
        assert a["reward"] == b["reward"]
        assert np.array_equal(a["state"], b["state"]) and np.array_equal(a["qpos"], b["qpos"])
        for camera in ("wrist1", "wrist2"):
            assert _within_rendering_noise(a[camera], b[camera]), camera

    video = cv2.VideoCapture(str(path))
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == 13
    assert (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (160, 120)
    ok, frame = video.read()
    video.release()
    assert ok and frame.std() > 0


def test_scene_camera_restores_the_model_settings_and_follows_the_episode(env):
    env.reset(seed=1)
    vis = env.unwrapped.model.vis
    before = (vis.global_.offwidth, vis.global_.offheight, vis.quality.offsamples, vis.quality.shadowsize)
    camera = SceneCamera(env, 400, 300, samples=8, shadow_size=4096)
    try:
        assert (vis.global_.offwidth, vis.global_.offheight, vis.quality.offsamples, vis.quality.shadowsize) == before
        image = camera.render()
        assert image.shape == (300, 400, 3) and image.dtype == np.uint8 and image.std() > 0
        env.step(np.zeros(5, dtype=np.float32))  # the environment still renders its own cameras
        env.reset(seed=2)  # recompiles the model: this camera belongs to the previous episode
        with pytest.raises(RuntimeError, match="rebuilt its model"):
            camera.render()
    finally:
        camera.close()
    camera.close()  # closing twice is harmless
    observation, *_ = env.step(np.zeros(5, dtype=np.float32))
    assert observation["images"]["wrist1"].std() > 0


# ------------------------------------------------------------------ trainer
@pytest.fixture()
def trainer(monkeypatch):
    pytest.importorskip("dm_env")
    monkeypatch.syspath_prepend(str(ROOT / "DrM"))
    monkeypatch.syspath_prepend(str(ROOT / "fruit-gym" / "student_rl"))
    import train_fruitgym

    return train_fruitgym


def _stub(trainer, tmp_path, every, next_eval, step=1234):
    cfg = SimpleNamespace(video_every_evals=every, eval_every_frames=100, video_width=8, video_height=6)
    return SimpleNamespace(cfg=cfg, next_eval=next_eval, global_step=step, run_dir=tmp_path)


def test_videos_of_every_nth_evaluation_and_of_the_final_one(trainer, tmp_path):
    path = trainer.Workspace._eval_video_path
    recorded = [n for n in range(100, 1001, 100) if path(_stub(trainer, tmp_path, 3, n), final=False)]
    assert recorded == [300, 600, 900]
    assert path(_stub(trainer, tmp_path, 3, 100), final=True) == tmp_path / "videos" / "eval_step00001234.mp4"
    assert path(_stub(trainer, tmp_path, 1, 100), final=False) is not None
    assert path(_stub(trainer, tmp_path, 0, 300), final=True) is None


def test_a_video_failure_is_reported_once_and_never_raised(trainer, tmp_path, capsys):
    stub = _stub(trainer, tmp_path, 1, 100)
    stub.env = SimpleNamespace(env=object())  # no unwrapped environment: the recorder cannot start
    stub._last_video_warning = None
    stub._video_warning = MethodType(trainer.Workspace._video_warning, stub)
    assert trainer.Workspace._start_video(stub, tmp_path / "v.mp4") is None
    assert trainer.Workspace._start_video(stub, tmp_path / "v.mp4") is None
    assert capsys.readouterr().out.count("warning: evaluation video skipped") == 1


def test_video_settings_default_on_resume_of_an_older_run(trainer):
    cfg = trainer.Config()
    cfg.apply_smoke()
    cfg.finalize()
    cfg.validate()
    old = {k: v for k, v in json.loads(json.dumps(cfg.to_dict())).items() if not k.startswith("video_")}
    restored = trainer.Config.from_dict(old)
    assert (restored.video_every_evals, restored.video_width, restored.video_height) == (1, 480, 360)


# ------------------------------------------------------------------ live window
class FakeGui:
    """The real OpenCV, except the window functions, which record what would be on screen."""

    def __init__(self):
        self.windows, self.shown, self.keys, self.rect = {}, [], [], (0, 0)

    def __getattr__(self, name):  # everything else (resize, cvtColor, error, constants) is real
        return getattr(cv2, name)

    def namedWindow(self, title, flags):
        self.windows[title] = True

    def resizeWindow(self, title, w, h):
        self.rect = (w, h)

    def destroyWindow(self, title):
        self.windows.pop(title, None)

    def getWindowProperty(self, title, prop):
        return 1.0 if self.windows.get(title) else -1.0

    def getWindowImageRect(self, title):
        return (0, 0, *self.rect)

    def imshow(self, title, frame):
        assert self.windows.get(title), "imshow would reopen a closed window"
        self.shown.append(frame.shape)

    def pollKey(self):
        return self.keys.pop(0) if self.keys else -1


@pytest.fixture()
def gui(monkeypatch):
    from student_rl import third_person

    fake = FakeGui()
    monkeypatch.setattr(third_person, "_cv2", lambda: fake)
    return fake


def test_live_view_opens_and_closes_with_the_terminal_key_and_renders_only_while_open(env, gui):
    from student_rl.third_person import LiveView

    typed = [[], ["v"], [], ["x"], ["V"]]
    live = LiveView("t", (160, 120), key_source=lambda: typed.pop(0) if typed else [])
    env.reset(seed=1)
    assert not live.poll()
    live.update(env, "closed")
    assert gui.shown == [] and live._camera is None  # nothing rendered while closed

    assert live.poll() and gui.windows == {"t": True} and gui.rect == (160, 120)
    gui.rect = (320, 240)  # the user enlarged the window
    live.update(env, "open")
    assert gui.shown == [(240, 320, 3)]
    assert live.poll() and live.poll()  # no key, then a key that is not the toggle
    env.reset(seed=2)  # a new episode recompiles the model: the view makes a new camera
    live.update(env, "next episode")
    assert len(gui.shown) == 2
    assert not live.poll()  # V (any case) closes it
    assert gui.windows == {} and live._camera is None


def test_closing_the_window_or_pressing_the_key_in_it_closes_the_live_view(env, gui):
    from student_rl.third_person import LiveView

    live = LiveView("t", (160, 120), start_open=True, key_source=lambda: [])
    env.reset(seed=1)
    gui.windows["t"] = False  # the user clicked the window's close button
    live.update(env)
    assert not live.is_open and gui.shown == []

    live.open()
    gui.keys = [27]  # Esc pressed in the window
    live.update(env)
    assert not live.is_open and len(gui.shown) == 1 and live._camera is None


def test_live_frames_keep_their_shape_in_a_window_of_another_shape(gui):
    from student_rl.third_person import LiveView

    live = LiveView("t", (160, 120), start_open=True, key_source=lambda: [])
    gui.rect = (100, 100)
    live.show(np.zeros((120, 160, 3), np.uint8))
    assert gui.shown == [(75, 100, 3)]
    live.close()
    live.show(np.zeros((120, 160, 3), np.uint8))  # closed: nothing shown
    assert len(gui.shown) == 1


def test_a_live_view_error_never_stops_training(trainer, capsys):
    closed = []

    def broken_poll():
        raise RuntimeError("no display")

    stub = SimpleNamespace(live=SimpleNamespace(poll=broken_poll, close=lambda announce=True: closed.append(announce)))
    trainer.Workspace._live(stub, lambda: "caption")
    assert closed == [False]
    assert "warning: live view closed (RuntimeError: no display)" in capsys.readouterr().out
