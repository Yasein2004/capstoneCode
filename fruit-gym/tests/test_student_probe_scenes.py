"""student_rl/probe_scenes.py: the 512 inputs of the random scenes, with a stand-in for the simulator and the network."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from student_rl import probe, probe_scenes  # noqa: E402
from student_rl.train_env import RANDOM_SCENES, SCENES  # noqa: E402

BACKGROUNDS = [Path(f"{name}.png") for name in ("a", "b", "c")]


class FakeEnv:
    """Shows (scene number, step) in the images and the state; three backgrounds."""

    def __init__(self, cfg):
        self.cfg, self.unwrapped, self.closed = cfg, self, False
        self.action_space = SimpleNamespace(shape=(5,))
        self._randomisers = [SimpleNamespace(backgrounds=BACKGROUNDS, normal={"background": "a.png"})]
        self.red_blocks, self.resets = [1, 2], []

    def _obs(self):
        image = np.full((84, 84, 3), self.scene, np.uint8)
        image[0, 0] = self.t
        return {"images": {c: image for c in self.cfg.cameras}, "state": np.full(18, self.t, np.float32)}

    def reset(self, seed, options):
        self.resets.append((seed, options))
        self.scene, self.t = seed - probe_scenes.FIRST_SEED, 0
        self._last_reset_stats = {"background": BACKGROUNDS[options["background"]].name}
        return self._obs(), {}

    def step(self, action):
        assert np.all(np.abs(action) <= 1)
        self.t += 1
        return self._obs(), 0.0, False, self.t >= self.cfg.episode_limit, {"ripe_fruits_picked": 1}

    def close(self):
        self.closed = True


class FakeAgent:
    def act(self, pixels, step, eval_mode, obs_sensor):
        assert (step, eval_mode) == (1234, False)  # the exploration noise of the checkpoint's step
        return np.full(5, 2 * obs_sensor[0] + 1, np.float32) / 100


@pytest.fixture()
def fakes(monkeypatch, tmp_path):
    seen = {}

    def make_env(cfg):
        seen["env"] = FakeEnv(cfg)
        return seen["env"]

    monkeypatch.setattr(probe_scenes, "make_train_env", make_env)
    monkeypatch.setattr(probe_scenes, "default_device", lambda: "cpu")
    monkeypatch.setattr(probe_scenes, "load_for_inference",
                        lambda path, device: (FakeAgent(), {"meta": {"cameras": ["wrist1", "wrist2"]}, "step": 1234}))
    run = tmp_path / "run"
    run.mkdir()
    (run / "checkpoint.pt").write_bytes(b"")
    return SimpleNamespace(run=run, seen=seen)


def test_the_inputs_come_from_fully_random_scenes_with_every_background_in_turn(fakes, tmp_path):
    out = tmp_path / "p.npz"
    made = probe_scenes.make(fakes.run, out, scenes=10, steps=8, n=18)
    env, (p, sha) = fakes.seen["env"], probe.load_probe(out)
    assert sha == made["sha256"] and env.closed
    assert env.cfg.randomize_domain and env.cfg.scene == probe_scenes.SCENE and env.cfg.episode_limit == 8
    assert [seed for seed, _ in env.resets] == [probe_scenes.FIRST_SEED + k for k in range(10)]
    assert all(o == {"places": 1.0, "random_look": True, "background": k % 3} for k, (_, o) in enumerate(env.resets))

    # every row: the picture and the state before the action, and the action taken there (the replay's convention)
    scene, step = p["observation"][:, 0, 1, 1], p["observation"][:, 0, 0, 0]
    assert sorted(set(scene.tolist())) == [3, 4, 5, 6, 7, 8] and np.bincount(scene)[3:].tolist() == [3] * 6
    np.testing.assert_array_equal(p["observation_sensor"][:, 0], step)
    np.testing.assert_allclose(p["action"][:, 0], (2.0 * step + 1) / 100, rtol=1e-6)

    meta = p["meta"]
    assert meta["source_config"] == {"cameras": ["wrist1", "wrist2"], "scene": probe_scenes.SCENE, "randomize_domain": True}
    assert (meta["source_run"], meta["source_step"], meta["n"]) == ("run", 1234, 18)
    assert meta["source_scenes"][4] == {"seed": probe_scenes.FIRST_SEED + 4, "background": "b.png", "ripe": 2,
                                        "ripe_picked": 1, "steps": 8}


def test_the_command_never_replaces_a_file(fakes, tmp_path):
    out = tmp_path / "p.npz"
    out.write_bytes(b"used by runs")
    with pytest.raises(SystemExit, match="never replaced"):
        probe_scenes.main(["--run", str(fakes.run), "--out", str(out)])
    assert out.read_bytes() == b"used by runs" and "env" not in fakes.seen
    with pytest.raises(SystemExit, match="no checkpoint.pt"):
        probe_scenes.main(["--run", str(tmp_path), "--out", str(tmp_path / "q.npz")])


def test_the_scenes_exist_and_are_random():
    assert set(probe.RANDOM_PROBES) <= set(SCENES)
    assert all(RANDOM_SCENES[scene] for scene in probe.RANDOM_PROBES)
    assert probe_scenes.SCENE in probe.RANDOM_PROBES
